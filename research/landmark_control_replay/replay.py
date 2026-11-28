"""Call the native single-play predictor with denied labels; seal all predictions."""
import argparse
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import polars as pl
import pyarrow.parquet
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'src'), str(ROOT/'scripts')]
from research.landmark_control_replay import predictor as entry
from research.landmark_control_replay.fetch import HERE, FINAL, ACCEPT, NATIVE, SEED0, SEED1, check, sha, read, write
from research.role_energy_serving.predictor import ENERGY_SHA
from research.seed_objective_ensemble.replay import request, seal
from research.objective_transport.raw_replay import RAW

PROTO = '30b336e8dbc1d58af4d2b34d84beaf9542facfabdc012d4b6698e58a4dc50ee7'
KEY = entry.serving.KEYS
BLOCKED = [*(ROOT/f'data/raw/train/output_2023_w{week}.csv' for week in (17,18)), ROOT/'data/cache/sequences.pkl',
           FINAL/'comparison/forecasts.parquet', FINAL/'comparison/result.json', ROOT/'runtime/objective_transport/forecasts.parquet',
           ROOT/'research/role_corridor_energy/means.parquet', ROOT/'runtime/persistent_motion_modes/source_bound/points.parquet']


def binding():
    meta = read(HERE/'fetch.json')
    check(sha(HERE/'protocol.md') == PROTO and meta['local_seed1'] == SEED1 and meta['local_seed0'] == NATIVE
          and meta['remote_checkpoint_sha256'] == [SEED0, SEED1] and meta['acceptance'] == ACCEPT
          and meta['seed0_remote_state'] == meta['seed0_local_state'] and meta['seed0_remote_state']['tensors'] == 154,
          'Changed protocol or weight identities')
    paths = [Path(__file__), Path(entry.__file__), ROOT/'research/role_energy_serving/predictor.py',
             ROOT/'research/role_corridor_serving/predictor.py', ROOT/'research/role_corridor_energy/release_data.py',
             ROOT/'research/joint_energy_decoder/scene.py', ROOT/'research/flight_corridor/features.py',
             ROOT/'research/seed_objective_ensemble/replay.py', ROOT/'research/episodic_release_adapter/predict.py',
             ROOT/'src/nfl_champion.py', ROOT/'src/nfl_landmark_dropout.py', ROOT/'src/nfl_role_decomposition.py']
    return dict(protocol=PROTO, fetch=sha(HERE/'fetch.json'), seed0=NATIVE, seed1=SEED1, role=entry.serving.ROLE_SHA,
                corridor=entry.serving.HEAD_SHA, energy=ENERGY_SHA, code={str(path.relative_to(ROOT)):sha(path) for path in paths})


def worker(out, week, shard):
    check(os.getenv('CUDA_VISIBLE_DEVICES') == '' and len(os.sched_getaffinity(0)) <= 12, 'Use CPU budget only')
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    pins = binding(); model = entry.predictor()
    source = ROOT/f'data/raw/train/input_2023_w{week}.csv'
    check(sha(source) == RAW[week], 'Wrong weekly source')
    dest = out/f'w{week}_{shard}'; dest.mkdir(exist_ok=False)
    abi = seal([source, dest, Path(sys.base_prefix), ROOT/'.venv-neural', Path('/usr/lib'), Path('/usr/share/zoneinfo'),
                Path('/sys/devices/system/cpu'), Path('/proc/cpuinfo')])
    check(abi > 0, 'No label isolation')
    for path in BLOCKED:
        try:
            with path.open('rb') as stream: stream.read(1)
        except PermissionError: continue
        raise ValueError('Readable forbidden source: '+str(path))
    observed, captured = model.members, []
    def capture(req, history):
        values = observed(req, history); captured.append(values); return values
    model.members = capture
    counts = [0,0,0]
    def counter(index):
        def hit(*_): counts[index] += 1
        return hit
    encoders = (model.original.gaussian.encoder, model.second.encoder, model.original.integrated.corridor.model.backbone.encoder)
    hooks = [module.register_forward_hook(counter(index)) for index, module in enumerate(encoders)]
    data = pd.read_csv(source, usecols=entry.serving.HISTORY); tables = []
    rng = np.random.default_rng(9700+week*4+shard)
    for ordinal, ((game, play), history) in enumerate(data.groupby(KEY[:2], sort=True)):
        if ordinal % 4 != shard: continue
        req, history = request(game, play, history, rng); use_polars = len(tables)%2 == 0
        inputs = (pl.from_pandas(req), pl.from_pandas(history)) if use_polars else (req, history)
        result = entry.predict(*inputs)
        check(isinstance(result, pl.DataFrame if use_polars else pd.DataFrame) and list(result.columns) == ['x','y']
              and len(captured) == 1, 'Serving callback or invocation count changed')
        seed0, seed1, role = captured.pop(); row = req.assign(week=week)
        points = dict(seed0=seed0, seed1=seed1, integrated=role, gaussian_pair=(seed0+seed1)/2,
                      original=(seed0+role)/2, candidate=result.to_numpy())
        for name, values in points.items():
            check(np.isfinite(values).all() and values.shape == (len(req), 2), 'Incomplete prediction')
            row[[name+'_x', name+'_y']] = values
        tables.append(row)
        if len(tables)%64 == 0: print(f'Week {week}, shard {shard}, {len(tables)} plays', flush=True)
    for hook in hooks: hook.remove()
    check(counts == [len(tables)]*3, 'Wrong number of native evaluations')
    table = pd.concat(tables).sort_values(KEY, ignore_index=True); path = dest/'points.parquet'; table.to_parquet(path, index=False)
    write(dest/'seal.json', dict(binding=pins, week=week, shard=shard, points=sha(path), input_sha256=RAW[week],
                                  landlock=abi, denied=[str(path.relative_to(ROOT)) for path in BLOCKED], rows=len(table),
                                  plays=len(tables), calls=counts))
    print(f'Sealed {len(table)} rows from {len(tables)} plays', flush=True)


def collect(out):
    pins = binding(); parts, seals = [], []
    for week in (17,18):
        for shard in range(4):
            folder = out/f'w{week}_{shard}'; record = read(folder/'seal.json')
            check((record['binding'], record['week'], record['shard'], record['input_sha256'], record['points']) ==
                  (pins,week,shard,RAW[week],sha(folder/'points.parquet')) and record['calls'] == [record['plays']]*3
                  and record['landlock'] > 0 and len(record['denied']) == len(BLOCKED), 'Invalid replay shard')
            parts.append(pd.read_parquet(folder/'points.parquet')); seals.append(sha(folder/'seal.json'))
    full = pd.concat(parts).sort_values(KEY, ignore_index=True)
    check(not full.duplicated(KEY).any() and (len(full),full[KEY[:2]].drop_duplicates().shape[0],full.game_id.nunique())
          == (62758,1559,32), 'Incomplete cohort')
    path = out/'points.parquet'; check(not path.exists(), 'Refusing to overwrite forecasts'); full.to_parquet(path, index=False)
    write(out/'seal.json', dict(binding=pins, shards=seals, points=sha(path), rows=len(full), plays=1559, games=32,
                                 native_forwards_per_member=1559, raw_inputs=RAW)); print('Sealed 62,758 rows:', sha(path))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('stage', choices=['worker','collect'])
    parser.add_argument('out', type=Path); parser.add_argument('--week', type=int, choices=[17,18]); parser.add_argument('--shard', type=int, choices=range(4))
    args = parser.parse_args(); check(args.out.resolve().is_relative_to(HERE) and args.out.resolve()!=HERE, 'Stay in study directory')
    if args.stage == 'worker': worker(args.out, args.week, args.shard)
    else: collect(args.out)
