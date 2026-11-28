"""Reload fixed weights and emit forecasts from weekly raw inputs, without outcome access."""
import argparse
import copy
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet
import torch

from fit import GPU, HERE, KEY, PROTOCOL, ROOT, check, common, dump, identities, local_dir, raw, read, sha
from research.objective_transport.gateway import EqualMeanPredictor
from research.objective_transport.raw_replay import RAW
from research.role_energy_serving.predictor import ENERGY_SHA
from research.seed_objective_ensemble.replay import request, seal

SHARDS = 4
NAMES = ('integrated', 'original', *GPU)
ARCHIVE = ROOT/'runtime/objective_transport/forecasts.parquet'
REFERENCE = 'a295a3b87514472cefb42855a58a21281d817b34a15865930f0cc1bf23731f60'


def fits(directory):
    code = identities()
    receipts = {}
    for arm, card in GPU.items():
        receipt = read(directory/arm/'fit.json')
        check(receipt['arm'] == arm and receipt['coefficient'] == (.25 if arm == 'consistent' else 0.)
              and receipt['protocol'] == PROTOCOL and receipt['code'] == code and receipt['parameters'] == 1460290
              and receipt['updates'] == 392 and receipt['gpu'] == card and receipt['parent'] == common.GAUSSIAN_SHA
              and receipt['ema_sha256'] == sha(directory/arm/'ema.pt'), f'Invalid trained member {arm}')
        receipts[arm] = receipt
    first, second = receipts.values()
    check(first['training'] == second['training'] and first['names'] == second['names'] and
          [row['order'] for row in first['epochs']] == [row['order'] for row in second['epochs']] and
          [row['rows_per_view'] for row in first['epochs']] == [row['rows_per_view'] for row in second['epochs']]
          == [498849, 498849], 'Arms have different training data, labels or exposure')
    return receipts


def models(directory, receipts, original):
    result = {'original': original}
    for name, receipt in receipts.items():
        ck = raw.serving.load_pinned(directory/name/'ema.pt', receipt['ema_sha256'])
        check((ck['arm'], ck['parent'], ck['protocol'], sorted(ck['weights'])) ==
              (name, common.GAUSSIAN_SHA, PROTOCOL, receipt['names']), 'Invalid checkpoint metadata')
        model = copy.deepcopy(original)
        state = model.state_dict()
        state.update(ck['weights'])
        model.load_state_dict(state, strict=True)
        result[name] = model
    return result


@torch.inference_mode()
def worker(directory, week, part):
    start = time.monotonic()
    check(os.getenv('CUDA_VISIBLE_DEVICES') == '' and week in RAW and 0 <= part < SHARDS, 'Invalid replay setup')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    receipts = fits(directory)
    net = EqualMeanPredictor()
    members = models(directory, receipts, net.gaussian)
    source = ROOT/f'data/raw/train/input_2023_w{week}.csv'
    check(sha(source) == RAW[week], 'Wrong weekly input')
    target = directory/'shards'/f'week{week}_{part}'
    target.mkdir(parents=True, exist_ok=False)
    version = sha(Path(__file__))
    tokens = {name: sha(directory/name/'fit.json') for name in GPU}
    abi = seal([source, target, Path(sys.base_prefix), ROOT/'.venv-neural', Path('/usr/lib'),
                Path('/usr/share/zoneinfo'), Path('/sys/devices/system/cpu'), Path('/proc/cpuinfo')])
    denied = []
    for path in [*(ROOT/f'data/raw/train/output_2023_w{week}.csv' for week in (17, 18)), ARCHIVE,
                 ROOT/'research/role_corridor_energy/means.parquet']:
        try:
            with path.open('rb') as file:
                file.read(1)
        except PermissionError:
            denied.append(str(path.relative_to(ROOT)))
        else:
            raise RuntimeError(f'Expected denied read: {path}')
    calls = dict.fromkeys(NAMES, 0)
    def counter(name):
        def hit(*_):
            calls[name] += 1
        return hit
    hooks = [model.encoder.register_forward_hook(counter(name)) for name, model in members.items()]
    hooks.append(net.integrated.corridor.model.backbone.encoder.register_forward_hook(counter('integrated')))
    table = pd.read_csv(source, usecols=raw.serving.HISTORY)
    rng = np.random.default_rng(67000+week*SHARDS+part)
    rows = []
    for ordinal, ((game, play_id), history) in enumerate(table.groupby(KEY[:2], sort=True)):
        if ordinal % SHARDS != part:
            continue
        req, history = request(game, play_id, history, rng)
        play = raw.serving.parse_play(req, history)
        inputs = raw.serving.encode(play, net.norm)
        result = req.assign(week=week)
        result[['integrated_x', 'integrated_y']] = net.integrated.predict(req, history).to_numpy()
        sign = -1 if play.left else 1
        for name, model in members.items():
            displacement = model(inputs)['mean'][0, :play.targets, :play.horizon].double().numpy()
            displacement = displacement*net.integrated.corridor.std+net.integrated.corridor.mean
            forecast = play.release[:play.targets, None, :]+sign*displacement
            result[[name+'_x', name+'_y']] = forecast.reshape(-1, 2)[play.take]
        rows.append(result)
        if len(rows) % 64 == 0:
            print(f'Week {week} shard {part}: {len(rows)} plays', flush=True)
    for hook in hooks:
        hook.remove()
    check(all(num == len(rows) for num in calls.values()), 'Not one native forward per member per play')
    points = pd.concat(rows).sort_values(KEY, ignore_index=True)
    check(not points.duplicated(KEY).any() and np.isfinite(points.to_numpy()).all(), 'Invalid predictions')
    path = target/'points.parquet'
    points.to_parquet(path, index=False)
    dump(target/'seal.json', dict(protocol=PROTOCOL, code=version, week=week, shard=part, rows=len(points),
                                  plays=len(rows), forwards=calls, input_sha256=RAW[week], fits=tokens,
                                  points_sha256=sha(path), landlock_abi=abi, denied=denied, seconds=time.monotonic()-start))
    print(f'Week {week} shard {part} sealed: {len(rows)} plays, {len(points)} rows', flush=True)


def collect(directory):
    receipts = fits(directory)
    token = {name: sha(directory/name/'fit.json') for name in GPU}
    deps = {str(path.relative_to(ROOT)): sha(path) for path in (Path(__file__), ROOT/'research/role_energy_serving/predictor.py',
            ROOT/'research/seed_objective_ensemble/replay.py', ROOT/'research/episodic_release_adapter/predict.py',
            ROOT/'research/objective_transport/gateway.py', ROOT/'research/joint_energy_decoder/scene.py')}
    parts, seals = [], []
    for week in (17, 18):
        for shard in range(SHARDS):
            base = directory/'shards'/f'week{week}_{shard}'
            record = read(base/'seal.json')
            check(record['fits'] == token and record['protocol'] == PROTOCOL and record['code'] == sha(Path(__file__))
                  and record['week'] == week and record['shard'] == shard and record['input_sha256'] == RAW[week]
                  and record['landlock_abi'] > 0 and len(record['denied']) == 4
                  and record['points_sha256'] == sha(base/'points.parquet'), 'Invalid shard seal')
            parts.append(pd.read_parquet(base/'points.parquet'))
            seals.append(record)
    frame = pd.concat(parts).sort_values(KEY, ignore_index=True)
    check((len(frame), frame[KEY[:2]].drop_duplicates().shape[0], frame.game_id.nunique()) == (62758, 1559, 32)
          and not frame.duplicated(KEY).any(), 'Wrong development cohort')
    out = directory/'replay'
    out.mkdir(exist_ok=False)
    path = out/'points.parquet'
    frame.to_parquet(path, index=False)
    dump(out/'seal.json', dict(protocol=PROTOCOL, fits=token, parent=common.GAUSSIAN_SHA, role=raw.serving.ROLE_SHA,
                               corridor=raw.serving.HEAD_SHA, energy=ENERGY_SHA, code=deps, shards=seals,
                               trained={name: receipt['ema_sha256'] for name, receipt in receipts.items()},
                               points_sha256=sha(path), rows=len(frame), forwards_per_member=1559))
    print(f'Sealed {len(frame)} native development rows, all four members', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['worker', 'collect'])
    parser.add_argument('directory', type=Path)
    parser.add_argument('--week', type=int)
    parser.add_argument('--shard', type=int)
    args = parser.parse_args()
    directory = local_dir(args.directory)
    if args.stage == 'worker':
        worker(directory, args.week, args.shard)
    else:
        collect(directory)
