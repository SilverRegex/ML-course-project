"""Outcome-denied, input-only native and reflected forecasts from the accepted package."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
STUDY = ROOT/'research/kaggle_submission/20261128_route_clock'
RUN = ROOT/'runtime/kaggle/route_clock0468095'
PAYLOAD = ROOT/'runtime/route_clock_delivery/payload'
KEYS = ['game_id','play_id','nfl_id','frame_id']


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def main(week, part, parts):
    output = RUN/'tta'/f'week{week}_part{part}'
    output.mkdir(parents=True, exist_ok=False)
    protocol = sha(STUDY/'protocol.md')
    spec = importlib.util.spec_from_file_location('read_isolation', ROOT/'research/route_clock_delivery/worker.py')
    isolation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(isolation)
    raw = ROOT/f'data/raw/train/input_2023_w{week}.csv'
    allowed = [output, PAYLOAD, raw, Path(sys.prefix)/'lib', Path(sys.base_prefix)/'lib',
               Path(sys.executable).resolve()]
    allowed.extend(Path(name) for name in ('/usr/lib','/usr/share/zoneinfo','/sys/devices/system/cpu',
        '/sys/devices/system/node','/proc/cpuinfo','/proc/self/maps','/proc/self/status',
        '/dev/urandom','/dev/null','/etc/ld.so.cache','/etc/localtime') if Path(name).exists())
    isolation.isolate(allowed)
    for path in [ROOT/f'data/raw/train/output_2023_w{week}.csv',
                 ROOT/'data/cache/leading_reference/data.pkl',
                 ROOT/'research/route_clock_serving/raw/points.parquet']:
        try:
            path.open('rb').close()
        except PermissionError:
            continue
        raise RuntimeError('Forbidden outcome or cached forecast is readable')
    import numpy as np
    import pandas as pd
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    sys.path.insert(0, str(PAYLOAD))
    import adapter
    manifest = json.loads((PAYLOAD/'manifest.json').read_bytes())
    if sha(raw) != isolation.INPUTS[week]:
        raise ValueError('Input CSV changed')
    rows = []
    begun = time.monotonic()
    observations = pd.read_csv(raw, usecols=adapter.serving.HISTORY)
    generator = np.random.default_rng(20261128+part+week)
    for ordinal, ((game, play), history) in enumerate(observations.groupby(KEYS[:2], sort=True)):
        if ordinal % parts != part:
            continue
        targets = history.loc[history.player_to_predict, ['nfl_id','num_frames_output']].drop_duplicates()
        horizon = int(targets.num_frames_output.iat[0])
        request = pd.DataFrame(dict(game_id=game, play_id=play,
            nfl_id=np.repeat(targets.nfl_id.to_numpy(), horizon),
            frame_id=np.tile(np.arange(1,horizon+1),len(targets))))
        request = request.iloc[generator.permutation(len(request))].reset_index(drop=True)
        history = history.iloc[generator.permutation(len(history))].reset_index(drop=True)
        native = adapter.predict(request, history).to_numpy()
        reflected = history.copy()
        reflected[['y','ball_land_y']] = 53.3-reflected[['y','ball_land_y']]
        reflected[['dir','o']] = (180.-reflected[['dir','o']]) % 360.
        flipped = adapter.predict(request, reflected).to_numpy()
        flipped[:,1] = 53.3-flipped[:,1]
        frame = request.assign(week=week)
        for name, values in [('native',native), ('reflected',flipped), ('averaged',(native+flipped)*.5)]:
            frame[[name+'_x',name+'_y']] = values
        rows.append(frame)
        if len(rows)%32 == 0:
            print(json.dumps(dict(plays=len(rows),seconds=time.monotonic()-begun)),flush=True)
    table = pd.concat(rows,ignore_index=True).sort_values(KEYS,ignore_index=True)
    if table.duplicated(KEYS).any() or not np.isfinite(table.filter(regex='_[xy]$')).all().all():
        raise ValueError('Invalid original forecast keys or coordinates')
    path = output/'forecasts.parquet'
    table.to_parquet(path,index=False)
    record = dict(week=week, part=part, parts=parts, rows=len(table), plays=len(rows),
        seconds=time.monotonic()-begun, protocol_sha256=protocol, payload_sha256=sha(PAYLOAD/'manifest.json'),
        input_sha256=sha(raw), points_sha256=sha(path), outcome_reads_denied=True,
        model_weights=manifest['model_weights'])
    (output/'seal.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--week',type=int,choices=(17,18),required=True)
    parser.add_argument('--part',type=int,required=True)
    parser.add_argument('--parts',type=int,default=4)
    args=parser.parse_args()
    main(args.week,args.part,args.parts)
