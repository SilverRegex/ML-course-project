"""Recompute raw-coordinate scores from disk and time a single deployable forecast."""
import json
import time

import numpy as np
import pandas as pd
import torch
from data import HERE, RUN, ROOT, ARCHIVE, ARCHIVE_SHA, CK, source, sha, write_json
from model import champion_features
from score import load_head
from nfl_leading_dataset import leading_collate
from analyze_leading import KEYS
from evaluate_discovery_final import read_raw


def main():
    torch.set_num_threads(8)
    model, ds, cond, contract = source('validation')
    result = json.loads((HERE/'result.json').read_text())
    ex = json.loads((HERE/'extraction.json').read_text())
    raw, _ = read_raw(ROOT/'data/raw/train',ds.frame,cond['cache_manifest']['dataset_files'],False)
    path = RUN/'predictions.parquet'
    if sha(path)!=result['predictions_sha256'] or sha(ARCHIVE)!=ARCHIVE_SHA:
        raise ValueError('Prediction artifact changed')
    frame = pd.read_parquet(path)
    pd.testing.assert_frame_equal(frame[KEYS+['week','x','y']],raw[KEYS+['week','x','y']], check_exact=True)
    truth=raw[['x','y']].to_numpy()
    for name in ('champion','arrival','physical'):
        xy=frame[[name+'_x',name+'_y']].to_numpy()
        actual=np.sqrt(np.mean((xy-truth)**2))
        if abs(actual-result['scores']['all']['rmse_yards'][name])>1e-12:
            raise ValueError('Independent coordinate scoring differs')
    heads={k:load_head(k,ex,contract)[0] for k in ('arrival','physical')}
    # Count identical packed point-forecast work in every arm, exclude disk/loader.
    b=leading_collate([ds[i] for i in range(64)])
    obs={k:b[k] for k in ('dynamic','static','player_mask','requested_player_mask','forecast_horizon')}
    order=list(np.random.default_rng(0).permutation(np.repeat(['champion','physical','arrival'],25)))
    times={k:[] for k in ('champion','physical','arrival')}
    with torch.inference_mode():
        for name in ['champion','physical','arrival']*3+order:
            t=time.perf_counter_ns()
            features,baseline,length=champion_features(model,obs)
            if name in heads:
                delta,_=heads[name](features,length)
                prediction=baseline+delta/b['target_std']
            else:
                prediction=baseline
            elapsed=(time.perf_counter_ns()-t)/1e6
            if not prediction.isfinite().all(): raise ValueError('Nonfinite benchmark')
            times[name].append(elapsed)
    stats={k:dict(median_batch_ms=float(np.median(v[3:])),p95_batch_ms=float(np.quantile(v[3:],.95))) for k,v in times.items()}
    record=dict(verified_rows=len(frame),verified_raw_coordinate_scores=True,
        frozen_parent_sha256=CK,receipt_sha256=sha(HERE/'result.json'),test_sha256=sha(ROOT/'tests/test_phase_decoder.py'),
        inference=dict(cpu_torch_threads=8,plays=64,requested_trajectories=int(b['requested_player_mask'].sum()),warmups_each=3,
                       measured_calls_each=25,order_seed=0,includes='in-memory packed champion point forecast plus installed residual',arms=stats))
    write_json(HERE/'verification.json',record)
    print(json.dumps(record,indent=2),flush=True)


if __name__=='__main__':
    main()
