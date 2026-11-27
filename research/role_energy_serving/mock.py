"""Run the unmodified official gateway locally and verify every mock request by ID."""
import argparse
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np
import pandas as pd
import torch

from .evidence import RAW, ROOT, RUN, environment, save_frame, sha, upstream, write_json, require_hash
from .gateway import _predictor, predict
from .predictor import RoleEnergyPredictor, serving

sys.path.insert(0,str(RAW))
from kaggle_evaluation.nfl_inference_server import NFLInferenceServer


def mock(out):
    environment(); upstream()
    if os.getenv('KAGGLE_IS_COMPETITION_RERUN') is not None:
        raise RuntimeError('This replay requires the public local gateway')
    out=out.resolve();out.mkdir(parents=True,exist_ok=False);cwd=out/'gateway';cwd.mkdir()
    prior=ROOT/'research/role_corridor_serving/mock.json';require_hash(prior,'4f4ea78bdf5f24713a15df091196acac0ae432f9efd3ead27b5081b604482899')
    before=json.loads(prior.read_bytes())['input_sha256']
    for name,d in before.items():require_hash(RAW/name,d)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    start=time.perf_counter(); cb=_predictor();load=time.perf_counter()-start;calls=[]
    hook=cb.corridor.model.backbone.encoder.register_forward_hook(lambda *_:calls.append(1));previous=Path.cwd()
    try:
        os.chdir(cwd);t=time.perf_counter();server=NFLInferenceServer(predict);server.run_local_gateway((str(RAW),));gateway_seconds=time.perf_counter()-t
    finally:
        os.chdir(previous);hook.remove()
    archive=cwd/'submission.parquet';actual=pd.read_parquet(archive);req=pd.read_csv(RAW/'test.csv');hist=pd.read_csv(RAW/'test_input.csv');keys=serving.KEYS
    ordered=np.concatenate([g.id.to_numpy() for _,g in req.groupby(keys[:2],sort=False)]);xy=['x','y']
    if (len(actual)!=5837 or actual.columns.tolist()!=['id',*xy] or req.id.duplicated().any() or not np.array_equal(actual.id,ordered)
            or not np.isfinite(actual[xy]).all().all() or not all(actual[k].dtype==np.float64 for k in xy)
            or server.gateway.data_batch_counter!=143 or len(calls)!=143):raise ValueError('Official gateway contract mismatch')
    independent=RoleEnergyPredictor();histories=hist.groupby(keys[:2],sort=False);rng=np.random.default_rng(37197);parts=[];ms=[]
    for game_play,group in req.groupby(keys[:2],sort=False):
        q=group.iloc[rng.permutation(len(group))];obs=histories.get_group(game_play);obs=obs.iloc[rng.permutation(len(obs))]
        t=time.perf_counter_ns();served=independent.predict(q,obs);ms.append((time.perf_counter_ns()-t)/1e6)
        parts.append(served.assign(id=q.id.to_numpy()))
    direct=pd.concat(parts,ignore_index=True).set_index('id',verify_integrity=True).sort_index()
    pd.testing.assert_frame_equal(direct,actual.set_index('id',verify_integrity=True)[xy].sort_index(),check_exact=True)
    keyed=req.merge(actual,on='id',how='left',sort=False,validate='one_to_one');pd.testing.assert_series_equal(keyed.id,req.id)
    if keyed[xy].isna().any().any():raise ValueError('Missing mock predictions')
    for name,d in before.items():require_hash(RAW/name,d)
    kp=out/'keyed_predictions.parquet';save_frame(kp,keyed)
    report=dict(rows=len(keyed),plays=len(ms),games=req.game_id.nunique(),history_rows=len(hist),backbone_encoder_calls=len(calls),
                local_mock_has_no_ground_truth=True,gateway_accepted=True,ids_and_order_exact=True,fresh_shuffled_replay_bitwise_exact=True,
                input_hashes_unchanged=before,schema=actual.dtypes.astype(str).to_dict(),gateway_artifact_sha256=sha(archive),keyed_sha256=sha(kp),
                official_gateway_seconds=gateway_seconds,model_load_seconds=load,overall_seconds=time.perf_counter()-start,
                fresh_call_latency_ms={'median':float(np.median(ms)),'p95':float(np.quantile(ms,.95))},peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                cpu_seconds=time.process_time(),cpu_affinity=sorted(os.sched_getaffinity(0)),torch_threads=1)
    write_json(out/'receipt.json',report);print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=RUN/'mock');mock(p.parse_args().output)
