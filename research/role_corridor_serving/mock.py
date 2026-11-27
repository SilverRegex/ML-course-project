"""Run the public mock through the local official server, then verify every row by ID."""
import json
import os
from pathlib import Path
import resource
import sys
import time

from predictor import ROOT, KEYS, RoleCorridorPredictor, np, pd, torch
from gateway import predict
from replay import HERE, OUT, digest, write_json

RAW = ROOT/'data/raw'
sys.path.insert(0,str(RAW))
from kaggle_evaluation.nfl_inference_server import NFLInferenceServer


def main():
    if os.getenv('KAGGLE_IS_COMPETITION_RERUN') is not None:
        raise RuntimeError('This command is the offline public mock replay')
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    cwd=OUT/'mock_gateway'; cwd.mkdir(parents=True,exist_ok=True); os.chdir(cwd)
    start=time.perf_counter(); server=NFLInferenceServer(predict)
    server.run_local_gateway((str(RAW),))
    official_seconds=time.perf_counter()-start
    output=cwd/'submission.parquet'; actual=pd.read_parquet(output)
    req=pd.read_csv(RAW/'test.csv'); obs=pd.read_csv(RAW/'test_input.csv'); expected_ids=req.groupby(KEYS[:2],sort=False)['id']
    ordered=np.concatenate([ids.to_numpy() for _,ids in expected_ids]); xy=['x','y']
    if (len(actual)!=5837 or actual.columns.tolist()!=['id','x','y'] or req.id.duplicated().any()
            or not np.array_equal(actual.id,ordered) or not np.isfinite(actual[xy].to_numpy()).all()
            or not all(actual[k].dtype==np.float64 for k in xy)):
        raise ValueError('Invalid official mock row count, ids, order, schema or finiteness')
    if int(server.gateway.data_batch_counter)!=143:raise ValueError('Wrong number of official plays')
    fresh=RoleCorridorPredictor(); seed=28419; rng=np.random.default_rng(seed); parts=[]; times=[]
    by_play=obs.groupby(KEYS[:2],sort=False); sorted_official=actual.set_index('id',verify_integrity=True).sort_index()
    for key,r in req.groupby(KEYS[:2],sort=False):
        shuffled=r.iloc[rng.permutation(len(r))]; hist=by_play.get_group(key); hist=hist.iloc[rng.permutation(len(hist))]
        before=time.perf_counter_ns(); served=fresh.predict(shuffled,hist);times.append((time.perf_counter_ns()-before)/1e6)
        parts.append(served.assign(id=shuffled.id.to_numpy()))
    repeat=pd.concat(parts).set_index('id',verify_integrity=True).sort_index()
    pd.testing.assert_frame_equal(sorted_official[xy],repeat[xy],check_exact=True)
    merged=req.merge(actual,on='id',how='left',sort=False,validate='one_to_one')
    if not merged.id.equals(req.id) or merged[xy].isna().any().any():raise ValueError('Lost row IDs')
    forecasts=OUT/'mock_request_predictions.parquet';merged.to_parquet(forecasts,index=False)
    result=dict(rows=len(merged),plays=143,history_rows=len(obs),games=int(req.game_id.nunique()),schema=actual.dtypes.astype(str).to_dict(),
                finite=True,gateway_ids_and_order_exact=True,all_reordered_coordinates_bitwise_equal_after_fresh_load=True,
                shuffle_seed=seed,torch_threads=1,official_local_gateway_seconds=official_seconds,
                repeat_latency_ms={'median':float(np.median(times)),'p95':float(np.quantile(times,.95))},
                overall_elapsed_seconds=time.perf_counter()-start,cpu_seconds=time.process_time(),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                official_artifact_sha256=digest(output),keyed_predictions_sha256=digest(forecasts),
                input_sha256={name:digest(RAW/name) for name in ('test.csv','test_input.csv','kaggle_evaluation/nfl_gateway.py','kaggle_evaluation/nfl_inference_server.py')})
    write_json(HERE/'mock.json',result); print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__': main()
