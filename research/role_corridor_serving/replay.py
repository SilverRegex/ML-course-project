"""Replay from weekly observations alone, then compare the locked rows with both archives."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import resource
import time

from predictor import ROOT, HISTORY, KEYS, RoleCorridorPredictor, np, pd, torch

HERE = Path(__file__).resolve().parent
OUT = ROOT/'runtime/role_corridor_serving'
UPSTREAM = ROOT/'research/role_corridor'
FORECAST_SHA = 'bd82a23d764fbefe7cc958518309128a4af44d2d381fea4412ba27f37c0ac1d0'
RESULT_SHA = '82e43868d034d6a61986c94523ef88dff2ed59af3c811ecb20b6c0204059b88d'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def worker(week, shard, count):
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    t=time.perf_counter(); cb=RoleCorridorPredictor(); load_seconds=time.perf_counter()-t
    raw=pd.read_csv(ROOT/f'data/raw/train/input_2023_w{week}.csv',usecols=HISTORY)
    forecasts=[]; latencies=[]; direction_counts={'left':0,'right':0}
    rng=np.random.default_rng(28311+week*10+shard)
    for i,((game,play),hist) in enumerate(raw.groupby(KEYS[:2],sort=True)):
        if i%count!=shard: continue
        info=hist.loc[hist.player_to_predict,['nfl_id','num_frames_output']].drop_duplicates()
        horizon=int(info.num_frames_output.iloc[0]); n=len(info)
        req=pd.DataFrame({'game_id':int(game),'play_id':int(play),'nfl_id':np.repeat(info.nfl_id.to_numpy(),horizon),
                          'frame_id':np.tile(np.arange(1,horizon+1),n)}).iloc[rng.permutation(n*horizon)].reset_index(drop=True)
        history=hist.iloc[rng.permutation(len(hist))]
        t=time.perf_counter_ns();xy=cb.predict(req,history);latencies.append((time.perf_counter_ns()-t)/1e6)
        if list(xy.columns)!=['x','y'] or len(xy)!=len(req) or not np.isfinite(xy.to_numpy()).all():
            raise ValueError('Invalid callback output')
        forecasts.append(req.assign(week=week,pred_x=xy.x,pred_y=xy.y))
        direction_counts[hist.play_direction.iloc[0]]+=1
        if len(latencies)%100==0: print(f'week {week}, shard {shard}: {len(latencies)} plays',flush=True)
    return pd.concat(forecasts,ignore_index=True),latencies,dict(week=week,shard=shard,load_seconds=load_seconds,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,plays=len(latencies),directions=direction_counts)


def main():
    start=time.monotonic(); OUT.mkdir(exist_ok=True,parents=True)
    parts=[];times=[];worker_cost=[]
    with ProcessPoolExecutor(4,mp_context=mp.get_context('spawn')) as pool:
        tasks=[pool.submit(worker,w,j,2) for w in (17,18) for j in (0,1)]
        for future in as_completed(tasks):
            rows,lat,cost=future.result();parts.append(rows);times.extend(lat);worker_cost.append(cost)
    pred=pd.concat(parts).sort_values(KEYS).reset_index(drop=True)
    dest=OUT/'development.parquet';pred.to_parquet(dest,index=False)
    pred=pd.read_parquet(dest)
    if len(pred)!=62758 or pred.duplicated(KEYS).any() or pred.game_id.nunique()!=32 or len(times)!=1559:
        raise ValueError('Unexpected development cohort')
    if digest(UPSTREAM/'result.json')!=RESULT_SHA or digest(UPSTREAM/'forecasts.parquet')!=FORECAST_SHA:
        raise ValueError('Archived integrated model receipts differ')
    original=json.loads((UPSTREAM/'result.json').read_bytes()); refs=pd.read_parquet(UPSTREAM/'forecasts.parquet',columns=KEYS+['week','moving_x','moving_y']).sort_values(KEYS).reset_index(drop=True)
    truths=[]
    for w in (17,18):
        name=f'output_2023_w{w}.csv';path=ROOT/'data/raw/train'/name
        for n in (name, f'input_2023_w{w}.csv'):
            if digest(path.with_name(n))!=original['raw_input_sha256'][n]:raise ValueError(f'Raw file changed: {n}')
        truths.append(pd.read_csv(path,usecols=KEYS+['x','y']).assign(week=w))
    truth=pd.concat(truths).sort_values(KEYS).reset_index(drop=True)
    for f in (truth,refs):pd.testing.assert_frame_equal(f[KEYS+['week']],pred[KEYS+['week']],check_exact=True)
    xy=pred[['pred_x','pred_y']].to_numpy();arch=refs[['moving_x','moving_y']].to_numpy();delta=np.abs(xy-arch)
    scores={}
    for name,sel in [('all',np.ones(len(pred),bool)),('week17',pred.week==17),('week18',pred.week==18)]:
        rmse=float(np.mean(np.square(xy[sel]-truth.loc[sel,['x','y']].to_numpy()))**.5)
        upstream=original['full_scores']['moving'][name]
        scores[name]=dict(rows=int(np.sum(sel)),rmse_yards=rmse,upstream_rmse_yards=upstream,score_difference_yards=rmse-upstream)
        if abs(rmse-upstream)>2e-6:raise ValueError(f'Score replay mismatch: {name}: {scores[name]}')
    if np.max(delta)>2e-4:raise ValueError(f'Coordinate mismatch {np.max(delta)}')
    r=dict(rows=len(pred),plays=len(times),games=32,weeks=[17,18],scores=scores,all_keys_match_raw_and_archive=True,
           max_abs_coordinate_difference_yards=float(delta.max()),mean_abs_coordinate_difference_yards=float(delta.mean()),
           request_and_observation_orders='independently shuffled in every play; requests generated from observed flags and requested horizon',
           archive_sha256=FORECAST_SHA,upstream_result_sha256=RESULT_SHA,forecast_sha256=digest(dest),
           elapsed_seconds=time.monotonic()-start,workers=4,torch_threads_per_worker=1,latency_ms={'median':float(np.median(times)),'p95':float(np.quantile(times,.95))},
           worker_cost=sorted(worker_cost,key=lambda x:(x['week'],x['shard'])),cpu_seconds_including_workers=sum(resource.getrusage(resource.RUSAGE_CHILDREN)[:2])+time.process_time())
    write_json(HERE/'development.json',r);print(json.dumps(r,indent=2),flush=True)


if __name__=='__main__':main()
