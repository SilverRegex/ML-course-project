"""Replay shuffled raw observations first, then check the four-path transfer archive."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
from pathlib import Path
import resource
import time

import numpy as np
import pandas as pd
import torch

from .evidence import RAW, RUN, TRANSFER, environment, require_hash, save_frame, sha, upstream, write_json
from .predictor import RoleEnergyPredictor, serving

KEYS = serving.KEYS
COORD_TOL = 2e-4
RMSE_TOL = 2e-6


def configure_worker():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def worker(week, shard, count):
    started = time.perf_counter()
    cb = RoleEnergyPredictor()
    load = time.perf_counter() - started
    calls = []
    hook = cb.corridor.model.backbone.encoder.register_forward_hook(lambda *_: calls.append(1))
    raw = pd.read_csv(RAW/f'train/input_2023_w{week}.csv', usecols=serving.HISTORY)
    rng = np.random.default_rng(37191 + 10*week + shard)
    rows, probs, latency = [], [], []
    try:
        for i, ((game, play), hist) in enumerate(raw.groupby(KEYS[:2], sort=True)):
            if i % count != shard:
                continue
            players = hist.loc[hist.player_to_predict, ['nfl_id','num_frames_output','player_role']].drop_duplicates()
            h = int(players.num_frames_output.iloc[0])
            req = pd.DataFrame(dict(game_id=game, play_id=play, nfl_id=np.repeat(players.nfl_id.to_numpy(),h),
                                    frame_id=np.tile(np.arange(1,h+1),len(players))))
            req = req.iloc[rng.permutation(len(req))].reset_index(drop=True)
            hist = hist.iloc[rng.permutation(len(hist))]
            start = time.perf_counter_ns()
            out = cb.forecast(req, hist)
            latency.append((time.perf_counter_ns()-start)/1e6)
            if len(calls) != len(latency):
                raise RuntimeError('Expected exactly one role encoder pass per callback')
            row = req.assign(week=week, horizon=h, play_direction=hist.play_direction.iloc[0],
                             player_role=req.nfl_id.map(players.set_index('nfl_id').player_role),
                             pred_x=out.coordinates.x, pred_y=out.coordinates.y, native_x=out.native[:,0],native_y=out.native[:,1])
            columns = [f'offset_{k}_{a}' for k in range(4) for a in 'xy']
            row[columns] = out.offsets.reshape(len(req),8)
            rows.append(row)
            probs.append([game,play,*out.probabilities])
            if len(latency)%200==0:
                print(f'Week {week} shard {shard}: {len(latency)} plays verified',flush=True)
    finally:
        hook.remove()
    cost = dict(week=week,shard=shard,load_seconds=load,encoder_calls=len(calls),peak_worker_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return pd.concat(rows,ignore_index=True),probs,latency,cost


def summarize(pred, reference, truth, offsets, probabilities, target_score):
    pcols = [f'player_energy_{k}' for k in range(4)]
    p = probabilities.set_index(KEYS[:2],verify_integrity=True).loc[pd.MultiIndex.from_frame(pred[KEYS[:2]]),pcols].to_numpy()
    if not np.isfinite(p).all() or not (p>0).all() or not np.allclose(p.sum(axis=1),1,rtol=0,atol=1e-12):
        raise ValueError('Invalid scene probabilities')
    z = pred[[f'offset_{k}_{a}' for k in range(4) for a in 'xy']].to_numpy().reshape(-1,4,2)
    native = pred[['native_x','native_y']].to_numpy(); point=pred[['pred_x','pred_y']].to_numpy()
    expect = native + np.einsum('rk,rkd->rd',p,z)
    np.testing.assert_allclose(point,expect,rtol=0,atol=1e-12)
    archived=reference[['player_energy_x','player_energy_y']].to_numpy();y=truth[['x','y']].to_numpy();difference=np.abs(point-archived)
    checks=dict(native_max_abs_difference_yards=float(np.abs(native-reference[['native_x','native_y']].to_numpy()).max()),
                path_offset_max_abs_difference_yards=float(np.abs(z-offsets).max()),
                point_max_abs_difference_yards=float(difference.max()),mean_abs_difference_yards=float(difference.mean()),
                point_coordinates_bitwise_equal=int(np.count_nonzero(point==archived)),coordinates=int(point.size),
                max_abs_weighted_mean_reconstruction_difference_yards=float(np.abs(point-expect).max()))
    if max(checks[k] for k in ('native_max_abs_difference_yards','path_offset_max_abs_difference_yards','point_max_abs_difference_yards'))>COORD_TOL:
        raise ValueError(f'Raw replay exceeds transfer parity tolerances: {checks}')
    selections={'all':np.ones(len(pred),bool),'left':pred.play_direction.eq('left'),'right':pred.play_direction.eq('right'),
                'week17':pred.week.eq(17),'week18':pred.week.eq(18)}
    scores={}
    for name,ix in selections.items():
        rmse=float(np.sqrt(np.mean((point[ix]-y[ix])**2)));ref=float(np.sqrt(np.mean((archived[ix]-y[ix])**2)))
        scores[name]=dict(rows=int(np.sum(ix)),plays=len(pred.loc[ix,KEYS[:2]].drop_duplicates()),rmse_yards=rmse,archive_rmse_yards=ref,
                          rmse_difference_yards=rmse-ref,max_abs_coordinate_difference_yards=float(difference[ix].max()))
        if abs(rmse-ref)>RMSE_TOL:raise ValueError(f'RMSE mismatch for {name}')
    if abs(scores['all']['archive_rmse_yards']-target_score)>1e-12:raise ValueError('Upstream verified RMSE differs')
    return checks,scores


def replay(out):
    environment();seal,_,_=upstream();out.mkdir(parents=True,exist_ok=False);start=time.perf_counter()
    for w in (17,18):require_hash(RAW/f'train/input_2023_w{w}.csv',seal['raw_inputs_sha256'][str(w)])
    parts=[];weights=[];times=[];cost=[]
    with ProcessPoolExecutor(3,mp_context=mp.get_context('spawn'),initializer=configure_worker) as pool:
        tasks=[pool.submit(worker,w,s,3) for w in (17,18) for s in range(3)]
        for f in as_completed(tasks):
            rows,probs,ms,stats=f.result();parts.append(rows);weights.extend(probs);times.extend(ms);cost.append(stats)
    pred=pd.concat(parts,ignore_index=True).sort_values(KEYS).reset_index(drop=True);pcols=[f'player_energy_{k}' for k in range(4)]
    w=pd.DataFrame(weights,columns=KEYS[:2]+pcols).sort_values(KEYS[:2]).reset_index(drop=True)
    if len(pred)!=62758 or pred.duplicated(KEYS).any() or pred.game_id.nunique()!=32 or len(w)!=1559 or w.duplicated(KEYS[:2]).any():raise ValueError('Incomplete reconstruction')
    path=out/'forecasts.parquet';save_frame(path,pred);wp=out/'probabilities.parquet';save_frame(wp,w)
    # Scoring opens labels and transfer forecasts only after publishing reconstructed rows.
    generated_seconds=time.perf_counter()-start
    for name,h in seal['hashes'].items():require_hash(TRANSFER/'release'/name,h)
    record=json.loads((TRANSFER/'evaluation/result.json').read_bytes());truth=[]
    for week in (17,18):
        rel=f'data/raw/train/output_2023_w{week}.csv';require_hash(RAW/'train'/Path(rel).name,record['raw_sha256'][rel]);truth.append(pd.read_csv(RAW/'train'/Path(rel).name,usecols=KEYS+['x','y'],float_precision='round_trip').assign(week=week))
    truth=pd.concat(truth,ignore_index=True).sort_values(KEYS).reset_index(drop=True)
    reference=pd.read_parquet(TRANSFER/'release/means.parquet');arch_w=pd.read_parquet(TRANSFER/'release/probabilities.parquet')
    pd.testing.assert_frame_equal(pred[KEYS+['week']],truth[KEYS+['week']],check_exact=True)
    match=KEYS+['week','player_role','horizon','play_direction'];pd.testing.assert_frame_equal(pred[match],reference[match],check_exact=True)
    pd.testing.assert_frame_equal(w[KEYS[:2]],arch_w[KEYS[:2]],check_exact=True)
    with np.load(TRANSFER/'release/offsets.npz') as archive:
        checks,scores=summarize(pred,reference,truth,archive['player_energy'],w,record['scores']['all']['rmse_yards']['player_energy'])
    checks['max_abs_probability_difference']=float(np.max(np.abs(w[pcols].to_numpy()-arch_w[pcols].to_numpy())))
    if checks['max_abs_probability_difference']>1e-5:raise ValueError('Probability replay mismatch')
    report=dict(rows=len(pred),plays=len(w),games=32,weeks=[17,18],scores=scores,parity=checks,
                encoder_calls=sum(v['encoder_calls'] for v in cost),raw_and_archived_keys_exact=True,request_and_history_independently_shuffled=True,
                workers=3,torch_threads_per_worker=1,worker_tasks=cost,peak_worker_rss_kib=max(d['peak_worker_rss_kib'] for d in cost),
                parent_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,cpu_seconds_including_workers=time.process_time()+sum(resource.getrusage(resource.RUSAGE_CHILDREN)[:2]),
                inference_generation_seconds=generated_seconds,total_wall_seconds=time.perf_counter()-start,latency_ms={'median':float(np.median(times)),'p95':float(np.quantile(times,.95))},
                forecasts_sha256=sha(path),probabilities_sha256=sha(wp),target_hashes=seal['hashes'],raw_sha256=record['raw_sha256'],
                coordinate_tolerance_yards=COORD_TOL,rmse_tolerance_yards=RMSE_TOL,probability_tolerance=1e-5)
    write_json(out/'receipt.json',report);print(json.dumps({'scores':scores,'checks':checks,'encoder_calls':report['encoder_calls']},indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=RUN/'development_replay');replay(p.parse_args().output)
