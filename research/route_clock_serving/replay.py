"""Observation-only CPU replay with a per-play independent check of the history clock."""
import argparse
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import polars as pl
import pyarrow.parquet
import torch

ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT/'scripts')]
from nfl_route_history import landmark_histories
from research.route_clock_serving import predictor as entry
from research.route_clock_serving.fetch import ACCEPT, FINAL, HERE, SEEDS, check, evaluations, read, sha, write
from research.role_energy_serving.predictor import ENERGY_SHA
from research.seed_objective_ensemble.replay import request, seal
from research.objective_transport.raw_replay import RAW

PRIOR=ROOT/'research/landmark_control_replay/raw'; ROLE=ROOT/'research/role_corridor_energy/means.parquet';KEY=entry.serving.KEYS
BLOCKED=[*(ROOT/f'data/raw/train/output_2023_w{week}.csv' for week in (17,18)),ROOT/'data/cache/leading_reference/data.pkl',ROOT/'data/cache/sequences.pkl',
         FINAL/'comparison/forecasts.parquet',FINAL/'comparison/result.json',PRIOR/'points.parquet',ROLE,ROOT/'runtime/objective_transport/forecasts.parquet']


def binding():
    record=read(HERE/'fetch.json');_,reports=evaluations();check(sha(HERE/'protocol.md')==record['protocol']=='432ba7ab31f59521bf5212c361ed1fc471a767886c26936407cff6adc898538a' and
        record['fetch_source']==sha(HERE/'fetch.py') and record['acceptance']==ACCEPT and record['source_blobs']==reports[0]['training_source_sha256'] and
        [item['sha256'] for item in record['weights']]==list(SEEDS),'Wrong acquisition or preregistration')
    deps=[HERE/file for file in ('fetch.py','predictor.py','replay.py','protocol.md')]+[ROOT/name for name in ('src/nfl_champion.py','src/nfl_route_clock.py','src/nfl_route_history.py','src/nfl_leading_dataset.py',
        'research/role_energy_serving/predictor.py','research/role_corridor_serving/predictor.py','research/role_corridor_energy/release_data.py','research/joint_energy_decoder/scene.py',
        'research/flight_corridor/features.py','src/nfl_role_decomposition.py','research/seed_objective_ensemble/replay.py','research/episodic_release_adapter/predict.py')]
    return dict(fetch=sha(HERE/'fetch.json'),weights=[*SEEDS,entry.serving.ROLE_SHA,entry.serving.HEAD_SHA,ENERGY_SHA],dependencies={str(path.relative_to(ROOT)):sha(path) for path in deps})


def worker(out,week,part):
    start=time.monotonic();pins=binding();net=entry.predictor();_,reports=evaluations();check(net.training_sources==[report['training_source_sha256'] for report in reports] and
            net.training_states==[report['source_training_state_sha256'] for report in reports],'Training provenance differs')
    dest=out/f'w{week}_{part}';dest.mkdir(exist_ok=False);path=ROOT/f'data/raw/train/input_2023_w{week}.csv';check(sha(path)==RAW[week],'Wrong observations')
    abi=seal([path,dest,Path(sys.base_prefix),ROOT/'.venv-neural',Path('/usr/lib'),Path('/usr/share/zoneinfo'),Path('/sys/devices/system/cpu'),Path('/proc/cpuinfo')]);check(abi>0,'No filesystem isolation')
    for blocked in BLOCKED:
        try:
            with blocked.open('rb') as stream:stream.read(1)
        except PermissionError:continue
        raise ValueError('Readable forbidden source: '+str(blocked))
    sample=net.landmarks;members=net.members;captured=[];diffs=[];lengths=[];counts=[0]*3
    def audited(play):
        value=sample(play);receiver,=np.flatnonzero(play.roles=='Targeted Receiver');ref=landmark_histories(play.motion[...,:2],play.ball,receiver,net.center,net.scale)[...,:4]
        diff=float(np.max(np.abs(value-ref)));check(diff<=1e-6,'Wrong synchronized times or padding');diffs.append(diff);lengths.append(play.motion.shape[1]);return value
    def capture(req,obs):
        result=members(req,obs);captured.append(result);return result
    def counter(index):
        def hit(*_):counts[index]+=1
        return hit
    net.landmarks=audited;net.members=capture;hooks=[model.register_forward_hook(counter(index)) for index,model in enumerate([*[model.encoder for model in net.models],net.role.corridor.model.backbone.encoder])]
    raw=pd.read_csv(path,usecols=entry.serving.HISTORY);tables=[];rng=np.random.default_rng(281000+week*10+part)
    for ordinal,((game,play),obs) in enumerate(raw.groupby(KEY[:2],sort=True)):
        if ordinal%4!=part:continue
        req,history=request(game,play,obs,rng);use_polars=len(tables)%2==0
        result=entry.predict(pl.from_pandas(req),pl.from_pandas(history)) if use_polars else entry.predict(req,history)
        check(list(result.columns)==['x','y'] and isinstance(result,pl.DataFrame if use_polars else pd.DataFrame) and len(captured)==1,'Invalid callback')
        first,second,role=captured.pop();frame=req.assign(week=week);points=dict(seed0=first,seed1=second,role=role,seed_mean=(first+second)*.5,candidate=result.to_numpy())
        for name,value in points.items():
            check(value.shape==(len(req),2) and np.isfinite(value).all(),'Incomplete output');frame[[name+'_x',name+'_y']]=value
        tables.append(frame)
        if len(tables)%32==0:print('Completed',len(tables),'plays',round(time.monotonic()-start,1),'s',flush=True)
    for hook in hooks:hook.remove()
    check(counts==[len(tables)]*3 and len(diffs)==len(tables),'Wrong forward/check count');frame=pd.concat(tables).sort_values(KEY,ignore_index=True);path=dest/'points.parquet';frame.to_parquet(path,index=False)
    write(dest/'seal.json',dict(binding=pins,week=week,part=part,input_sha256=RAW[week],points=sha(path),rows=len(frame),plays=len(tables),calls=counts,abi=abi,
          denied=[str(path.relative_to(ROOT)) for path in BLOCKED],affinity=sorted(os.sched_getaffinity(0)),max_history_difference=max(diffs),
          history_bins=[sum(length<20 for length in lengths),sum(20<=length<=39 for length in lengths),sum(length>39 for length in lengths)],seconds=time.monotonic()-start));print('Sealed',len(frame),'rows',flush=True)


def collect(out):
    pins=binding();tables=[];seals=[];records=[]
    for week in (17,18):
        for part in range(4):
            folder=out/f'w{week}_{part}';record=read(folder/'seal.json');path=folder/'points.parquet'
            check((record['week'],record['part'],record['binding'],record['input_sha256'],record['points'])==(week,part,pins,RAW[week],sha(path)) and record['calls']==[record['plays']]*3 and
                record['abi']>0 and record['denied']==[str(path.relative_to(ROOT)) for path in BLOCKED],'Changed shard');tables.append(pd.read_parquet(path));seals.append(sha(folder/'seal.json'));records.append(record)
    frame=pd.concat(tables).sort_values(KEY,ignore_index=True);plays=len(frame[KEY[:2]].drop_duplicates());games=frame.game_id.nunique()
    check(not frame.duplicated(KEY).any() and (len(frame),plays,games)==(62758,1559,32) and sum(record['plays'] for record in records)==plays,'Incomplete release coverage')
    path=out/'points.parquet';check(not path.exists(),'Refusing overwrite');frame.to_parquet(path,index=False)
    write(out/'seal.json',dict(binding=pins,points=sha(path),shards=seals,rows=len(frame),plays=plays,games=games,forwards_per_member=plays,
          history_bins=np.sum([record['history_bins'] for record in records],axis=0).tolist(),max_history_difference=max(record['max_history_difference'] for record in records)));print('Sealed',len(frame),'rows',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['worker','collect']);parser.add_argument('out',type=Path);parser.add_argument('--week',type=int,choices=[17,18]);parser.add_argument('--part',type=int,choices=range(4));args=parser.parse_args()
    check(args.out.resolve().parent==HERE and len(os.sched_getaffinity(0))<=12 and os.environ.get('CUDA_VISIBLE_DEVICES')=='','Local CPU only');torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if args.action=='worker':worker(args.out.resolve(),args.week,args.part)
    else:collect(args.out.resolve())
