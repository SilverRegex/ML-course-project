"""Regenerate the two members from raw releases, with a separate scoring process."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT))
from research.objective_transport.gateway import EqualMeanPredictor,serving,GAUSSIAN_SHA
from research.objective_transport.study import KEY,META,check,sha,write

RAW={17:'c44be941c5072c786cdbdd9f7b1bd66fe3ee64f840ee6f355bc3691dc2def1da',18:'ead5883c9d27d4c7e7c2f9162649d23a06f83a0b7b27a70ad117d4dcc99541f2'}


def produce(week,part,total,root):
    check(week in RAW and 0<=part<total and total>0 and os.getenv('CUDA_VISIBLE_DEVICES')=='','Invalid replay shard')
    torch.set_num_threads(1);torch.set_num_interop_threads(1);net=EqualMeanPredictor();start=time.monotonic()
    source=ROOT/f'data/raw/train/input_2023_w{week}.csv';check(sha(source)==RAW[week],'Changed tracking inputs');dest=root/f'w{week}_{part}';dest.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(ROOT/'research/episodic_release_adapter'));from predict import seal
    abi=seal([source,dest,Path(sys.base_prefix),ROOT/'.venv-neural',Path('/usr/lib'),Path('/usr/share/zoneinfo'),Path('/sys/devices/system/cpu'),Path('/proc/cpuinfo')])
    for blocked in (ROOT/f'data/raw/train/output_2023_w{week}.csv',ROOT/'runtime/objective_transport/forecasts.parquet',ROOT/'research/role_corridor_energy/means.parquet'):
        try:
            with blocked.open('rb') as stream:stream.read(1)
        except PermissionError:continue
        raise ValueError('Unexpected archive or label access')
    data=pd.read_csv(source,usecols=serving.HISTORY);rng=np.random.default_rng(37191+week*10+part);rows=[];calls=[0,0]
    def hit(k):
        def hook(*_):calls[k]+=1
        return hook
    hooks=[net.integrated.corridor.model.backbone.encoder.register_forward_hook(hit(0)),net.gaussian.encoder.register_forward_hook(hit(1))]
    for n,((g,p),obs) in enumerate(data.groupby(KEY[:2],sort=True)):
        if n%total!=part:continue
        players=obs.loc[obs.player_to_predict,['nfl_id','num_frames_output']].drop_duplicates();h=int(players.num_frames_output.iat[0]);req=pd.DataFrame(dict(game_id=g,play_id=p,nfl_id=np.repeat(players.nfl_id.to_numpy(),h),frame_id=np.tile(np.arange(1,h+1),len(players))))
        req=req.iloc[rng.permutation(len(req))].reset_index(drop=True);obs=obs.iloc[rng.permutation(len(obs))];i,gaussian=net.members(req,obs)
        req['week']=week;req[['integrated_x','integrated_y']]=i;req[['gaussian_x','gaussian_y']]=gaussian;req[['direct_mean_x','direct_mean_y']]=(i+gaussian)*.5;rows.append(req)
    for h in hooks:h.remove()
    check(calls==[len(rows)]*2,'Unexpected inference cost');f=pd.concat(rows,ignore_index=True).sort_values(KEY,ignore_index=True);p=dest/'points.parquet';f.to_parquet(p,index=False)
    write(dest/'seal.json',dict(shard=part,shards=total,week=week,input_sha256=RAW[week],gaussian_sha256=GAUSSIAN_SHA,encoder_calls=calls,rows=len(f),plays=len(rows),landlock=abi,table_sha256=sha(p),seconds=time.monotonic()-start))
    print(week,part,len(rows),len(f),calls,flush=True)


def audit(root,total,out):
    from research.role_priority.diagnostics_routing import checked_bytes,read_truth,SNAPSHOT,SNAPSHOT_HASH
    rec=[];tables=[]
    for week in RAW:
        for part in range(total):
            d=root/f'w{week}_{part}';s=json.loads((d/'seal.json').read_bytes());check((s['shard'],s['shards'],s['week'],s['input_sha256'],s['landlock']>0)==(part,total,week,RAW[week],True) and s['table_sha256']==sha(d/'points.parquet') and s['encoder_calls']==[s['plays']]*2,'Wrong shard')
            rec.append(s);tables.append(pd.read_parquet(d/'points.parquet'))
    f=pd.concat(tables).sort_values(KEY,ignore_index=True);truth,raw=read_truth(json.loads(checked_bytes(SNAPSHOT,SNAPSHOT_HASH)))
    ref=ROOT/'runtime/objective_transport/forecasts.parquet';check(sha(ref)=='a295a3b87514472cefb42855a58a21281d817b34a15865930f0cc1bf23731f60','Wrong sealed comparison')
    old=pd.read_parquet(ref);check(f[META].equals(truth[META]) and f[META].equals(old[META]) and len(f)==62758 and not f.duplicated(KEY).any(),'Wrong raw request roster');y=truth[['x','y']].to_numpy();result={}
    for name in ('integrated','gaussian','direct_mean'):
        xy=[name+'_x',name+'_y'];a=f[xy].to_numpy();b=old[xy].to_numpy();delta=np.max(abs(a-b));rmse=float(np.sqrt(np.square(a-y).mean()));rmse_ref=float(np.sqrt(np.square(b-y).mean()));check(delta<=.0002 and abs(rmse-rmse_ref)<=.000002,'Coordinate replay mismatch: '+name)
        result[name]=dict(max_abs_coordinate_delta_yards=float(delta),raw_release_rmse_yards=rmse,archive_rmse_yards=rmse_ref)
    cost=np.sum([s['encoder_calls'] for s in rec],axis=0).tolist();check(cost==[1559,1559],'Unexpected number of encoder calls')
    report=dict(scores=result,raw_rows=len(f),games=32,plays=1559,encoder_calls=cost,shards=rec,shuffled_request_and_history=True,raw_sha256=raw,gateway_sha256=sha(HERE/'gateway.py'),replay_sha256=sha(Path(__file__)))
    write(out,report);print(json.dumps(result,indent=2))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('action',choices=['produce','audit']);cli.add_argument('root',type=Path);cli.add_argument('--shards',type=int,default=2);cli.add_argument('--part',type=int);cli.add_argument('--week',type=int);cli.add_argument('--output',type=Path,default=HERE/'raw_release.json');args=cli.parse_args()
    if args.action=='produce':produce(args.week,args.part,args.shards,args.root)
    else:audit(args.root,args.shards,args.output)
