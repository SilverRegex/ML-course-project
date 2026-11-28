"""Audit the final fit from shuffled raw observations in label-denied CPU processes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent;sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT/'scripts')]
from research.persistent_motion_modes.serve import PlayForecaster,serving
from research.persistent_motion_modes.study import PROTO,ARMS,source,load_points
from research.energy_seed_mean import evaluate as stats
from research.objective_transport.raw_replay import RAW
from research.seed_objective_ensemble.replay import seal,request
from research.trajectory_verification import verify as auditor

KEY=stats.KEYS;sha,read,dump,check=stats.sha,stats.read,stats.dump,stats.check


def worker(run,replay,w,part):
    ck=run/'persistent/model.pt';receipt=read(run/'persistent/fit.json');check(receipt['source']==source() and receipt['protocol']==PROTO and receipt['arm']=='persistent','Wrong readout receipt');net=PlayForecaster(ck,receipt['checkpoint']);folder=replay/f'w{w}_{part}';folder.mkdir(exist_ok=False);src=ROOT/f'data/raw/train/input_2023_w{w}.csv';check(sha(src)==RAW[w],'Wrong release inputs');code=sha(Path(__file__));model_code=sha(HERE/'serve.py');
    abi=seal([src,folder,Path(sys.base_prefix),ROOT/'.venv-neural',Path('/usr/lib'),Path('/usr/share/zoneinfo'),Path('/sys/devices/system/cpu'),Path('/proc/cpuinfo')]);check(abi>0,'No read isolation')
    for p in (ROOT/f'data/raw/train/output_2023_w{w}.csv',ROOT/'runtime/late_defender_specialist/validation.npz',run/'points.parquet',ROOT/'runtime/objective_transport/forecasts.parquet'):
        try:
            with p.open('rb') as f:f.read(1)
        except PermissionError:continue
        raise ValueError('Forbidden input readable: '+str(p))
    counter=[0,0];
    def hook(i):
        def count(*_):counter[i]+=1
        return count
    hooks=[net.net.integrated.corridor.model.backbone.encoder.register_forward_hook(hook(0)),net.net.gaussian.encoder.register_forward_hook(hook(1))]
    rng=np.random.default_rng(7519+4*w+part);tables=[]
    for j,((g,k),obs) in enumerate(pd.read_csv(src,usecols=serving.HISTORY).groupby(KEY[:2],sort=True)):
        if j%4!=part:continue
        req,obs=request(g,k,obs,rng);pts=net.members(req,obs);f=req.copy();f['week']=w
        for n,v in pts.items():check(v.shape==(len(req),2) and np.isfinite(v).all(),'Bad release coordinates');f[[n+'_x',n+'_y']]=v
        tables.append(f)
    for h in hooks:h.remove()
    check(counter==[len(tables)]*2,'Expected exactly two backbone evaluations per play');tab=pd.concat(tables).sort_values(KEY,ignore_index=True);p=folder/'points.parquet';tab.to_parquet(p,index=False);dump(folder/'seal.json',dict(week=w,part=part,plays=len(tables),rows=len(tab),calls=counter,source=code,gateway=model_code,points=sha(p),model=receipt['checkpoint'],observations=RAW[w],landlock=abi))


def verify(run,replay):
    f,se=load_points(run);raw,hashes=stats.read_truth(json.loads(stats.checked_bytes(stats.SNAPSHOT,stats.SNAPSHOT_HASH)));y=raw[['x','y']].to_numpy();shards=[];rows=[]
    for w in (17,18):
        for part in range(4):
            d=replay/f'w{w}_{part}';s=read(d/'seal.json');p=d/'points.parquet';check((s['week'],s['part'],s['source'],s['gateway'],s['points'],s['observations'],s['model'])==(w,part,sha(Path(__file__)),sha(HERE/'serve.py'),sha(p),RAW[w],se['fits']['persistent']['checkpoint']) and s['landlock']>0 and s['calls']==[s['plays']]*2,'Invalid raw replay shard');shards.append(s);rows.append(pd.read_parquet(p))
    z=pd.concat(rows).sort_values(KEY,ignore_index=True);check(len(z)==62758 and not z.duplicated(KEY).any() and sum(s['plays'] for s in shards)==1559 and z.game_id.nunique()==32 and z[KEY+['week']].equals(raw[KEY+['week']]) and f[KEY+['week']].equals(raw[KEY+['week']]),'Different original key order');report=read(run/'fixed_final/result.json');scores={};old=ROOT/'runtime/objective_transport/forecasts.parquet';check(sha(old)=='a295a3b87514472cefb42855a58a21281d817b34a15865930f0cc1bf23731f60','Changed Gaussian');g=stats.xy(pd.read_parquet(old),'gaussian')
    for n in ('parent','gaussian','persistent','pair_persistent'):
        ref=g if n=='gaussian' else stats.xy(f,n);new=stats.xy(z,n);delta=float(abs(ref-new).max());rmse=float(np.sqrt(np.mean((new-y)**2)));score_diff=abs(rmse-float(np.sqrt(np.mean((ref-y)**2))));check(delta<=.0002 and score_diff<=.000002,'Raw forecast disagrees: '+n);scores[n]=dict(rmse=rmse,max_component_difference=delta,pooled_difference=score_diff)
    sym=ROOT/'runtime/receiver_goal_response/replay_final/points.parquet';s=read(ROOT/'research/receiver_goal_response/fixed_final/verification.json');check(sha(sym)==s['seal']['points'],'Wrong prior numerical best');st=pd.read_parquet(sym);check(st[KEY].equals(z[KEY]),'Incumbent labels differ');cand=stats.xy(z,'pair_persistent');prior=stats.xy(st,'symmetric');err=lambda v:np.square(v-y).sum(1);a,b=err(cand),err(prior);pair=stats.paired_game_bootstrap(a,b,z.game_id,2000,0);gs=pd.DataFrame(dict(a=a,b=b,g=z.game_id)).groupby('g').sum();pair['wins']=int((gs.a<gs.b).sum());pair['interpretation']='exploratory paired comparison with the prior numerical best'
    # The general independent scorer rereads both original weekly input/output files.
    from unittest.mock import patch
    def inputs(_):return f,report['scores'],pd.read_csv(run/'fixed_final/games.csv'),sha(run/'fixed_final/result.json')
    with patch.object(auditor,'predictions',inputs):check_scores=auditor.verify('persistent_motion_modes')
    dump(replay/'verification.json',dict(scores=scores,prior_symmetric=pair,raw=hashes,keys=62758,plays=1559,games=32,absolute_success=scores['pair_persistent']['rmse']<=.45,score_verification=check_scores,shards=shards));print(scores,pair,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['run','worker','verify']);p.add_argument('run',type=Path);p.add_argument('replay',type=Path);p.add_argument('--week',type=int,choices=(17,18));p.add_argument('--part',type=int,choices=range(4));a=p.parse_args();check(os.getenv('CUDA_VISIBLE_DEVICES')=='','Use CPU only');torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if a.stage=='worker':worker(a.run,a.replay,a.week,a.part);return
    if a.stage=='run':
        a.replay.mkdir(parents=True,exist_ok=False)
        def one(item):
            w,k=item
            with (a.replay/f'w{w}_{k}.log').open('x') as f:subprocess.run([sys.executable,'-Bu',str(HERE/'replay.py'),'worker',str(a.run),str(a.replay),'--week',str(w),'--part',str(k)],check=True,stdout=f,stderr=subprocess.STDOUT)
        with ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(one,[(w,k) for w in (17,18) for k in range(4)]))
    verify(a.run,a.replay)

if __name__=='__main__':main()
