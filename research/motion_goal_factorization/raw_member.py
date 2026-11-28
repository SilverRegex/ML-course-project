"""Score one fixed final motion/goal member from original observations, before the other jobs finish."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from nfl_motion_goal import MotionGoalModel
from research.energy_seed_mean.evaluate import check,sha,read,dump
from research.scene_relative_risk.raw_single import serving,RAW,TRUTH,KEY,request,seal


def bindings(run, form, seed):
    record=read(run/'export.json');r=record['export'];ck=serving.load_pinned(run/'final.pt',r['sha256']);c=ck['conditions'];norm=c['normalization'];sources=c['training_identity']['source_sha256']
    check((ck['model'],ck['model_kind'],ck['selection'],ck['epoch'],c['arguments']['seed'],ck['controls'])==('discovery_motion_goal','ema','fixed_final_pass',120,seed,{'form':form}),'Different fit or selection')
    check(c['git_commit']==read(Path(__file__).with_name('verified_start.json'))['start']['commit'] and c['training_plays']==12544 and c['validation_target_rows']==62758 and norm['contract_sha256']==serving.NORM_SHA and ck['source_training_state_sha256']==r['source_training_state_sha256'] and ck['rmse_yards']==r['rmse_yards'],'State/cohort identity mismatch')
    check(all(sha(ROOT/name)==sources[name] for name in ('src/nfl_motion_goal.py','src/nfl_champion.py','src/nfl_exploration_common.py','src/nfl_robust_losses.py')),'Wrong model implementation')
    return ck,norm,r


def fetch(run,form,seed):
    start=read(Path(__file__).with_name('verified_start.json'))['start'];ops=Path(start['ops']);release=ops.parents[2];name=f'goal_{form}_seed{seed}';train=ops/'full/runs'/name;review=release.parent.parent/'reviews'/('motion_goal_'+name+'_'+start['commit'][:12]);cmd=[str(release/'.venv-neural/bin/python'),str(release/'scripts/export_discovery_final.py'),'--run',str(train),'--expected-passes','120','--output',str(review/'final.pt')]
    ssh=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','t_a800'];program='''import json,os,sys,subprocess
from pathlib import Path
cmd=json.loads(sys.argv[1]);run=Path(sys.argv[2]);output=Path(cmd[-1]);s=json.loads((run/'status.json').read_bytes());assert s['state']=='complete' and s['pass']==120 and (run/'result.json').is_file();output.parent.mkdir(exist_ok=False);r=subprocess.run(cmd,capture_output=True,text=True,check=True,env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'});print(json.dumps({'export':json.loads(r.stdout),'command':cmd}))'''
    check(not run.exists(),'Destination exists');proc=subprocess.run(ssh+[shlex.join([cmd[0],'-',json.dumps(cmd),str(train)])],input=program,capture_output=True,text=True);check(proc.returncode==0,'Remote export failed: '+proc.stderr[-1200:]);rec=json.loads(proc.stdout);run.mkdir(parents=True,exist_ok=False);dump(run/'export.json',rec)
    with (run/'final.pt').open('xb') as dest:subprocess.run(ssh+[shlex.join(['cat',cmd[-1]])],stdout=dest,check=True,timeout=120)
    bindings(run,form,seed)


@torch.inference_mode()
def worker(run,form,seed,week,part):
    ck,norm,exp=bindings(run,form,seed);net=MotionGoalModel(hidden_dim=ck['hidden_dim'],**ck['controls']).eval();net.load_state_dict(ck['state_dict']);mu,sd=[np.array([norm[k][c] for c in ('dx','dy')]) for k in ('target_mean','target_std')];src=ROOT/f'data/raw/train/input_2023_w{week}.csv';dest=run/f'w{week}_{part}';check(sha(src)==RAW[week],'Raw input hash mismatch');dest.mkdir(exist_ok=False);abi=seal([src,dest,Path(sys.base_prefix),ROOT/'.venv-neural',Path('/usr/lib'),Path('/usr/share/zoneinfo'),Path('/sys/devices/system/cpu'),Path('/proc/cpuinfo')]);check(abi>0,'No read isolation')
    for denied in [ROOT/f'data/raw/train/output_2023_w{week}.csv',ROOT/'runtime/objective_transport/forecasts.parquet']:
        try:denied.read_bytes()
        except PermissionError:continue
        raise ValueError('Unexpected permission for '+str(denied))
    rng=np.random.default_rng(351+week*10+part);rows=[]
    for i,((g,k),obs) in enumerate(pd.read_csv(src,usecols=serving.HISTORY).groupby(KEY[:2],sort=True)):
        if i%2!=part:continue
        req,obs=request(g,k,obs,rng);p=serving.parse_play(req,obs);b=serving.encode(p,norm);m=net(b)['mean'][0,:p.targets,:p.horizon].double().numpy();v=(p.release[:p.targets,None]+(-1 if p.left else 1)*(m*sd+mu)).reshape(-1,2)[p.take];check(v.shape==(len(req),2) and np.isfinite(v).all(),'Incomplete path');req[['pred_x','pred_y']]=v;rows.append(req)
    f=pd.concat(rows).sort_values(KEY,ignore_index=True);path=dest/'points.parquet';f.to_parquet(path,index=False);dump(dest/'seal.json',dict(week=week,part=part,weights=exp['sha256'],raw=RAW[week],rows=len(f),plays=len(rows),points=sha(path),landlock=abi))


def audit(run,form,seed):
    _,_,exp=bindings(run,form,seed);parts=[];labels=[];receipts=[]
    for w in (17,18):
        for part in (0,1):
            d=run/f'w{w}_{part}';p=d/'points.parquet';s=read(d/'seal.json');check((s['week'],s['part'],s['raw'],s['weights'],s['points'])==(w,part,RAW[w],exp['sha256'],sha(p)) and s['landlock']>0,'Changed release file');parts.append(pd.read_parquet(p));receipts.append(s)
        p=ROOT/f'data/raw/train/output_2023_w{w}.csv';check(sha(p)==TRUTH[w],'Wrong labels');labels.append(pd.read_csv(p,usecols=KEY+['x','y'],float_precision='round_trip').assign(week=w))
    f=pd.concat(parts).sort_values(KEY,ignore_index=True);y=pd.concat(labels).sort_values(KEY,ignore_index=True);check(f[KEY].equals(y[KEY]) and not f.duplicated(KEY).any() and (len(f),f.game_id.nunique(),sum(s['plays'] for s in receipts),len(f[KEY[:2]].drop_duplicates()))==(62758,32,1559,1559),'Incomplete split');d=f[['pred_x','pred_y']].to_numpy()-y[['x','y']].to_numpy();rmse=float(np.sqrt(np.mean(d*d)));check(abs(rmse-exp['rmse_yards'])<2e-6,'Native and raw replay disagree');dump(run/'raw_replay.json',dict(name=f'goal_{form}_seed{seed}',seed=seed,form=form,fixed_pass=120,weights=exp['sha256'],training_commit=read(Path(__file__).with_name('verified_start.json'))['start']['commit'],export_receipt=sha(run/'export.json'),source=sha(Path(__file__)),raw_targets=TRUTH,rows=len(f),plays=1559,games=32,rmse=rmse,trainer=exp['rmse_yards'],weekly={str(w):float(np.sqrt(np.mean(d[y.week==w]**2))) for w in (17,18)},seals=receipts,meets_target=rmse<=.45));print(rmse)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('stage',choices=['fetch','replay','worker','score']);ap.add_argument('run',type=Path);ap.add_argument('--form',required=True,choices=('residual','direct'));ap.add_argument('--seed',required=True,type=int,choices=(0,1));ap.add_argument('--week',type=int,choices=(17,18));ap.add_argument('--part',type=int,choices=(0,1));a=ap.parse_args();check(os.environ.get('CUDA_VISIBLE_DEVICES')=='','Local CPU only');torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if a.stage=='fetch':fetch(a.run,a.form,a.seed)
    elif a.stage=='worker':worker(a.run,a.form,a.seed,a.week,a.part)
    elif a.stage=='score':audit(a.run,a.form,a.seed)
    else:
        def shard(pair):
            w,j=pair;cmd=[sys.executable,'-Bu',str(Path(__file__).resolve()),'worker',str(a.run),'--form',a.form,'--seed',str(a.seed),'--week',str(w),'--part',str(j)]
            with (a.run/f'w{w}_{j}.log').open('x') as f:subprocess.run(cmd,check=True,stdout=f,stderr=subprocess.STDOUT)
        with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(shard,[(w,j) for w in (17,18) for j in (0,1)]))
        audit(a.run,a.form,a.seed)
