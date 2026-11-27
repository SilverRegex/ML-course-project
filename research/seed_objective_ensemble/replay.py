"""Check serialized, per-play model inference against the predeclared four-member scorer."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from research.seed_objective_ensemble import evaluate as study
from research.seed_objective_ensemble.gateway import binding, FourMemberPredictor, SeedRolePredictor, serving
from research.objective_transport.raw_replay import RAW
sys.path.insert(0, str(ROOT/'research/episodic_release_adapter'))
from research.episodic_release_adapter.predict import seal

S=study.seed;sha,check,read,dump=study.sha,study.check,study.read,study.dump
OUT=ROOT/'runtime/seed_objective_replay'; KEY=S.KEYS; NAMES=('role0','role1','role2','gaussian')


def bindings():
    conf=read(S.ENERGY/'confirmation.json');result=[]
    for n in (1,2):
        folder=S.ENERGY/f'seed_{n}';r=read(folder/'receipt.json');check(r['result_sha256']==conf['seeds'][str(n)]['result_sha256']==sha(folder/'evaluation/result.json') and r['inputs']['seed']==n and r['protocol_sha256']==S.ENERGY_PROTO,'Wrong completed member');result.append(binding(n,r,folder))
    return result


def request(g,k,obs,rng):
    players=obs.loc[obs.player_to_predict,['nfl_id','num_frames_output']].drop_duplicates();h=int(players.num_frames_output.iat[0]);t=pd.DataFrame(dict(game_id=g,play_id=k,nfl_id=np.repeat(players.nfl_id.to_numpy(),h),frame_id=np.tile(np.arange(1,h+1),len(players))))
    return t.iloc[rng.permutation(len(t))].reset_index(drop=True),obs.iloc[rng.permutation(len(obs))]


def fixture(n):
    folder=S.ENERGY/f'seed_{n}'; receipt=read(folder/'receipt.json');net=SeedRolePredictor(**binding(n,receipt,folder));p=folder/'release/means.parquet';check(sha(p)==receipt['artifacts_sha256']['release/means.parquet'],'Changed seed fixture');ref=pd.read_parquet(p,columns=KEY+['player_energy_x','player_energy_y']).set_index(KEY,verify_integrity=True);rng=np.random.default_rng(764);diff=0.;count=0
    for w in (17,18):
        p=ROOT/f'data/raw/train/input_2023_w{w}.csv';check(sha(p)==RAW[w],'Changed observations');directions=set()
        for (g,k),obs in pd.read_csv(p,usecols=serving.HISTORY).groupby(KEY[:2],sort=True):
            direction=obs.play_direction.iat[0]
            if direction in directions:continue
            dirs=request(g,k,obs,rng);pt=net.predict(*dirs).to_numpy();ref_pt=ref.loc[pd.MultiIndex.from_frame(dirs[0])].to_numpy();diff=max(diff,float(np.abs(pt-ref_pt).max()));count+=len(pt);directions.add(direction)
            if len(directions)==2:break
        check(len(directions)==2,'Both play directions required')
    check(diff<=.0002,'Release fixture differs'); print(json.dumps(dict(seed=n,plays=4,rows=count,max_coordinate_delta_yards=diff)))


def produce(w,part):
    inputs=bindings();net=FourMemberPredictor(inputs);path=ROOT/f'data/raw/train/input_2023_w{w}.csv';check(sha(path)==RAW[w],'Changed observation bytes');dest=OUT/f'w{w}_{part}';dest.mkdir(parents=True,exist_ok=False);calls=[0]*4
    def hook(n):
        def bump(*_):calls[n]+=1
        return bump
    enc=[net.pair.integrated.corridor.model.backbone.encoder,*[m.corridor.model.backbone.encoder for m in net.additional],net.pair.gaussian.encoder];handles=[e.register_forward_hook(hook(j)) for j,e in enumerate(enc)]
    abi=seal([path,dest,Path(sys.base_prefix),ROOT/'.venv-neural',Path('/usr/lib'),Path('/usr/share/zoneinfo'),Path('/sys/devices/system/cpu'),Path('/proc/cpuinfo')]);check(abi>0,'File isolation absent')
    for blocked in (ROOT/f'data/raw/train/output_2023_w{w}.csv',study.OUT/'final/points.parquet'):
        try:blocked.read_bytes()
        except PermissionError:continue
        raise ValueError('Forecast process can read outcomes or comparison')
    rng=np.random.default_rng(913+w*10+part);rows=[]
    for j,((g,k),obs) in enumerate(pd.read_csv(path,usecols=serving.HISTORY).groupby(KEY[:2],sort=True)):
        if j%2!=part:continue
        req,history=request(g,k,obs,rng);v=net.members(req,history);f=req.copy();f['week']=w
        for n,xy in zip(NAMES,v,strict=True):f[[n+'_x',n+'_y']]=xy
        f[['four_role_x','four_role_y']]=np.mean(v,axis=0);rows.append(f)
    for h in handles:h.remove()
    check(calls==[len(rows)]*4,'Incorrect encoder call count');f=pd.concat(rows).sort_values(KEY,ignore_index=True);fp=dest/'points.parquet';f.to_parquet(fp,index=False);dump(dest/'seal.json',dict(week=w,part=part,rows=len(f),plays=len(rows),calls=calls,landlock=abi,raw_input=RAW[w],table=sha(fp)))


def audit():
    final=study.OUT/'final';r=read(final/'result.json');s=read(final/'seal.json');check(s==r['seal'] and s['forecasts']==sha(final/'points.parquet') and s['protocol']==study.PROTO,'Invalid primary forecast');old=pd.read_parquet(final/'points.parquet');dfs=[];receipts=[]
    for w in RAW:
        for p in (0,1):
            dr=OUT/f'w{w}_{p}';rec=read(dr/'seal.json');fp=dr/'points.parquet';check((rec['week'],rec['part'],rec['raw_input'],rec['table'])==(w,p,RAW[w],sha(fp)) and rec['calls']==[rec['plays']]*4 and rec['landlock']>0,'Invalid replay shard');dfs.append(pd.read_parquet(fp));receipts.append(rec)
    table=pd.concat(dfs).sort_values(KEY,ignore_index=True);truth,raw=S.read_truth(json.loads(S.checked_bytes(S.SNAPSHOT,S.SNAPSHOT_HASH))); check(raw==r['raw'] and table[KEY+['week']].equals(truth[KEY+['week']]) and old[KEY].equals(table[KEY]) and len(table)==62758 and sum(x['plays'] for x in receipts)==1559 and not table.duplicated(KEY).any(),'Wrong raw-key roster'); y=truth[['x','y']].to_numpy(); refs={}
    for n in range(3):
        d=S.ENERGY/f'seed_{n}';member=read(d/'receipt.json');path=d/'release/means.parquet';check(member['artifacts_sha256']['release/means.parquet']==sha(path),'Changed seed table');m=pd.read_parquet(path).sort_values(KEY,ignore_index=True);check(m[KEY].equals(table[KEY]),'Unmatched seed keys');refs['role'+str(n)]=S.xy(m,'player_energy')
    _,refs['gaussian'],_=study.source_pair();refs['four_role']=S.xy(old,'four_role');replayed={}
    for n,expected in refs.items():
        pt=S.xy(table,n);diff=np.abs(pt-expected).max();score=float(np.sqrt(np.mean((pt-y)**2)));ref_score=float(np.sqrt(np.mean((expected-y)**2)));check(diff<=.0002 and abs(score-ref_score)<=2e-6,'Replay disagreement: '+n);replayed[n]=dict(rmse=score,archive=ref_score,max_coordinate_delta_yards=diff)
    dump(OUT/'raw_release.json',dict(scores=replayed,shards=receipts,rows=62758,plays=1559,games=32,pooled_goal_met=replayed['four_role']['rmse']<=.45,gateway=sha(Path(__file__).with_name('gateway.py')),replay=sha(Path(__file__)),registered_result=sha(final/'result.json')))


def watch():
    OUT.mkdir(exist_ok=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);check(not (OUT/'raw_release.json').exists(),'Replay already completed')
        def status(stage,**extra):
            tmp=OUT/'status.new';tmp.write_text(json.dumps(dict(stage=stage,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),pid=os.getpid(),**extra),indent=2)+'\n');tmp.replace(OUT/'status.json')
        try:
            while True:
                p=study.OUT/'status.json';r=read(p);check(r['stage']!='failed','Upstream scorer failed')
                if r['stage']=='complete':break
                status('waiting_for_scored_members',upstream=r['stage'],attention_required=time.time()-p.stat().st_mtime>900);time.sleep(60)
            status('raw_replay');
            def work(job):
                w,p=job
                with (OUT/f'production_{w}_{p}.log').open('x') as log:subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),'produce','--week',str(w),'--part',str(p)],check=True,stdout=log,stderr=subprocess.STDOUT)
            with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(work,[(w,p) for w in RAW for p in (0,1)]))
            audit();status('complete',result_sha256=sha(OUT/'raw_release.json'))
        except BaseException as e:status('failed',error=repr(e));raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['watch','produce','fixture']);p.add_argument('--week',type=int,choices=[17,18]);p.add_argument('--part',type=int,choices=[0,1]);p.add_argument('--seed',type=int,choices=[0,1,2]);a=p.parse_args();check(os.getenv('CUDA_VISIBLE_DEVICES')=='','CPU only');torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if a.action=='watch':watch()
    elif a.action=='fixture':fixture(a.seed)
    else:produce(a.week,a.part)
