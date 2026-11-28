"""Refit three fixed state laws per role backbone without persisting the training caches."""
import argparse
import copy
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[2]; sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT/'scripts')]
from research.persistent_motion_modes import study
from research.seed_objective_ensemble.gateway import SeedRolePredictor,binding
from research.late_defender_specialist.extract import decode
from research.role_corridor_energy import release_data as rd
from research.energy_seed_mean import evaluate as stats
from research.trajectory_verification import verify as auditor

PROTOCOL='dd5edd0839658a4f4209fce36f31507197b1e85464fe2b05f00d8cc645d244ea'
KEY=stats.KEYS;check,read,sha,dump=stats.check,stats.read,stats.sha,stats.dump

def status(folder, stage, **info):
    p=folder/'status.tmp';p.write_text(json.dumps(dict(stage=stage,pid=os.getpid(),utc=datetime.now(timezone.utc).isoformat(),**info),allow_nan=False)+'\n');p.replace(folder/'status.json')


def array_id(a):
    a=np.ascontiguousarray(a);h=hashlib.sha256();h.update(str(a.dtype).encode());h.update(np.asarray(a.shape,'<i8').tobytes());h.update(memoryview(a).cast('B'));return h.hexdigest()


def prepare(seed,model,split,folder):
    training=split=='training';roster,hashes=rd.roster(split);keys=[];x=[];length=[];sign=[];rowdata=[];pi=[];cursor=0
    for w,grp in roster.groupby('week'):
        obs=rd.raw_table('input',w,grp,hashes)
        if training:
            labels=rd.raw_table('output',w,grp,hashes).sort_values(KEY,ignore_index=True);local=labels.groupby(KEY[:2],sort=False).indices;ys=labels[['x','y']].to_numpy();ids=labels.nfl_id.to_numpy();times=labels.frame_id.to_numpy()
        scenes=list(rd.observed_plays(obs,grp))
        for first in range(0,len(scenes),64):
            releases=rd.integrated_batch(model.corridor,scenes[first:first+64],w)
            for r,features,point in decode(releases,model.energy):
                p=r.inputs;n,h=p.targets,p.horizon;s=-1 if p.left else 1;key=np.column_stack((np.full(n,r.game),np.full(n,r.play),p.ids[:n])).astype('int64');keys.append(key);x.append(features);length.extend([h]*n);sign.extend([s]*n);pi.extend([cursor]*n);cursor+=1
                if training:
                    loc=local[(r.game,r.play)];check(np.array_equal(ids[loc],np.repeat(p.ids[:n],h)) and np.array_equal(times[loc],np.tile(np.arange(1,h+1),n)),'Training targets do not match requested players');rowdata.append(((ys[loc]-point.reshape(-1,2))*s).astype('float32'))
                else:rowdata.append(point.reshape(-1,2))
        status(folder,'preparing_'+split,seed=seed,week=int(w),plays=cursor);print(seed,split,w,cursor,flush=True)
    keys=np.concatenate(keys);x=np.concatenate(x);h=np.array(length,dtype=np.int64);pi=np.array(pi);sign=np.array(sign);value=np.concatenate(rowdata);tr=np.repeat(np.arange(len(h)),h);starts=np.r_[0,np.cumsum(h)];tt=np.arange(len(tr))-starts[tr]+1
    expected=(12544,40981,498849) if training else (1559,5038,62758);check((cursor,len(h),len(tr))==expected and np.array_equal(np.unique(keys[:,:2],axis=0).shape[0],cursor) and len(np.unique(keys,axis=0))==len(keys) and np.isfinite(value).all() and np.isfinite(x).all(),'Wrong feature or request coverage')
    world=SimpleNamespace(n=cursor,x=torch.from_numpy(x),keys=keys,h=h,starts=np.r_[0,np.cumsum(np.bincount(pi))],t=tt,track=tr,sign=sign,target=torch.from_numpy(value) if training else None,xy=value if not training else None)
    record=dict(seed=seed,split=split,plays=cursor,tracks=len(keys),rows=len(tr),arrays={k:array_id(v) for k,v in dict(keys=keys,features=x,h=h,sign=sign,pi=pi,values=value).items()},raw={k:v for k,v in hashes.items() if k.startswith('data/raw/train/') and int(k.split('_w')[1][:2]) in set(roster.week) and (training or '/input_' in k)})
    path=folder/(split+'_receipt.json');dump(path,record);return world,sha(path)


def fit_and_predict(folder,seed):
    check(sha(HERE/'protocol.md')==PROTOCOL and sha(Path(study.__file__))=='547a4d8b54af58f447bad1aae55b12d42834f0024c4ff73e500b357a7f0ce7d6','Changed optimizer or replication specification');d=stats.ENERGY/f'seed_{seed}';rec=read(d/'receipt.json');check(rec==read(ROOT/f'research/role_energy_confirmation/replications/seed_{seed}.json') and rec['inputs']['seed']==seed,'Different upstream role system');weights=binding(seed,rec,d);model=SeedRolePredictor(**weights);status(folder,'preparing_training',seed=seed)
    w,trsha=prepare(seed,model,'training',folder)
    for arm in study.ARMS:
        status(folder,'fitting',seed=seed,arm=arm)
        with patch.object(study,'World',lambda split:copy.copy(w)), patch.dict(study.INPUTS,{'training':trsha}):study.fit(folder,arm)
    del w
    w,devsha=prepare(seed,model,'validation',folder);status(folder,'sealing_forecasts',seed=seed)
    with patch.object(study,'World',lambda split:w),patch.dict(study.INPUTS,{'validation':devsha}):study.predict(folder)
    f=pd.read_parquet(folder/'points.parquet');oldpath=d/'release/means.parquet';check(sha(oldpath)==rec['artifacts_sha256']['release/means.parquet'],'Changed parent forecast');old=pd.read_parquet(oldpath).sort_values(KEY,ignore_index=True);check(f[KEY].equals(old[KEY]),'Wrong parent keys');diff=float(abs(stats.xy(f,'parent')-stats.xy(old,'player_energy')).max());check(diff<.0002,'Parent coordinate disagreement');dump(folder/'bindings.json',dict(seed=seed,protocol=PROTOCOL,source=sha(Path(__file__)),fit_code=study.source(),parent_coordinate_max_difference=diff,role=weights['role_sha'],energy=weights['energy_sha'],corridor=weights['corridor_sha'],training=trsha,validation=devsha,parent_forecast=sha(oldpath),seal=sha(folder/'seal.json')))


def score(folder,seed):
    receipt=read(folder/'bindings.json');seal=read(folder/'seal.json');check(receipt['seal']==sha(folder/'seal.json') and seal['points']==sha(folder/'points.parquet') and seal['laws']==sha(folder/'laws.npz') and all(seal['fits'][a]['checkpoint']==sha(folder/a/'model.pt') for a in study.ARMS),'Broken replication seal');f=pd.read_parquet(folder/'points.parquet');ref=ROOT/'runtime/objective_transport/forecasts.parquet';check(sha(ref)==study.REF,'Wrong Gaussian reference');g=pd.read_parquet(ref).sort_values(KEY,ignore_index=True);truth,raw=stats.read_truth(json.loads(stats.checked_bytes(stats.SNAPSHOT,stats.SNAPSHOT_HASH)));check(f[KEY].equals(g[KEY]) and f[KEY].equals(truth[KEY]),'Different raw roster');f['week']=truth.week;gaussian=stats.xy(g,'gaussian');names=('parent',*study.ARMS)
    for a in names:f[['pair_'+a+'_x','pair_'+a+'_y']]=(stats.xy(f,a)+gaussian)*.5
    y=truth[['x','y']].to_numpy();errs={a:np.square(stats.xy(f,a)-y).sum(1) for a in (*names,*['pair_'+a for a in names])};stats_by={};tables=[]
    for scope,sel in dict(all=np.ones(len(f),bool),week17=f.week==17,week18=f.week==18,receivers=truth.player_role.eq('Targeted Receiver'),late_defenders=truth.player_role.eq('Defensive Coverage')&f.frame_id.gt(10)).items():
        ids=f.game_id[sel];ss=pd.DataFrame(dict(game_id=ids,rows=1,**{a:v[sel] for a,v in errs.items()})).groupby('game_id').sum();tables.append(ss.reset_index().assign(scope=scope));pairs={}
        for prefix in ('','pair_'):
            for n in ('parent','independent','point'):
                a,b=prefix+'persistent',prefix+n;pairs[a+'_vs_'+b]=dict(**stats.paired_game_bootstrap(errs[a][sel],errs[b][sel],ids,2000,0),wins=int((ss[a]<ss[b]).sum()))
        stats_by[scope]=dict(rows=int(sel.sum()),rmse={n:stats.pooled_rmse(v[sel]) for n,v in errs.items()},pairs=pairs)
    rr=stats_by['all']['rmse'];published=read(ROOT/f'research/role_energy_confirmation/replications/seed_{seed}.json')['rmse_yards']['player_energy'];check(abs(rr['parent']-published)<2e-6,'Wrong parent RMSE');dest=folder/'fixed_final';dest.mkdir();games=dest/'games.csv';pd.concat(tables).to_csv(games,index=False,float_format='%.17g');result=dict(seed=seed,raw=raw,inputs=receipt,scores=stats_by,games=sha(games),nats=study.log_scores(folder,f,truth),advance=rr['pair_persistent']<min(rr['pair_parent'],rr['pair_independent']),meets_absolute=rr['pair_persistent']<=.45);dump(dest/'result.json',result)
    with patch.object(auditor,'predictions',lambda _: (f,stats_by,pd.read_csv(games),sha(dest/'result.json'))):dump(dest/'verification.json',auditor.verify('persistent_motion_modes_seed_'+str(seed)))
    print(seed,rr,flush=True)


def launch(root):
    root.mkdir(parents=True,exist_ok=False)
    def one(seed):
        with (root/f'seed_{seed}.log').open('x') as f:subprocess.run([sys.executable,'-Bu',str(HERE/'run.py'),'seed',str(root/f'seed_{seed}'),'--seed',str(seed)],check=True,stdout=f,stderr=subprocess.STDOUT)
    try:
        status(root,'running');
        with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(one,(1,2)))
        r=[read(root/f'seed_{j}/fixed_final/result.json') for j in (1,2)];dump(root/'confirmation.json',dict(protocol=PROTOCOL,both_directional=all(v['advance'] for v in r),any_meets_absolute=any(v['meets_absolute'] for v in r),seeds={str(v['seed']):dict(rmse=v['scores']['all']['rmse'],pairs=v['scores']['all']['pairs'],verification=sha(root/f"seed_{v['seed']}/fixed_final/verification.json")) for v in r}));status(root,'complete')
    except BaseException as e:status(root,'failed',error=repr(e));raise


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('stage',choices=['run','seed','score']);ap.add_argument('root',type=Path);ap.add_argument('--seed',type=int,choices=[1,2]);a=ap.parse_args();check(os.getenv('CUDA_VISIBLE_DEVICES')=='' and sha(HERE/'protocol.md')==PROTOCOL,'CPU only, fixed protocol');torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);d=a.root.resolve()
    if a.stage=='run':launch(d)
    elif a.stage=='score':score(d,a.seed)
    else:
        d.mkdir(exist_ok=False);fit_and_predict(d,a.seed);status(d,'scoring');score(d,a.seed);status(d,'complete')
