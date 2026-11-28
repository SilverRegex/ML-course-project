"""Seal and score coupled point forecasts, with exactly two backbone calls per play."""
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

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT))
from research.energy_seed_mean import evaluate as stat
from research.kinematic_reconciliation.solver import reconcile
from research.objective_transport.gateway import EqualMeanPredictor,GAUSSIAN_SHA,serving
from research.objective_transport.raw_replay import RAW
from research.seed_objective_ensemble.replay import request,seal

PROTO='d9db353b22e01949817b1f7999cac8316a92b876d0fa71e5830ac748e68434f0';REF='a295a3b87514472cefb42855a58a21281d817b34a15865930f0cc1bf23731f60';KEY=stat.KEYS

def arrays(out,norm,n,h):
    names=(('dx','dy'),('sx','sy'),('ax','ay'));mu,sd=[np.array([[norm[k][key] for key in pair] for pair in names])[None,:,None,:] for k in ('target_mean','target_std')]
    def stack(k,a):
        x=out[k][0,:n,:h].detach().cpu().double().numpy();q=out[a][0,:n,:h].detach().cpu().double().numpy();return np.stack((x,q[:,:,:2],q[:,:,2:]),axis=1)
    m=stack('mean','auxiliary_mean')*sd+mu;raw=stack('raw_variance','auxiliary_raw_variance');variance=(np.logaddexp(0.,raw)+.001)*sd**2
    return m,variance,np.broadcast_to(sd**2,m.shape)


@torch.inference_mode()
def produce(run,w,part):
    stat.check(stat.sha(HERE/'protocol.md')==PROTO and w in RAW and 0<=part<2,'Wrong protocol/shard');net=EqualMeanPredictor();path=ROOT/f'data/raw/train/input_2023_w{w}.csv';stat.check(stat.sha(path)==RAW[w],'Changed raw observations');dest=run/f'w{w}_{part}';dest.mkdir(exist_ok=False);code=[stat.sha(HERE/n) for n in ('study.py','solver.py')]
    torch.set_num_threads(1);torch.set_num_interop_threads(1);abi=seal([path,dest,Path(sys.base_prefix),ROOT/'.venv-neural',Path('/usr/lib'),Path('/usr/share/zoneinfo'),Path('/sys/devices/system/cpu'),Path('/proc/cpuinfo')]);stat.check(abi>0,'No observation-only read guard')
    for denied in (ROOT/f'data/raw/train/output_2023_w{w}.csv',ROOT/'runtime/objective_transport/forecasts.parquet'):
        try:denied.read_bytes()
        except PermissionError:continue
        raise ValueError('Forecast process can open outcomes or reference table')
    calls=[0,0];frames=[];max_diff=0.;checks=0
    def count(k):
        def hit(*_):calls[k]+=1
        return hit
    hooks=[net.gaussian.encoder.register_forward_hook(count(0)),net.integrated.corridor.model.backbone.encoder.register_forward_hook(count(1))];rng=np.random.default_rng(781+w+part)
    for j,((game,play),obs) in enumerate(pd.read_csv(path,usecols=serving.HISTORY).groupby(KEY[:2],sort=True)):
        if j%2!=part:continue
        req,obs=request(game,play,obs,rng);p=serving.parse_play(req,obs);n,h=p.targets,p.horizon;integ=net.integrated.predict(req,obs).to_numpy();out=net.gaussian(serving.encode(p,net.norm));m,var,const=arrays(out,net.norm,n,h);prev=p.motion[:n,-1,:2].astype('float64')-p.motion[:n,-2,:2].astype('float64');sign=-1 if p.left else 1
        cols=req.copy();cols['week']=w;cols[['integrated_x','integrated_y']]=integ
        mus={'native':m[:,0]}
        for a,vv in [('constant',const),('precision',var)]:
            paths=[]
            for i in range(n):
                inspect=(j//2)%23==0;pred,diff=reconcile(m[i],vv[i],prev[i],check_normal=inspect);paths.append(pred);max_diff=max(max_diff,diff);checks+=int(inspect)
            mus[a]=np.stack(paths)
        for a,v in mus.items():cols[[a+'_x',a+'_y']]=(p.release[:n,None]+sign*v).reshape(-1,2)[p.take]
        frames.append(cols)
    for hook in hooks:hook.remove()
    f=pd.concat(frames,ignore_index=True).sort_values(KEY,ignore_index=True);stat.check(np.isfinite(f.to_numpy()).all() and not f.duplicated(KEY).any() and calls==[len(frames)]*2,'Invalid inference coverage or extra backbone calls');fp=dest/'points.parquet';f.to_parquet(fp,index=False);stat.dump(dest/'seal.json',dict(week=w,part=part,rows=len(f),plays=len(frames),calls=calls,source=code,protocol=PROTO,checkpoint=GAUSSIAN_SHA,raw=RAW[w],read_guard=abi,points=stat.sha(fp),alternate_checks=checks,max_alternate_delta=max_diff));print('Sealed',w,part,len(f),flush=True)


def score(run):
    allparts=[];receipts=[]
    for w in RAW:
        for k in (0,1):
            d=run/f'w{w}_{k}';se=stat.read(d/'seal.json');p=d/'points.parquet';stat.check((se['week'],se['part'],se['points'],se['protocol'],se['checkpoint'],se['raw'])==(w,k,stat.sha(p),PROTO,GAUSSIAN_SHA,RAW[w]) and se['read_guard']>0 and se['calls']==[se['plays']]*2 and se['source']==[stat.sha(HERE/n) for n in ('study.py','solver.py')],'Bad forecast seal');allparts.append(pd.read_parquet(p));receipts.append(se)
    f=pd.concat(allparts).sort_values(KEY,ignore_index=True);q=ROOT/'runtime/objective_transport/forecasts.parquet';stat.check(stat.sha(q)==REF,'Wrong incumbent');ref=pd.read_parquet(q);y,raw=stat.read_truth(json.loads(stat.checked_bytes(stat.SNAPSHOT,stat.SNAPSHOT_HASH)));stat.check(f[KEY+['week']].equals(y[KEY+['week']]) and f[KEY].equals(ref[KEY]) and len(f)==62758 and f.game_id.nunique()==32 and f.groupby(KEY[:2]).ngroups==1559,'Dropped or mismatched keys');xy=y[['x','y']].to_numpy();ints=stat.xy(f,'integrated');points={a:stat.xy(f,a) for a in ('native','constant','precision')};points.update({'pair_'+a:(v+ints)*.5 for a,v in list(points.items())});parity=float(np.abs(points['pair_native']-stat.xy(ref,'direct_mean')).max());stat.check(parity<=.0002,'Native coordinates changed');e={a:np.square(z-xy).sum(1) for a,z in points.items()};scopes={};tables=[]
    for label,mask in dict(all=np.ones(len(f),bool),week17=f.week==17,week18=f.week==18,receivers=y.player_role=='Targeted Receiver',late_defenders=(y.player_role=='Defensive Coverage')&(f.frame_id>10)).items():
        ids=f.game_id[mask];ss=pd.DataFrame(dict(game=ids.to_numpy(),rows=1,**{a:z[mask] for a,z in e.items()})).groupby('game').sum();tables.append(ss.reset_index().assign(scope=label));scopes[label]=dict(rows=int(mask.sum()),rmse={a:stat.pooled_rmse(z[mask]) for a,z in e.items()},pairs={prefix+'precision_vs_'+prefix+b:dict(**stat.paired_game_bootstrap(e[prefix+'precision'][mask],e[prefix+b][mask],ids,2000,0),wins=int((ss[prefix+'precision']<ss[prefix+b]).sum())) for prefix in ('','pair_') for b in ('native','constant')})
    stat.check(abs(scopes['all']['rmse']['pair_native']-.4706903013433474)<2e-6,'Wrong original score');dest=run/'fixed_final';dest.mkdir(exist_ok=False);pd.concat(tables).to_csv(dest/'games.csv',index=False,float_format='%.17g');result=dict(protocol=PROTO,raw=raw,source=stat.sha(Path(__file__)),native_parity=parity,seals=receipts,scopes=scopes,games=stat.sha(dest/'games.csv'),meets_target=scopes['all']['rmse']['pair_precision']<=.45);stat.dump(dest/'result.json',result);print(json.dumps(scopes['all'],indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('stage',choices=('run','worker','score'));ap.add_argument('dir',type=Path);ap.add_argument('--week',type=int,choices=(17,18));ap.add_argument('--part',type=int,choices=(0,1));a=ap.parse_args();stat.check(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU only')
    if a.stage=='worker':produce(a.dir,a.week,a.part)
    elif a.stage=='score':score(a.dir)
    else:
        a.dir.mkdir(parents=True,exist_ok=False)
        def shard(pair):
            w,k=pair
            with (a.dir/f'week{w}_{k}.log').open('x') as stream:subprocess.run([sys.executable,'-Bu',str(Path(__file__)), 'worker',str(a.dir),'--week',str(w),'--part',str(k)],stdout=stream,stderr=subprocess.STDOUT,check=True)
        with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(shard,[(w,k) for w in (17,18) for k in (0,1)]))
        score(a.dir)
