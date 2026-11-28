"""Fit fixed-budget latent-state laws; export their label-free expected paths before scoring."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent;sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT/'scripts')]
from research.persistent_motion_modes.model import MotionLaw,mean_path,log_likelihood
from research.tail_expectation.study import World,KEYS,INPUTS
from research.energy_seed_mean import evaluate as stats
from research.trajectory_verification import verify as audit
sha,read,dump,check=stats.sha,stats.read,stats.dump,stats.check
PROTO='6c32e9d04f0897ad0d94758716039dedf04877e258ced45ae7117a1c2df74171';ARMS=('persistent','independent','point');REF='a295a3b87514472cefb42855a58a21281d817b34a15865930f0cc1bf23731f60'


def source():return {str(p.relative_to(ROOT)):sha(p) for p in (HERE/'model.py',Path(__file__),ROOT/'research/tail_expectation/study.py')}


def fit(run,arm):
    start=time.monotonic();dest=run/arm;dest.mkdir(exist_ok=False);w=World('training');x=w.x.double();mu=x.mean(0).float();sd=x.std(0,correction=0).clamp_min(.001).float();del x
    torch.manual_seed(37);head=MotionLaw(mu,sd);opt=torch.optim.AdamW(head.parameters(),lr=.0005,weight_decay=.0001);init=hashlib.sha256(b''.join(v.numpy().tobytes() for v in head.state_dict().values())).hexdigest();h=torch.from_numpy(w.h);y=torch.full((len(h),48,2),float('nan'));y[w.track,w.t-1]=w.target;del w.target
    rng=np.random.default_rng(37);order=hashlib.sha256();hist=[];updates=0
    for epoch in range(6):
        plays=rng.permutation(w.n);order.update(plays.astype('<i8').tobytes());rows=0;acc=0.
        for play in plays.reshape(-1,64):
            ix=np.concatenate([np.arange(w.starts[j],w.starts[j+1]) for j in play]);hh=h[ix];out=head(w.x[ix],hh);mask=torch.arange(out[1].shape[1])[None]<hh[:,None];yy=y[ix,:mask.shape[1]];n=int(hh.sum())
            if arm=='point':loss=(mean_path(*out)[mask]-yy[mask]).square().mean()
            else:loss=-log_likelihood(*out,yy,hh,.85 if arm=='persistent' else 0.).sum()/(2*n)
            check(loss.isfinite(),'Nonfinite objective');opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),10.,error_if_nonfinite=True);opt.step();updates+=1;rows+=n;acc+=float(loss.detach())*n
        check(rows==498849,'Incomplete epoch');hist.append(acc/rows);print(arm,epoch+1,'/6',hist[-1],flush=True)
    ck=dest/'model.pt';torch.save(head.state_dict(),ck);dump(dest/'fit.json',dict(arm=arm,protocol=PROTO,source=source(),checkpoint=sha(ck),train_inputs=INPUTS['training'],initial=init,order_sha256=order.hexdigest(),updates=updates,rows_per_pass=rows,passes=hist,seconds=time.monotonic()-start))


@torch.inference_mode()
def predict(run):
    w=World('validation');h=torch.from_numpy(w.h);f=pd.DataFrame(w.keys[w.track],columns=KEYS[:3]);f['frame_id']=w.t;f[['parent_x','parent_y']]=w.xy;fits={};atoms={};shard=[]
    for name in ARMS:
        d=run/name;r=read(d/'fit.json');ck=d/'model.pt';check((r['arm'],r['source'],r['protocol'],r['updates'],r['checkpoint'])==(name,source(),PROTO,1176,sha(ck)),'Changed or incomplete fit');fits[name]=r
        m=MotionLaw(torch.zeros(292),torch.ones(292));m.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True));m.eval();p=[];params=[]
        for first in range(0,len(h),512):
            sl=slice(first,first+512);hh=h[sl];out=m(w.x[sl],hh);mask=torch.arange(out[1].size(1))[None]<hh[:,None];p.append(mean_path(*out)[mask].numpy());params.append((out[0].numpy(),out[1][mask].numpy()))
        delta=np.concatenate(p);f[[name+'_x',name+'_y']]=w.xy+delta*w.sign[w.track,None];
        if name!='point':atoms[name+'_logits']=np.concatenate([t[0] for t in params]);atoms[name+'_means']=np.concatenate([t[1] for t in params]);
    check(len(set(r['initial'] for r in fits.values()))==len(set(r['order_sha256'] for r in fits.values()))==1,'Unmatched arms');fn=run/'points.parquet';check(not fn.exists() and len(f)==62758 and not f.duplicated(KEYS).any() and np.isfinite(f.to_numpy()).all(),'Invalid coordinates');f.sort_values(KEYS,ignore_index=True).to_parquet(fn,index=False);dp=run/'laws.npz';np.savez_compressed(dp,h=w.h,keys=w.keys,sign=w.sign,**atoms);dump(run/'seal.json',dict(points=sha(fn),laws=sha(dp),protocol=PROTO,sources=source(),fits=fits,dev_inputs=INPUTS['validation']))


def load_points(run):
    seal=read(run/'seal.json');check(seal['protocol']==PROTO and seal['sources']==source() and sha(run/'points.parquet')==seal['points'] and sha(run/'laws.npz')==seal['laws'],'Invalid forecast seal');f=pd.read_parquet(run/'points.parquet');ref=ROOT/'runtime/objective_transport/forecasts.parquet';check(sha(ref)==REF,'Changed operating pair');old=pd.read_parquet(ref);check(f[KEYS].equals(old[KEYS]),'Wrong ensemble keys');f['week']=old.week;g=stats.xy(old,'gaussian');check(np.abs(stats.xy(f,'parent')-stats.xy(old,'integrated')).max()<=.0002,'Wrong integrated parent');
    for n in ('parent',*ARMS):f[['pair_'+n+'_x','pair_'+n+'_y']]=(stats.xy(f,n)+g)*.5
    return f,seal


def score(run):
    f,seal=load_points(run);truth,raw=stats.read_truth(json.loads(stats.checked_bytes(stats.SNAPSHOT,stats.SNAPSHOT_HASH)));check(f[KEYS+['week']].equals(truth[KEYS+['week']]) and (len(f),f.game_id.nunique(),f.groupby(KEYS[:2]).ngroups)==(62758,32,1559),'Invalid raw request universe');y=truth[['x','y']].to_numpy();err={a:np.square(stats.xy(f,a)-y).sum(1) for a in ('parent',*ARMS,*['pair_'+n for n in ('parent',*ARMS)])};check(abs(stats.pooled_rmse(err['pair_parent'])-.4706903013433474)<2e-6,'Reference does not reproduce');scopes={};tables=[]
    for scope,mask in dict(all=np.ones(len(f),bool),week17=f.week.eq(17),week18=f.week.eq(18),receivers=truth.player_role.eq('Targeted Receiver'),late_defenders=truth.player_role.eq('Defensive Coverage') & f.frame_id.gt(10)).items():
        ids=f.game_id[mask];sums=pd.DataFrame(dict(game_id=ids.to_numpy(),rows=1,**{a:v[mask] for a,v in err.items()})).groupby('game_id').sum();tables.append(sums.reset_index().assign(scope=scope));pairs={}
        for prefix in ('','pair_'):
            for baseline in ('parent','point','independent'):
                a=prefix+'persistent';b=prefix+baseline;pairs[a+'_vs_'+b]=dict(**stats.paired_game_bootstrap(err[a][mask],err[b][mask],ids,2000,0),wins=int((sums[a]<sums[b]).sum()))
        scopes[scope]=dict(rows=int(mask.sum()),rmse={a:stats.pooled_rmse(v[mask]) for a,v in err.items()},pairs=pairs)
    laws=log_scores(run, f, truth);out=run/'fixed_final';out.mkdir();p=out/'games.csv';pd.concat(tables).to_csv(p,index=False,float_format='%.17g');dump(out/'result.json',dict(scores=scopes,nats_per_coordinate=laws,raw=raw,seal=seal,games=sha(p),meets_target=scopes['all']['rmse']['pair_persistent']<=.45));print(scopes['all'],laws,flush=True)


def log_scores(run,f,truth):
    with np.load(run/'laws.npz',allow_pickle=False) as d:
        h=d['h'];tr=np.repeat(np.arange(len(h)),h);starts=np.r_[0,h.cumsum()[:-1]];t=np.arange(len(tr))-starts[tr];keys=pd.DataFrame(d['keys'][tr],columns=KEYS[:3]).assign(frame_id=t+1);index=pd.MultiIndex.from_frame(keys);idx=pd.MultiIndex.from_frame(f[KEYS]).get_indexer(index);check(index.is_unique and len(idx)==62758 and (idx>=0).all(),'State law row order differs');res=(truth.iloc[idx][['x','y']].to_numpy()-stats.xy(f,'parent')[idx])*d['sign'][tr,None];y=torch.zeros(len(h),48,2,dtype=torch.float64);y[tr,t]=torch.from_numpy(res);scores={}
        for arm,rho in [('persistent',.85),('independent',0.)]:
            means=torch.zeros(len(h),48,4,2,dtype=torch.float64);means[tr,t]=torch.from_numpy(d[arm+'_means']).double();lp=torch.from_numpy(d[arm+'_logits']);hh=torch.from_numpy(h);value=log_likelihood(lp,means,y,hh,rho);check(value.isfinite().all(),'Nonfinite held likelihood');scores[arm]=float(-value.sum()/(2*len(tr)))
        return scores


def run_all(run):
    run.mkdir(parents=True,exist_ok=False);start=time.monotonic()
    def go(n):
        with (run/(n+'.log')).open('x') as f:subprocess.run([sys.executable,'-Bu',str(HERE/'study.py'),'fit',str(run),'--arm',n],stdout=f,stderr=subprocess.STDOUT,check=True)
    try:
        with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(go,ARMS))
        for stage in ('predict','score'):subprocess.run([sys.executable,'-Bu',str(HERE/'study.py'),stage,str(run)],check=True)
        dump(run/'complete.json',dict(result=sha(run/'fixed_final/result.json'),seconds=time.monotonic()-start))
    except BaseException as e:dump(run/'failure.json',dict(error=repr(e)));raise

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('stage',choices=['run','fit','predict','score']);ap.add_argument('directory',type=Path);ap.add_argument('--arm',choices=ARMS);a=ap.parse_args();check(os.getenv('CUDA_VISIBLE_DEVICES')=='' and sha(HERE/'protocol.md')==PROTO,'Wrong CPU environment or design');torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);{'run':run_all,'predict':predict,'score':score,'fit':lambda p:fit(p,a.arm)}[a.stage](a.directory.resolve())
