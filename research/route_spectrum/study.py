"""Equal-budget continuations of the original Gaussian decoder, with fixed final raw replay."""
import argparse
import copy
from datetime import datetime,timezone
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),str(ROOT/'src')]
from research.route_spectrum.likelihood import estimate,tables,gaussian
from research.late_defender_descent import study as parent
from research.energy_seed_mean.evaluate import sha,check,read,dump
from research.context_suffix import run as common
from research.role_corridor_energy import release_data as rd
from research.seed_objective_ensemble.replay import seal

PROTO='5adef28617f0f0fc368abe38c3344267e87ca57411c988b362192803218975f0';KEY=rd.KEYS;ARMS=('coordinate','multiscale')


def pins():
    check(sha(HERE/'protocol.md')==PROTO,'Wrong design');deps=[Path(__file__),HERE/'likelihood.py',Path(parent.__file__),Path(common.__file__),Path(rd.__file__),Path(rd.serving.__file__),ROOT/'src/nfl_champion.py'];return {str(x.relative_to(ROOT)):sha(x) for x in deps}


def units(norm):
    return [torch.tensor([norm[part][k] for k in ('dx','dy')],dtype=torch.float64) for part in ('target_mean','target_std')]


def outputs(m,x,mu,scale):
    clock=m.pred_sequence_layer(x.unsqueeze(-1)).reshape(-1,32,48);a=m.head.model(clock);return m.head.head_mu(a).transpose(1,2).double()*scale+mu,m.head.head_var(a).transpose(1,2)


@torch.no_grad()
def calibrate(src,norm,data,out):
    x,y,h,_,_=data;mu,sd=units(norm);rows=[]
    for start in range(0,len(x),512):
        sl=slice(start,start+512);pred,rv=outputs(src,x[sl],mu,sd);z=(y[sl].double()-pred)/((F.softplus(rv.double())+.001).sqrt()*sd);rows.append(z.numpy())
    st=estimate(np.concatenate(rows),h.numpy());path=out/'powers.json';dump(path,{str(k):dict(n=v[0],axis_powers=v[1].tolist(),min_eigenvalue=float(np.linalg.eigvalsh(v[2]).min())) for k,v in st.items()});check(sum(k*v[0] for k,v in st.items())==498849,'Wrong calibration population');return st


def train(arm,src,norm,data,st,out):
    x,y,h,_,offsets=data;mu,sd=units(norm);m=copy.deepcopy(src).eval().requires_grad_(False)
    for mod in (m.pred_sequence_layer,m.head.model,m.head.head_mu,m.head.head_var):mod.requires_grad_(True)
    params=dict((k,v) for k,v in m.named_parameters() if v.requires_grad);ema={k:v.detach().clone() for k,v in params.items()};opt=torch.optim.AdamW(params.values(),lr=.0001,weight_decay=.0001);prec,det=tables(st,arm=='coordinate');steps=0;hist=[]
    for ep in range(3):
        order=np.random.default_rng(64301+ep).permutation(12544);s=0.;rows=0
        for plays in order.reshape(-1,64):
            ix=np.concatenate([np.arange(offsets[j],offsets[j+1]) for j in plays]);muh,rv=outputs(m,x[ix],mu,sd);loss=gaussian(muh,rv,y[ix],h[ix],sd,prec,det);check(loss.isfinite(),'Nonfinite path loss');opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(params.values(),10.,error_if_nonfinite=True);opt.step()
            with torch.no_grad():
                for k,v in params.items():ema[k].lerp_(v,.01)
            row=int(h[ix].sum());s+=loss.item()*row;rows+=row;steps+=1
        check(rows==498849 and steps==196*(ep+1),'Incomplete train exposure');hist.append(dict(rows=rows,nll=s/rows,order=hashlib.sha256(order.astype('<i8').tobytes()).hexdigest()));print(arm,'pass',ep+1,'/3',s/rows,flush=True)
    p=out/(arm+'.pt');torch.save(dict(name=arm,protocol=PROTO,weights=ema),p);return dict(file_sha256=sha(p),parameters=sum(v.numel() for v in params.values()),updates=steps,passes=hist)


def fit(out):
    out.mkdir(parents=True,exist_ok=False);src,norm=common.gaussian();start=time.monotonic();data,r=parent.prepare(src,norm);st=calibrate(src,norm,data,out);arms={name:train(name,src,norm,data,st,out) for name in ARMS};check(arms['coordinate']['parameters']==arms['multiscale']['parameters'] and [i['order'] for i in arms['coordinate']['passes']]==[i['order'] for i in arms['multiscale']['passes']],'Unmatched training');dump(out/'fit.json',dict(source=common.GAUSSIAN_SHA,protocol=PROTO,code=pins(),calibration=sha(out/'powers.json'),training=r,arms=arms,seconds=time.monotonic()-start))


def predict(out):
    # The frozen runner reloads final decoder tensors, denies outcome reads, and only calls .forward on observed histories.
    from unittest.mock import patch
    check(sha(out/'powers.json')==read(out/'fit.json')['calibration'],'Changed covariance');
    with patch.multiple(parent, ARMS=ARMS, PROTO=PROTO, pins=pins):parent.predict(out)


def run(out):
    log=out.parent;log.mkdir(parents=True,exist_ok=True)
    for task in ('fit','predict','score','verify'):
        script=HERE/('study.py' if task in ('fit','predict') else 'score.py')
        with (log/(task+'.log')).open('x') as f:subprocess.run([sys.executable,'-Bu',str(script),task,str(out)],check=True,stdout=f,stderr=subprocess.STDOUT)
    dump(log/'complete.json',dict(utc=datetime.now(timezone.utc).isoformat(),result=sha(out/'fixed_final/result.json'),verification=sha(out/'fixed_final/verification.json')))

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('task',choices=['fit','predict','run']);a.add_argument('out',type=Path);opt=a.parse_args();check(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and len(os.sched_getaffinity(0))<=8,'Expected CPU-only bounded run');pins();torch.set_num_threads(min(4,len(os.sched_getaffinity(0))));torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);{'fit':fit,'predict':predict,'run':run}[opt.task](opt.out.resolve())
