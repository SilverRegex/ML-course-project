"""Fit equal-budget decoder continuations, then seal release-only member coordinates."""
import argparse
import copy
import hashlib
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),str(ROOT/'src')]
from research.context_suffix import run as common
from research.comoving_release.study import batched
from research.energy_seed_mean.evaluate import check,read,dump,sha
from research.late_defender_descent.projection import protect
from research.role_corridor_energy import release_data as rd
from research.seed_objective_ensemble.replay import seal

PROTO='24e9165877c8da2fa26d92e447643feee6b81374f9f4a1d6bcb0ddab7140d455'; ARMS=('ordinary','protected');KEY=rd.KEYS


def pins():
    deps=[Path(__file__),HERE/'projection.py',Path(common.__file__),Path(rd.__file__),Path(rd.serving.__file__),ROOT/'src/nfl_champion.py']
    check(sha(HERE/'protocol.md')==PROTO,'Wrong protocol');return {str(p.relative_to(ROOT)):sha(p) for p in deps}


@torch.no_grad()
def states(model,norm,chunk):
    b=common.stacked([p for _,_,p in chunk],norm,[0]*len(chunk));z=common.frozen_features(model,b)
    c=model.encoder.layers[-1](z,key_padding_mask=~b['player_mask']);return c, b['requested_player_mask']


def decoder(m,z):
    h=m.pred_sequence_layer(z.unsqueeze(-1)).reshape(-1,32,48);return m.head.head_mu(m.head.model(h)).transpose(1,2)


@torch.no_grad()
def prepare(m,norm):
    f,raw=rd.roster('training');ctx=[]; ys=[];ls=[]; late=[];counts=[];roster=[];parity=None
    for w,grp in f.groupby('week'):
        obs=rd.raw_table('input',w,grp,raw);yy=rd.raw_table('output',w,grp,raw).sort_values(KEY,ignore_index=True); ix=yy.groupby(KEY[:2],sort=False).indices;targets=yy[['x','y']].to_numpy();ids=yy.nfl_id.to_numpy();time_id=yy.frame_id.to_numpy()
        for chunk in batched(obs,grp):
            z,req=states(m,norm,chunk);ctx.append(z[req]);
            if parity is None:
                b=common.stacked([p for _,_,p in chunk],norm,[0]*len(chunk));parity=float((decoder(m,z[req])-m(b)['mean'][req]).abs().max());check(parity<2e-5,'Packed representation differs from full model')
            for g,k,p in chunk:
                n,h=p.targets,p.horizon; rows=ix[g,k];check(np.array_equal(ids[rows],np.repeat(p.ids[:n],h)) and np.array_equal(time_id[rows],np.tile(np.arange(1,h+1),n)),'Training key differs'); y=np.zeros((n,48,2),np.float32);y[:,:h]=(targets[rows].reshape(n,h,2)-p.release[:n,None])*(-1 if p.left else 1);ys.append(y);ls.extend([h]*n);late.extend(p.roles[:n]=='Defensive Coverage');counts.append(n);roster.append([int(g),int(k)])
        print('Training release representations:',w,'/ 16 weeks',flush=True)
    offsets=np.r_[0,np.cumsum(counts)];h=torch.tensor(ls);defender=torch.tensor(np.array(late));check(len(counts)==12544 and h.sum()==498849 and (h[defender]-10).clamp_min(0).sum()==93563 and offsets[-1]==40981,'Wrong training populations')
    return (torch.cat(ctx),torch.from_numpy(np.concatenate(ys)),h,defender,offsets),dict(plays=12544,games=240,tracks=40981,rows=498849,late_defender_rows=93563,packed_max_abs=float(parity),roster_sha256=hashlib.sha256(np.array(roster,'<i8').tobytes()).hexdigest(),raw={k:v for k,v in raw.items() if k.startswith('data/raw/train/') and int(k.split('_w')[1][:2])<=16})


def fit_arm(name,src,norm,data,run):
    m=copy.deepcopy(src).eval().requires_grad_(False);blocks=(m.pred_sequence_layer,m.head.model,m.head.head_mu)
    for module in blocks:module.requires_grad_(True)
    named={k:p for k,p in m.named_parameters() if p.requires_grad}; params=list(named.values());ema={k:p.detach().clone() for k,p in named.items()};opt=torch.optim.AdamW(params,lr=.0001,weight_decay=.0001)
    count=sum(p.numel() for p in params);check(count==407362,'Wrong trainable tensors');x,y,h,defender,offsets=data;mu,sd=common.physical(norm);time_id=torch.arange(48);steps=0;logs=[]
    def flat(xs):return torch.cat([p.detach().reshape(-1) for p in xs]).to(torch.float64)
    for epoch in range(3):
        order=np.random.default_rng(64301+epoch).permutation(12544);rows=late_rows=0; diagnostics=[]
        for indices in order.reshape(-1,64):
            ix=np.concatenate([np.arange(offsets[j],offsets[j+1]) for j in indices]);valid=time_id<h[ix,None];hard=valid & defender[ix,None] & (time_id>=10);pt=decoder(m,x[ix])*sd+mu; err=(pt-y[ix]).square();loss=err[valid].mean();opt.zero_grad(set_to_none=True)
            late_g=flat(torch.autograd.grad(err[hard].mean(),params,retain_graph=True)) if hard.any() else torch.zeros(count,dtype=torch.double)
            loss.backward();all_g=flat([p.grad for p in params]);before=flat(params);torch.nn.utils.clip_grad_norm_(params,10.,error_if_nonfinite=True);opt.step()
            with torch.no_grad():
                after=flat(params);u=before-after;extra,r=protect(all_g,late_g,u)
                if name=='protected' and r['active']:
                    for p,change in zip(params,extra.split([p.numel() for p in params]),strict=True):p.copy_((p.double()-change.reshape_as(p)).to(p.dtype))
                real=before-flat(params);r.update(real_full_change=float(torch.dot(all_g,real-u)),real_late_change=float(torch.dot(late_g,real-u)))
                for k,p in named.items():ema[k].lerp_(p,.01)
            diagnostics.append(r);rows+=int(valid.sum());late_rows+=int(hard.sum());steps+=1
        check(rows==498849 and late_rows==93563 and steps==(epoch+1)*196,'Missing training frames');d=pd.DataFrame(diagnostics);logs.append(dict(pass_number=epoch+1,rows=rows,late_rows=late_rows,order_sha256=hashlib.sha256(order.tobytes()).hexdigest(),active=int(d.active.sum()),conflict=int(d.conflict.sum()),capped=int(d.capped.sum()),average_step_ratio=float(d.ratio.mean()),mean_late_change=float(d.real_late_change.mean()),max_full_change=float(d.real_full_change.abs().max()),min_real_late_change=float(d.real_late_change.min()),mean_predicted_late_gain=float(d.late_gain.mean())))
        print(name,'pass',epoch+1,'active steps',int(d.active.sum()),'/196',flush=True)
    path=run/f'{name}.pt';torch.save(dict(name=name,protocol=PROTO,weights=ema),path);return dict(file_sha256=sha(path),updates=steps,parameters=count,passes=logs)


def fit(run):
    check(not run.exists(),'Use a fresh run');run.mkdir(parents=True);src,norm=common.gaussian();start=time.monotonic();data,receipts=prepare(src,norm);fits={n:fit_arm(n,src,norm,data,run) for n in ARMS}
    check([p['order_sha256'] for p in fits['ordinary']['passes']]==[p['order_sha256'] for p in fits['protected']['passes']],'Unmatched batch orders');dump(run/'fit.json',dict(protocol=PROTO,source=common.GAUSSIAN_SHA,code=pins(),training=receipts,arms=fits,seconds=time.monotonic()-start))


@torch.inference_mode()
def predict(run):
    init=read(run/'fit.json');check(init['code']==pins() and init['source']==common.GAUSSIAN_SHA,'Changed fit');src,norm=common.gaussian();models={'original':src};mu=np.array([norm['target_mean'][c] for c in ('dx','dy')]);sd=np.array([norm['target_std'][c] for c in ('dx','dy')]);fit_hash=sha(run/'fit.json')
    for n in ARMS:
        p=run/f'{n}.pt';ck=rd.serving.load_pinned(p,init['arms'][n]['file_sha256']);check(ck['protocol']==PROTO and ck['name']==n,'Wrong arm');m=copy.deepcopy(src);ss=m.state_dict();ss.update(ck['weights']);m.load_state_dict(ss,strict=True);models[n]=m
    f,raw=rd.roster('validation');out=run/'predictions';out.mkdir(exist_ok=False);inputs=[ROOT/f'data/raw/train/input_2023_w{w}.csv' for w in (17,18)];abi=seal([*inputs,out,Path(sys.base_prefix),ROOT/'.venv-neural',Path('/usr/lib'),Path('/usr/share/zoneinfo'),Path('/sys/devices/system/cpu'),Path('/proc/cpuinfo')]);check(abi>0,'No process read guard')
    for forbidden in (ROOT/'data/raw/train/output_2023_w17.csv',ROOT/'runtime/objective_transport/forecasts.parquet'):
        try:forbidden.read_bytes()
        except PermissionError:continue
        raise ValueError('Ground truth or archives available during prediction')
    frames=[]
    for w,grp in f.groupby('week'):
        for chunk in batched(rd.raw_table('input',w,grp,raw),grp):
            z,req=states(src,norm,chunk);pred={k:decoder(m,z[req]).double().numpy()*sd+mu for k,m in models.items()};start=0
            for g,k,p in chunk:
                n,h=p.targets,p.horizon;t=pd.DataFrame(dict(game_id=g,play_id=k,nfl_id=np.repeat(p.ids[:n],h),frame_id=np.tile(np.arange(1,h+1),n),week=w));
                for arm,v in pred.items():t[[arm+'_x',arm+'_y']]=(p.release[:n,None]+(-1 if p.left else 1)*v[start:start+n,:h]).reshape(-1,2)
                frames.append(t);start+=n
            check(start==len(pred['original']),'Packed key count mismatch')
    frame=pd.concat(frames).sort_values(KEY,ignore_index=True);check(len(frame)==62758 and not frame.duplicated(KEY).any() and np.isfinite(frame.to_numpy()).all(),'Incomplete forecast roster');p=out/'points.parquet';frame.to_parquet(p,index=False);dump(out/'seal.json',dict(protocol=PROTO,points=sha(p),fit=fit_hash,landlock=abi,raw_inputs=[raw[str(p.relative_to(ROOT))] for p in inputs]))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('stage',choices=['fit','predict']);ap.add_argument('run',type=Path);a=ap.parse_args();check(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and len(os.sched_getaffinity(0))<=8,'Use at most eight CPU threads and hide CUDA');torch.set_num_threads(len(os.sched_getaffinity(0)));torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);pins();{'fit':fit,'predict':predict}[a.stage](a.run)
