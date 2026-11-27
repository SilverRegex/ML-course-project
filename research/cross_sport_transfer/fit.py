"""Two equal-budget pretraining and downstream NFL fits on a common physical forecast."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import hashlib
import json
import multiprocessing as mp
import os
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from acquire import HERE,RUN,FROZEN,sha,write
from data import KEY,load_cache,nfl,soccer

ALL=None


def enc(width):return nn.Sequential(nn.Linear(width,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU())


def head():
    m=nn.Sequential(nn.Linear(74,48),nn.SiLU(),nn.Linear(48,6));nn.init.zeros_(m[-1].weight);nn.init.zeros_(m[-1].bias);return m


def basis(t):return np.column_stack((t,.5*t*t/(1+t),t*np.square(-np.expm1(-t/.6))))


def stats(d):
    i=d['index'];phi=basis(.1*d['step']);rel=(d['truth']-d['base'])*d['sign'][:,None];y=np.einsum('nij,nj->ni',d['basis'][i],rel)
    g=np.add.reduceat(phi[:,:,None]*phi[:,None,:],d['starts'],axis=0);v=np.add.reduceat(phi[:,:,None]*y[:,None,:],d['starts'],axis=0)
    return torch.from_numpy(g.astype('float32')),torch.from_numpy(v.astype('float32'))


def state_hash(model):return hashlib.sha256(b''.join(v.detach().numpy().tobytes() for v in model.parameters())).hexdigest()


def standardized(z,mu,sd):return ((z-mu)/sd).clamp(-8.,8.)


def context(d,encoder):
    with torch.no_grad():embed=encoder(torch.from_numpy(d['x']))
    return torch.cat((embed,torch.tensor(d['ctx'],dtype=torch.float32)),dim=1)


def forecasts(d,m,encoder,mu,sd):
    with torch.inference_mode():c=m(standardized(context(d,encoder),mu,sd)).numpy().reshape(-1,3,2)
    i=d['index'];err=np.einsum('nj,njk->nk',basis(.1*d['step']),c[i]);return d['base']+np.einsum('ni,nij->nj',err,d['basis'][i])*d['sign'][:,None]


def arm(kind):
    ax,ay,bx,by,data=ALL;torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);torch.manual_seed(243)
    start=time.monotonic();model=enc(ax.shape[1]);aux=nn.Linear(64,6);net=nn.Sequential(model,aux);initial=state_hash(net);opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
    common=np.random.default_rng(243);supp=np.random.default_rng(942);common_hash=hashlib.sha256();second_hash=hashlib.sha256();sx,sy=(bx,by) if kind=='transfer' else (ax,ay)
    for step in range(1,1001):
        ia=common.integers(0,len(ax),128);ib=supp.integers(0,len(sx),128);common_hash.update(ia.astype('<i8').tobytes());second_hash.update(ib.astype('<i8').tobytes());x=torch.from_numpy(np.concatenate((ax[ia],sx[ib])));y=torch.from_numpy(np.concatenate((ay[ia],sy[ib])))
        opt.zero_grad(set_to_none=True);loss=(net(x)-y).square().mean();loss.backward();opt.step()
        if step%250==0:print(f'{kind}: motion pretraining {step}/1000',flush=True)
    pre_seconds=time.monotonic()-start;model.eval();model.requires_grad_(False);frozen=state_hash(model);del opt,aux,net
    tr=data['training'];dev=data['validation'];ctx=context(tr,model);mu=ctx.mean(0);sd=ctx.std(0,unbiased=False);sd[sd<1e-6]=1;ctx=standardized(ctx,mu,sd);g,v=stats(tr);torch.manual_seed(116);m=head();head_init=state_hash(m);opt=torch.optim.AdamW(m.parameters(),lr=.0005,weight_decay=.0001);rng=np.random.default_rng(116);ordhash=hashlib.sha256();updates=0;batch_coords=256*2*len(tr['keys'])/len(ctx)
    for epoch in range(1,9):
        order=rng.permutation(len(ctx));ordhash.update(order.astype('<i8').tobytes())
        for startrow in range(0,len(order),256):
            ids=torch.from_numpy(order[startrow:startrow+256]);c=m(ctx[ids]).reshape(-1,3,2);loss=(c*(torch.bmm(g[ids],c)-2*v[ids])).sum()/batch_coords
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5.,error_if_nonfinite=True);opt.step();updates+=1
        if epoch%2==0:print(f'{kind}: downstream NFL passes {epoch}/8, {updates} updates',flush=True)
    if state_hash(model)!=frozen:raise ValueError('Frozen encoder changed')
    path=RUN/(kind+'.pt');torch.save(dict(encoder=model.state_dict(),head=m.state_dict(),mu=mu,sd=sd,input_width=ax.shape[1]),path);saved=torch.load(path,map_location='cpu',weights_only=True);encoder=enc(saved['input_width']);encoder.load_state_dict(saved['encoder']);down=head();down.load_state_dict(saved['head']);y=forecasts(dev,down,encoder,saved['mu'],saved['sd'])
    if not np.isfinite(y).all():raise ValueError('Nonfinite forecasts')
    return kind,y,dict(pretraining_updates=1000,downstream_updates=updates,downstream_passes=8,pretraining_batch=256,
        nfl_pretraining_draws=256000 if kind=='nfl_only' else 128000,soccer_pretraining_draws=0 if kind=='nfl_only' else 128000,
        pretrain_parameters=sum(p.numel() for p in encoder.parameters())+65*6,downstream_parameters=sum(p.numel() for p in down.parameters()),
        initial_encoder_and_aux_sha256=initial,initial_head_sha256=head_init,frozen_encoder_sha256=frozen,model_sha256=sha(path),
        first_half_indices_sha256=common_hash.hexdigest(),supplement_indices_sha256=second_hash.hexdigest(),nfl_head_order_sha256=ordhash.hexdigest(),
        pretrain_seconds=pre_seconds,fit_and_reload_seconds=time.monotonic()-start)


def main():
    global ALL
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('CPU-only run required')
    start=time.monotonic();cache=load_cache();ax,ay,data,cuts=nfl(cache);del cache;print('NFL observed-motion examples',len(ax),flush=True);bx,by,sections=soccer();print('DFL observed-motion examples',len(bx),flush=True)
    if not all(np.isfinite(x).all() for x in (ax,ay,bx,by)):raise ValueError('Nonfinite source')
    ALL=ax,ay,bx,by,data;dev=data['validation'];tr=data['training'];frame=pd.DataFrame(dev['keys'][:,:4],columns=KEY);frame['defender']=dev['keys'][:,4].astype(bool);frame['week']=dev['week'][dev['index']];frame[['champion_x','champion_y']]=dev['base'];recs={};prep=time.monotonic()-start
    with ProcessPoolExecutor(2,mp_context=mp.get_context('fork')) as pool:
        for job in as_completed([pool.submit(arm,a) for a in ('nfl_only','transfer')]):
            name,y,r=job.result();recs[name]=r;frame[[name+'_x',name+'_y']]=y
    for k in ('pretraining_updates','downstream_updates','pretraining_batch','pretrain_parameters','downstream_parameters','initial_encoder_and_aux_sha256','initial_head_sha256','first_half_indices_sha256','nfl_head_order_sha256'):
        if recs['nfl_only'][k]!=recs['transfer'][k]:raise ValueError(f'Unequal control on {k}')
    path=RUN/'forecasts.parquet';frame.sort_values(KEY).to_parquet(path,index=False)
    write(HERE/'fits.json',dict(protocol_sha256=FROZEN,source_receipt_sha256=sha(HERE/'source.json'),fit_sources_sha256={n:sha(HERE/n) for n in ('fit.py','data.py','acquire.py')},nfl_source_windows=len(ax),nfl_source_origins=cuts,soccer_source_windows=len(bx),soccer_sections=sections,feature_width=ax.shape[1],nfl_train_tracks=len(tr['starts']),nfl_train_rows=len(tr['keys']),dev_tracks=len(dev['starts']),dev_rows=len(dev['keys']),arms=recs,forecasts_sha256=sha(path),prepare_seconds=prep,elapsed_seconds=time.monotonic()-start));print('Both models reloaded and all development predictions frozen.',flush=True)


if __name__=='__main__':main()
