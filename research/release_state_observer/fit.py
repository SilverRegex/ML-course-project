"""Matched end-of-training fits. Development labels are first opened by score.py."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
import os
import time
import hashlib

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from data import HERE,RUN,PROPOSALS,KEY,FROZEN,check,pin,sha,write,trajectories,state_targets
from model import Observer,standardize,sufficient,predict

ARMS=('positions','motion','full')


def fit_one(arm):
    started=time.monotonic();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(829);torch.use_deterministic_algorithms(True)
    parent=pin();train=trajectories('training');dev=trajectories('validation')
    if set(train['keys'][:,0])&set(dev['keys'][:,0]) or len(dev['keys'])!=62758 or len(train['keys'])!=498849:raise ValueError('Invalid split or request count')
    path=PROPOSALS/'training_targets.npy';check(path,parent['training_targets_sha256']);truth=np.load(path);gram,cross=sufficient(train,truth)
    target=state_targets(train,truth); valid=np.isfinite(target[:,1]); empirical=np.nanmean(target,axis=0)
    target[:,:2]/=[5.,2.];target[~valid,1]=0;target=torch.tensor(target,dtype=torch.float32);valid=torch.from_numpy(valid)
    x=train['X'];mu=np.nanmean(x,axis=0);std=np.nanstd(x,axis=0);std[std<1e-8]=1.;last=int(np.cumsum(train['widths'])[ARMS.index(arm)])
    features=standardize(x,mu,std,last);model=Observer(features.shape[1]);init=hashlib.sha256(b''.join(v.detach().numpy().tobytes() for v in model.parameters())).hexdigest();opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    n=len(features); mean_coords=len(truth)*2/n;orders=hashlib.sha256();updates=0;rng=np.random.default_rng(829)
    for epoch in range(1,21):
        order=rng.permutation(n);orders.update(order.astype('<i8').tobytes())
        for ids in np.array_split(order,np.arange(256,n,256)):
            idx=torch.from_numpy(ids);co,s=model(features[idx]);z=target[idx];w=valid[idx]
            # Drop only the label-dependent additive constant from squared error.
            trajectory_loss=(co*(torch.bmm(gram[idx],co)-2*cross[idx])).sum()/(256*mean_coords)
            aux=(s[:,0]-z[:,0]).square().mean()+(s[w,1]-z[w,1]).square().mean()+F.binary_cross_entropy_with_logits(s[:,2],z[:,2])
            opt.zero_grad(set_to_none=True);loss=trajectory_loss+.01*aux;loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);opt.step();updates+=1
        if epoch in (1,5,10,15,20):print(f'{arm}: {epoch}/20 passes, {updates} optimizer updates',flush=True)
    modelpath=RUN/(arm+'.pt');torch.save(dict(model=model.state_dict(),mean=torch.tensor(mu),std=torch.tensor(std),last=last),modelpath)
    saved=torch.load(modelpath,weights_only=True,map_location='cpu');reloaded=Observer(len(mu));reloaded.load_state_dict(saved['model']);reloaded.eval()
    y,state=predict(dev,reloaded,saved['mean'].numpy(),saved['std'].numpy(),saved['last']);return arm,y,state,dict(updates=updates,parameters=sum(p.numel() for p in model.parameters()),
        model_sha256=sha(modelpath),init_sha256=init,orders_sha256=orders.hexdigest(),seconds=time.monotonic()-started,columns_available=last,columns_allocated=len(mu),
        train_tracks=n,dev_tracks=len(dev['starts']),train_state_means=empirical.tolist())


def fit():
    if os.getenv('CUDA_VISIBLE_DEVICES')!='':raise ValueError('CPU only')
    start=time.monotonic();meta=trajectories('validation');frame=pd.DataFrame(meta['keys'][:,:4],columns=KEY);frame['defender']=meta['keys'][:,4].astype(bool);frame[['champion_x','champion_y']]=meta['base'];states=frame.iloc[meta['starts']][KEY[:3]].reset_index(drop=True).copy();records={}
    with ProcessPoolExecutor(3) as pool:
        fs=[pool.submit(fit_one,a) for a in ARMS]
        for job in as_completed(fs):
            arm,y,state,r=job.result();frame[[arm+'_x',arm+'_y']]=y;states[[arm+'_'+s for s in ('acc','turn','reliability')]]=state;records[arm]=r
    for key in ('updates','parameters','init_sha256','orders_sha256','columns_allocated','train_tracks','train_state_means'):
        if not all(r[key]==records['positions'][key] for r in records.values()):raise ValueError(f'Unmatched fit on {key}')
    if frame.isna().any().any() or states.isna().any().any():raise ValueError('Nonfinite forecast')
    frame.to_parquet(RUN/'predictions.parquet',index=False);states.to_parquet(RUN/'states.parquet',index=False)
    write(HERE/'fits.json',dict(arms=records,protocol_sha256=FROZEN,forecasts_sha256=sha(RUN/'predictions.parquet'),states_sha256=sha(RUN/'states.parquet'),
          dependency_sha256={k:sha(HERE/k) for k in ('data.py','model.py','fit.py','features.json')},proposal_receipt_sha256=sha(PROPOSALS.parents[1]/'research/champion_formation/extraction.json'),elapsed_seconds=time.monotonic()-start))
    print('All three final states reloaded and all development forecasts frozen.',flush=True)


if __name__=='__main__':fit()
