"""Learn a training-only route dictionary; fit and seal two matched single-backbone forecasts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
import torch
from torch.nn import functional as F

from model import axes,knots,weights,Head,K

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT))
from research.tail_expectation.study import World,INPUTS,KEYS,sha,check,dump

PROTO='0d237fb6e8ac7e601b95eb00b9e5b5b9e29b206a1aa7b0b454395f530e5f4d88'
ARMS=('expected_mse','conditional_shape')
PARENT_SHA='d0e8265364e3c3173d47e42eb3b2b8857f046f6ff42dfcf31b72144f99ddb126'
ANCHORS='1738fe6e0b4282041509ef18bcfe70da38307b946d9e3b05f641fb6adb480b98'


class Chart:
    def __init__(self,split):
        self.w=World(split);w=self.w
        receipt=ROOT/'research/role_corridor/proposals.json';check(sha(receipt)==ANCHORS,'Changed anchor manifest')
        short='train' if split=='training' else 'dev';p=ROOT/f'runtime/role_corridor/{short}_features.parquet';check(sha(p)==json.loads(receipt.read_bytes())['splits'][short]['sha256'],'Changed anchors')
        meta=pd.read_parquet(p,columns=KEYS+['release_x','release_y','play_direction','horizon','player_role']);meta=meta[meta.frame_id==1].set_index(KEYS[:3],verify_integrity=True)
        index=pd.MultiIndex.from_arrays(w.keys.T,names=KEYS[:3]);m=meta.loc[index];check(m.index.equals(index) and np.array_equal(w.h,m.horizon) and np.array_equal(w.defender,m.player_role.eq('Defensive Coverage')) and np.array_equal(w.sign,np.where(m.play_direction.eq('left'),-1,1)),'Anchor population mismatch')
        anchor=m[['release_x','release_y']].to_numpy();v=w.x[:,284:286].numpy().astype(float)*5.;self.R=axes(v);self.Ts=torch.tensor((w.h*.1)**1.5,dtype=torch.float32)
        if split=='training':
            p=ROOT/'runtime/route_timing/training_parent.npy';check(sha(p)==PARENT_SHA,'Expected observation-only training parent');parent=np.load(p,allow_pickle=False)
        else:parent=w.xy
        canon=(parent-anchor[w.track])*w.sign[w.track,None];err=canon-v[w.track]*(w.t*.1)[:,None]
        native=np.einsum('bi,bij->bj',err,self.R[w.track]);den=(w.h*.1)**1.5
        self.native=(knots(native,w.row_starts[:-1],w.h)/den[:,None,None]).reshape(-1,8)
        self.B=weights(w.t,w.h[w.track]);self.role=w.defender.astype('int64');self.true=None
        if split=='training':
            dy=np.einsum('bi,bij->bj',w.target.numpy(),self.R[w.track]);self.target=torch.tensor(dy,dtype=torch.float32)
            self.true=(knots(native+dy,w.row_starts[:-1],w.h)/den[:,None,None]).reshape(-1,8)
        check(np.isfinite(self.native).all(),'Nonfinite motion prior')


def dictionary(data):
    centers=[];freq=[];temp=[];counts=[]
    for role in range(2):
        use=data.role==role; observed=data.true[use];h=data.w.h[use]
        km=KMeans(n_clusters=K,n_init=5,random_state=37,algorithm='lloyd').fit(observed,sample_weight=h)
        c=km.cluster_centers_;dist=np.square(observed[:,None]-c).mean(-1);cls=dist.argmin(1)
        count=np.bincount(cls,minlength=K);check(count.min()>0,'Empty motion cluster')
        mass=np.bincount(cls,weights=h,minlength=K);centers.append(c);freq.append(mass/mass.sum());temp.append(max(.0225,float(np.median(dist.min(1)))));counts.append(count.tolist())
    return dict(centers=np.array(centers).tolist(),freq=np.array(freq).tolist(),temp=temp,training_counts=counts)


def prepare(data,bank):
    centers=np.asarray(bank['centers'])[data.role];freq=np.asarray(bank['freq'])[data.role];temp=np.asarray(bank['temp'])[data.role]
    logits=-np.square(data.native[:,None]-centers).mean(-1)/temp[:,None];p=np.exp(logits-logits.max(1,keepdims=True));prior=.8*(p/p.sum(1,keepdims=True))+.2*freq
    data.logprior=torch.from_numpy(np.log(prior).astype('float32'));data.centers=torch.from_numpy(centers.astype('float32'))
    if data.true is not None:data.cls=torch.from_numpy(np.square(data.true[:,None]-centers).mean(-1).argmin(1))


def fit(arm,data,out):
    w=data.w;torch.manual_seed(37);rng=np.random.default_rng(37);xf=w.x.double();head=Head(xf.mean(0).float(),xf.std(0,correction=0).clamp_min(.001).float());del xf
    initial=hashlib.sha256(b''.join(v.detach().numpy().tobytes() for v in head.state_dict().values())).hexdigest();opt=torch.optim.AdamW(head.parameters(),lr=.0005,weight_decay=.0001);order=hashlib.sha256();hist=[]
    for epoch in range(6):
        perm=rng.permutation(w.n);order.update(perm.tobytes());total=0.;seen=0
        for plays in perm.reshape(-1,64):
            ix,rows,tr=w.batch(plays);avg,cond,logits=head(w.x[ix],data.centers[ix],data.logprior[ix]);cls=data.cls[ix]
            if arm=='conditional_shape':
                knots_hat=cond[torch.arange(len(ix)),cls];ce=F.cross_entropy(logits,cls,reduction='none')[tr].mean()
            else:knots_hat=avg;ce=0.
            delta=(knots_hat[tr]*data.B[rows,:,None]).sum(1)*data.Ts[ix][tr,None];loss=F.mse_loss(delta,data.target[rows])+.1*ce
            check(loss.isfinite().item(),'Nonfinite fit');opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),10.,error_if_nonfinite=True);opt.step();seen+=len(rows);total+=loss.item()*len(rows)
        check(seen==498849,'Missing training examples');hist.append(total/seen);print(arm,epoch+1,'/6',seen,flush=True)
    path=out/(arm+'.pt');torch.save(dict(state=head.state_dict(),arm=arm,protocol=PROTO),path)
    return dict(checkpoint_sha256=sha(path),initial_sha256=initial,order_sha256=order.hexdigest(),updates=6*(w.n//64),parameters=sum(p.numel() for p in head.parameters()),training_objective=hist)


@torch.inference_mode()
def predict(out,receipt):
    bank_path=out/'dictionary.json';check(sha(bank_path)==receipt['dictionary_sha256'],'Dictionary changed');bank=json.loads(bank_path.read_bytes());d=Chart('validation');prepare(d,bank);w=d.w
    check(d.true is None and not hasattr(d,'cls') and w.target is None,'Realized classes must not enter deployment')
    f=pd.DataFrame(w.keys[w.track],columns=KEYS[:3]);f['frame_id']=w.t;f['defender']=w.defender[w.track];f[['parent_x','parent_y']]=w.xy
    for a in ARMS:
        p=out/(a+'.pt');check(sha(p)==receipt['fits'][a]['checkpoint_sha256'],'Head changed');ck=torch.load(p,map_location='cpu',weights_only=True);check((ck['arm'],ck['protocol'])==(a,PROTO),'Head identity')
        head=Head(torch.zeros(292),torch.ones(292));head.load_state_dict(ck['state']);head.eval();outxy=np.full_like(w.xy,np.nan)
        for low in range(0,w.n,64):
            ix,rows,tr=w.batch(range(low,min(w.n,low+64)));u,_,_=head(w.x[ix],d.centers[ix],d.logprior[ix]);pred=(u[tr]*d.B[rows,:,None]).sum(1)*d.Ts[ix][tr,None]
            outxy[rows]=w.xy[rows]+w.sign[w.track[rows],None]*np.einsum('bi,bji->bj',pred.numpy(),d.R[w.track[rows]])
        check(np.isfinite(outxy).all(),'Incomplete release');f[[a+'_x',a+'_y']]=outxy
    path=out/'forecasts.parquet';f.sort_values(KEYS).to_parquet(path,index=False);dump(out/'seal.json',dict(rows=len(f),forecast_sha256=sha(path),fit_sha256=sha(out/'fit.json'),validation_sha256=INPUTS['validation']))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('action',choices=['fit','predict']);cli.add_argument('out',type=Path);a=cli.parse_args();out=a.out
    check(sha(HERE/'protocol.md')==PROTO and os.getenv('CUDA_VISIBLE_DEVICES')=='' and len(os.sched_getaffinity(0))<=4,'Protocol/compute mismatch');torch.set_num_threads(len(os.sched_getaffinity(0)));torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    if a.action=='fit':
        out.mkdir(parents=True,exist_ok=False);data=Chart('training');bank=dictionary(data);prepare(data,bank);dump(out/'dictionary.json',bank);fits={arm:fit(arm,data,out) for arm in ARMS}
        for k in ('initial_sha256','order_sha256','updates','parameters'):check(fits[ARMS[0]][k]==fits[ARMS[1]][k],'Unmatched '+k)
        dump(out/'fit.json',dict(protocol_sha256=PROTO,source={p.name:sha(p) for p in (Path(__file__),HERE/'model.py')},dictionary_sha256=sha(out/'dictionary.json'),training_sha256=INPUTS['training'],parent_sha256=PARENT_SHA,rows=498849,tracks=40981,fits=fits))
    else:
        rec=json.loads((out/'fit.json').read_bytes());check(rec['protocol_sha256']==PROTO and all(sha(HERE/n)==h for n,h in rec['source'].items()),'Fit code mismatch');predict(out,rec)
