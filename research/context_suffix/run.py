"""Compare previously unrequested and requested players' real prefix supervision."""
import argparse
import copy
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from research.role_corridor_energy import release_data as rd
from research.objective_transport.gateway import GAUSSIAN_SHA, ChampionModel, serving

PROTO = 'da55825c32bbbe956f48c6d05f6133edda875d5d7fd499721542093778c28d16'
ARMS = ('requested_prefix','other_players_prefix')
KEY = serving.KEYS


def origin(play):
    """The shifted encoder cannot see the four positions used for prefix labels."""
    valid = play.motion.shape[1] >= 9 and play.horizon + 4 <= 48
    if not valid: return play, False
    prefix = play.motion[:, :-4].copy(); end = prefix[:, -1, :2].astype(float)
    return replace(play, motion=prefix, horizon=play.horizon+4,
                   release=serving.FIELD-end if play.left else end), True


def historical_deltas(motion):
    if motion.shape[1]<9:raise ValueError('Need five prefix frames and four held frames')
    return motion[:,-4:,:2].astype('float64') - motion[:,-5:-4,:2].astype('float64')


def stacked(plays,norm,shifts):
    rows=[]
    for p,s in zip(plays,shifts,strict=True):
        r=serving.encode(p,norm);r['static'][:,:,5]=(s-3.)/3.;rows.append(r)
    return {k:torch.cat([r[k] for r in rows]) for k in rows[0]}


@torch.no_grad()
def frozen_features(model,b):
    dyn,sta,active=b['dynamic'],b['static'],b['player_mask'];n,p=active.shape
    dyn=model.sequence_stem(dyn.permute(0,1,3,2).reshape(n*p,10,20))[...,-1:]
    static=model.feature_stem(sta.reshape(n*p,12,1));x=model.merge_layer(torch.cat((dyn,static),1)).reshape(n,p,256).contiguous()
    for layer in model.encoder.layers[:-1]:x=layer(x,key_padding_mask=~active)
    return x


def predict_packed(model,features,active,choose):
    x=model.encoder.layers[-1](features,key_padding_mask=~active)[choose]
    z=model.pred_sequence_layer(x[:,:,None]).reshape(-1,32,48)
    return model.head.head_mu(model.head.model(z)).transpose(1,2)


def gaussian():
    ck=serving.load_pinned(ROOT/'runtime/weight_interpolation/champion_gaussian_final.pt',GAUSSIAN_SHA)
    rd.require((ck['epoch'],ck['model_kind'],ck['model'],ck['selection'],ck['conditions']['arguments']['loss'])==(120,'ema','champion','fixed_final_pass','gaussian'),'Unexpected source weights')
    norm=ck['conditions']['normalization'];rd.require(norm['contract_sha256']==serving.NORM_SHA,'Wrong training normalization')
    model=ChampionModel(hidden_dim=ck['hidden_dim']).eval().requires_grad_(False);model.load_state_dict(ck['state_dict']);return model,norm


def physical(norm):
    return [torch.tensor([norm[k][c] for c in ('dx','dy')],dtype=torch.float32) for k in ('target_mean','target_std')]


def prepare(model,norm):
    roster,hashes=rd.roster('training');n=len(roster); p=22
    d=dict(native=torch.zeros(n,p,256),early=torch.zeros(n,p,256),active=torch.zeros(n,p,dtype=torch.bool),
           req=torch.zeros(n,p,dtype=torch.bool),eligible=torch.zeros(n,dtype=torch.bool),h=torch.zeros(n,dtype=torch.long),
           y=torch.zeros(n,p,48,2),prefix=torch.zeros(n,p,4,2));cursor=0;parity=0.;tick=time.monotonic()
    for week,group in roster.groupby('week'):
        raw=rd.raw_table('input',week,group,hashes);ys=rd.raw_table('output',week,group,hashes).sort_values(KEY,ignore_index=True)
        lookup=ys.groupby(KEY[:2],sort=False).indices;xy=ys[['x','y']].to_numpy();players=ys.nfl_id.to_numpy();frames=ys.frame_id.to_numpy();queue=[]
        def flush():
            nonlocal cursor,parity
            items=[r[2] for r in queue];es,ok=zip(*(origin(t) for t in items));b=stacked(items,norm,[0]*len(items));be=stacked(es,norm,[4*int(v) for v in ok]);s=slice(cursor,cursor+len(items))
            d['native'][s]=frozen_features(model,b);d['early'][s]=frozen_features(model,be);d['active'][s]=b['player_mask'];d['req'][s]=b['requested_player_mask'];d['h'][s]=b['forecast_horizon'];d['eligible'][s]=torch.tensor(ok)
            if cursor==0:
                for inp,z in [(b,d['native'][s]),(be,d['early'][s])]:
                    sel=inp['player_mask'];pred=predict_packed(model,z,sel,sel);delta=(pred-model(inp)['mean'][sel]).abs().max().item();parity=max(parity,delta)
                rd.require(parity<.00002,'Packed path differs from full untouched weights')
            for j,(g,play,p0) in enumerate(queue):
                h=p0.horizon;k=p0.targets;ind=lookup[g,play];rd.require(np.array_equal(players[ind],np.repeat(p0.ids[:k],h)) and np.array_equal(frames[ind],np.tile(np.arange(1,h+1),k)),'Training player/frame mismatch')
                y=(xy[ind].reshape(k,h,2)-p0.release[:k,None])*(-1 if p0.left else 1);d['y'][cursor+j,:k,:h]=torch.from_numpy(y)
                if ok[j]:d['prefix'][cursor+j,:len(p0.ids)]=torch.from_numpy(historical_deltas(p0.motion))
            cursor+=len(items);queue.clear()
        for item in rd.observed_plays(raw,group):
            queue.append(item)
            if len(queue)==64:flush()
        if queue:flush()
        print(f'week {week}: {cursor}/{n} training releases encoded, {time.monotonic()-tick:.1f}s',flush=True)
    h=d['h'];native=int((d['req']*h[:,None]).sum());rd.require(cursor==12544 and native==498849,'Incomplete training cohort')
    common=d['eligible'] & (d['active']&~d['req']).any(1) & d['req'].any(1)
    counts=dict(native_rows=native,early_requested_rows=int((d['req']*(h+4)[:,None]*d['eligible'][:,None]).sum()),
        common_prefix_plays=int(common.sum()),requested_prefix_rows=int(4*(d['req']*common[:,None]).sum()),
        other_prefix_rows=int(4*((d['active']&~d['req'])*common[:,None]).sum()),parity=parity)
    return d,counts


def select_losses(early,req,h,pre,y,can_compare,other):
    """Actual airborne labels exist only for requested players. Index them before reduction."""
    clock=torch.arange(48,device=h.device);m=clock[None,:]<(h[req]+4)[:,None];before=clock[None,:]<4;requested=early[req]
    dy=(requested[:,:4]-pre[req]).square().sum();after=m & ~before
    yr=torch.cat((pre[req],y[req][:,:44]+pre[req][:,3:4]),dim=1);dy=dy+(requested[after]-yr[after]).square().sum()
    pick=(~req if other else req)&can_compare
    rd.require(pick.any() and req.any(),'Empty supervised population')
    # The extra players are allowed only four observed, not airborne, frames.
    prefix_loss=(early[pick,:4]-pre[pick]).square().mean()
    return dy/(2*m.sum()),prefix_loss,int(m.sum()),int(pick.sum())*4


def train(arm,source,norm,d,counts,out):
    m=copy.deepcopy(source).eval().requires_grad_(False);final=m.encoder.layers[-1];blocks=(m.pred_sequence_layer,m.head.model,m.head.head_mu)
    for b in (final,*blocks):b.requires_grad_(True)
    dec=[p for b in blocks for p in b.parameters()];weights={n:p for n,p in m.named_parameters() if p.requires_grad};ema={n:p.detach().clone() for n,p in weights.items()}
    opt=torch.optim.AdamW([{'params':final.parameters(),'lr':.00002},{'params':dec,'lr':.00005}],weight_decay=.0001)
    mu,sd=physical(norm);clock=torch.arange(48);hist=[];order_hash=hashlib.sha256();steps=0
    for epoch in range(2):
        order=np.random.default_rng(20261128+epoch).permutation(len(d['h']));order_hash.update(order.tobytes());ns=es=ps=0;total=0.
        for ix in order.reshape(-1,64):
            act=d['active'][ix];req=d['req'][ix];h=d['h'][ix];y=d['y'][ix];ok=d['eligible'][ix]
            native=predict_packed(m,d['native'][ix],act,req)*sd+mu;valid=clock[None,:]<h[:,None].expand(-1,22)[req][:,None]
            l0=(native[valid]-y[req][valid]).square().mean();active=act[ok];er=req[ok]; eh=h[ok,None].expand(-1,22)[active]
            early=predict_packed(m,d['early'][ix][ok],active,active)*sd+mu
            common=(active&~er).any(1)&er.any(1);l1,l2,n1,n2=select_losses(early,er[active],eh,d['prefix'][ix][ok][active],y[ok][active],common[:,None].expand_as(active)[active],arm==ARMS[1])
            loss=.5*l0+.4*l1+.1*l2;rd.require(torch.isfinite(loss),'Nonfinite loss');opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(weights.values(),10.,error_if_nonfinite=True);opt.step()
            with torch.no_grad():
                for name,p in weights.items():ema[name].lerp_(p,.01)
            ns+=int(valid.sum());es+=n1;ps+=n2;steps+=1;total+=loss.item()
            if steps%49==0:print(f'{arm} update {steps}/392, objective={loss.item():.6f}',flush=True)
        rd.require(ns==counts['native_rows'] and es==counts['early_requested_rows'] and ps==counts['other_prefix_rows' if arm==ARMS[1] else 'requested_prefix_rows'],'Exposure differs')
        hist.append(dict(native_rows=ns,early_rows=es,prefix_rows=ps,objective=total/196))
    with torch.no_grad():
        for name,p in weights.items():p.copy_(ema[name])
    original=source.state_dict();changed=[k for k,v in m.state_dict().items() if not torch.equal(original[k],v)]
    rd.require(set(changed)==set(weights) and steps==392,'Frozen buffers or trainable weights did not match')
    f=out/(arm+'.pt');torch.save(dict(arm=arm,protocol=PROTO,source=GAUSSIAN_SHA,updated={k:p.detach() for k,p in weights.items()}),f)
    return dict(checkpoint_sha256=rd.sha(f),changed=changed,parameters=sum(p.numel() for p in weights.values()),steps=steps,shuffle_sha256=order_hash.hexdigest(),history=hist)


@torch.inference_mode()
def predict(out):
    rec=json.loads((out/'fit.json').read_bytes());rd.require(rec['protocol_sha256']==PROTO and rec['script_sha256']==rd.sha(Path(__file__)),'Fit identity changed');models={};base,norm=gaussian();models['original']=base
    for a in ARMS:
        f=out/(a+'.pt');rd.require(rd.sha(f)==rec['fits'][a]['checkpoint_sha256'],'Changed checkpoint');c=torch.load(f,map_location='cpu',weights_only=True);m=copy.deepcopy(base);state=m.state_dict();rd.require(set(c['updated'])==set(rec['fits'][a]['changed']) and (c['arm'],c['protocol'],c['source'])==(a,PROTO,GAUSSIAN_SHA),'Wrong delta');state.update(c['updated']);m.load_state_dict(state,strict=True);models[a]=m
    frames=[];f,hashes=rd.roster('validation');mu,sd=physical(norm)
    # Decode float32 outputs with original float64 coordinate scales, as in independent champion replays.
    mu=np.array([norm['target_mean'][a] for a in ('dx','dy')]);sd=np.array([norm['target_std'][a] for a in ('dx','dy')])
    for week,group in f.groupby('week'):
        queue=[];raw=rd.raw_table('input',week,group,hashes)
        def flush():
            p0=[v[2] for v in queue];b=stacked(p0,norm,[0]*len(p0));outcomes={a:model(b)['mean'].numpy() for a,model in models.items()}
            for j,(g,p,z) in enumerate(queue):
                n,h=z.targets,z.horizon;row=dict(game_id=g,play_id=p,nfl_id=np.repeat(z.ids[:n],h),frame_id=np.tile(np.arange(1,h+1),n),week=week)
                for name,means in outcomes.items():
                    xy=z.release[:n,None]+(-1 if z.left else 1)*(means[j,:n,:h].astype(float)*sd+mu);row[name+'_x'],row[name+'_y']=xy.reshape(-1,2).T
                frames.append(pd.DataFrame(row))
            queue.clear()
        for v in rd.observed_plays(raw,group):
            queue.append(v)
            if len(queue)==64:flush()
        if queue:flush()
    df=pd.concat(frames,ignore_index=True).sort_values(KEY,ignore_index=True);rd.require(len(df)==62758 and not df.duplicated(KEY).any(),'Incomplete predictions')
    p=out/'members.parquet';df.to_parquet(p,index=False);rd.write_json(out/'seal.json',dict(member_sha256=rd.sha(p),rows=len(df),fit_sha256=rd.sha(out/'fit.json')))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',choices=('fit','predict'));ap.add_argument('out',type=Path);a=ap.parse_args();rd.require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and rd.sha(HERE/'protocol.md')==PROTO,'CPU or protocol mismatch')
    torch.set_num_threads(min(8,len(os.sched_getaffinity(0))));torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    if a.action=='fit':
        a.out.mkdir(parents=True,exist_ok=False);source,norm=gaussian();d,counts=prepare(source,norm);print('Prepared',counts,flush=True);fits={arm:train(arm,source,norm,d,counts,a.out) for arm in ARMS}
        for k in ('steps','parameters','shuffle_sha256','changed'):rd.require(fits[ARMS[0]][k]==fits[ARMS[1]][k],'Unmatched arms')
        rd.write_json(a.out/'fit.json',dict(protocol_sha256=PROTO,script_sha256=rd.sha(Path(__file__)),source_sha256=GAUSSIAN_SHA,counts=counts,fits=fits,torch=str(torch.__version__)))
    else:predict(a.out)
