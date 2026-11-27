"""Warm-start one champion decoder and change the primary score at observed player roles."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]; OUT=ROOT/'runtime/role_conditioned_objective'
CK=ROOT/'runtime/role_priority/champion_huber_final.pt'
PARENT='940b9bc75f61819462a847648acb86b6cf967d907684b1cc17dc2b50a82ebd2c'
PROTOCOL='f01726a747e3f398e252875c592270d93f05bc2f025eb565f3745879b4a418cf'
ARMS=('all_huber','all_gaussian','def_huber_rec_gaussian','def_gaussian_rec_huber')
KEY=['game_id','play_id','nfl_id','frame_id']; TRACK=KEY[:3]; PLAY=KEY[:2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from nfl_champion import ChampionModel


def sha(path):
    with path.open('rb') as stream: return hashlib.file_digest(stream,'sha256').hexdigest()


def verify(path,expected):
    if sha(path)!=expected: raise ValueError(f'Changed artifact: {path}')
    return path


def save(path,obj):
    with path.open('x') as f: json.dump(obj,f,indent=2,allow_nan=False);f.write('\n')


def check(value,message):
    if not value:raise ValueError(message)


def cpu():
    check(os.getenv('CUDA_VISIBLE_DEVICES')=='','CPU-only')
    allowed=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,allowed[:5]);torch.set_num_threads(min(4,len(allowed)));torch.set_num_interop_threads(1)
    torch.random.default_generator.manual_seed(0);torch.use_deterministic_algorithms(True)
    verify(HERE/'protocol.md',PROTOCOL);verify(CK,PARENT)


def source():
    ck=torch.load(CK,map_location='cpu',weights_only=True)
    check(ck['epoch']==120 and ck['model_kind']=='ema' and ck['conditions']['arguments']['loss']=='temporal_huber','Unexpected parent')
    return ck


def decode(model,x,var):
    clock=model.pred_sequence_layer(x.unsqueeze(-1)).reshape(-1,32,48)
    shared=model.head.model(clock)
    return model.head.head_mu(shared).transpose(1,2),model.head.head_var(shared).transpose(1,2) if var else None


def prepare(ck):
    receipt=json.loads(verify(ROOT/'research/phase_decoder/extraction.json','59e7a0dead3b0e07ebac49800ba50d0a80faebd5c41dc9ec474adbaa63c1ab20').read_bytes())
    training=ROOT/'runtime/phase_decoder/training.npz'; verify(training,receipt['features_sha256'])
    manifest=json.loads(verify(ROOT/'research/origin_innovation/extraction_manifest.json','827e5006dcfe18f3bbcf87be9d5400348dc351722a22762c1d5dee22f40364ef').read_bytes())
    con=ck['conditions'];check(receipt['checkpoint_sha256']==manifest['checkpoint_sha256']==PARENT and receipt['normalization_sha256']==con['normalization']['contract_sha256'] and receipt['cache_sha256']==con['cache_sha256'],'Source provenance')
    roster=pd.DataFrame(json.loads(verify(ROOT/'data/cache/leading_reference/split.json','c0c979e0572556c80ade0f72bff93551b122d3b1900e326a132ab0989d6ea48a').read_bytes())['training']).astype(dict(game_id='int64',play_id='int64'))
    check(len(roster)==12544 and roster.game_id.nunique()==240 and set(roster.week)==set(range(1,17)) and not roster.duplicated(PLAY).any(),'Wrong training cohort')
    roster['play_index']=np.arange(len(roster)); rosters=[];outcomes=[]
    for w,plays in roster.groupby('week'):
        p=ROOT/f'data/raw/train/input_2023_w{w:02d}.csv'; verify(p,manifest['raw_sha256'][p.name]); meta=pd.read_csv(p,usecols=TRACK+['player_to_predict','player_role','num_frames_output','play_direction']).drop_duplicates()
        active=meta.loc[meta.player_to_predict].merge(plays[PLAY+['play_index']],on=PLAY,how='inner',validate='many_to_one');rosters.append(active)
        p=ROOT/f'data/raw/train/output_2023_w{w:02d}.csv';verify(p,manifest['raw_sha256'][p.name]);outcomes.append(pd.read_csv(p,usecols=KEY+['x','y']).merge(plays[PLAY],on=PLAY,how='inner',validate='many_to_one'))
    tr=pd.concat(rosters,ignore_index=True);tr['slot_order']=tr.nfl_id.astype(str);tr=tr.sort_values(['play_index','slot_order'],ignore_index=True)
    check(set(tr.player_role)=={'Defensive Coverage','Targeted Receiver'} and not tr.duplicated(TRACK).any() and set(tr.play_direction)=={'left','right'},'Role or direction ambiguity')
    with np.load(training) as d:
        x=torch.from_numpy(d['features'][:,:256].copy()); er=d['error']; pi=d['plays']; h=d['length']
    check(len(tr)==40981 and len(x)==len(tr) and np.array_equal(pi,tr.play_index) and np.array_equal(h,tr.num_frames_output) and h.sum()==498849,'Request shape or row order')
    ix=np.repeat(np.arange(len(tr)),h); t=np.arange(len(ix))-np.repeat(np.cumsum(h)-h,h);keys=pd.MultiIndex.from_arrays([*(tr[k].to_numpy()[ix] for k in TRACK),t+1],names=KEY)
    fpath=ROOT/'runtime/origin_innovation/extraction/train_features.parquet';verify(fpath,manifest['artifacts'][fpath.name]);
    f=pd.read_parquet(fpath,columns=KEY+['player_role','release_x','release_y','pred_x','pred_y']).set_index(KEY,verify_integrity=True)
    raw=pd.concat(outcomes,ignore_index=True).set_index(KEY,verify_integrity=True)
    check(len(f)==len(raw)==len(keys) and keys.is_unique and keys.isin(raw.index).all() and keys.isin(f.index).all(),'Raw/extracted training keys');f=f.reindex(keys);raw=raw.reindex(keys)
    check(np.array_equal(f.player_role,tr.player_role.to_numpy()[ix]),'Observed raw roles differ')
    origin=f[['release_x','release_y']].to_numpy();sign=np.where(tr.play_direction.to_numpy()[ix]=='right',1.,-1.)[:,None];prior=f[['pred_x','pred_y']].to_numpy();xy=raw[['x','y']].to_numpy()
    err=(xy-prior)*sign
    check(np.isfinite(xy).all() and np.max(np.abs(er[ix,t]-err))<2e-4,'Cached training residual disagrees with keys/raw labels')
    def packed(coords):
        a=np.zeros((len(tr),48,2),np.float64);a[ix,t]=coords;return torch.from_numpy(a)
    return x,packed((xy-origin)*sign),packed((prior-origin)*sign),torch.from_numpy(h),torch.tensor(tr.player_role.eq('Targeted Receiver').to_numpy()),np.searchsorted(pi,np.arange(12545)),receipt


def gaussian_rows(arm,receiver):
    if arm=='all_huber':return torch.zeros_like(receiver)
    if arm=='all_gaussian':return torch.ones_like(receiver)
    if arm=='def_huber_rec_gaussian':return receiver
    if arm=='def_gaussian_rec_huber':return ~receiver
    raise ValueError(f'Unknown arm {arm}')


def primary(arm, mean, raw, y, receiver, valid, sd, multiplier, denom):
    check(receiver.dtype==valid.dtype==torch.bool and receiver.shape==(len(valid),) and valid.shape==y.shape[:-1] and mean.shape==y.shape,'Role/target masks')
    g=gaussian_rows(arm,receiver)[:,None] & valid; h=valid & ~g
    clock=torch.exp(-.03*torch.arange(valid.shape[1],dtype=mean.dtype)).expand_as(valid)
    e=mean[h]-y[h]; abs_e=e.abs(); quad=abs_e.clamp_max(.5)
    total=((.5*quad.square()+.5*(abs_e-quad))*clock[h][:,None]).sum()
    if g.any():
        e=mean[g]-y[g];v=(F.softplus(raw[g].double())+.001)*sd.square()
        total=total+multiplier*(.5*(v.log()+e.square()/v)*clock[g][:,None]).sum()
    return total/denom


def calibrate(model,x,y,prior,h,receiver,mu,sd):
    mask=torch.arange(48)<h[:,None]; errors=torch.zeros_like(y);delta=0.
    with torch.no_grad():
        for i in range(0,len(x),256):
            sl=slice(i,i+256); pred=decode(model,x[sl],False)[0].double()*sd+mu
            delta=max(delta,float((pred[mask[sl]]-prior[sl][mask[sl]]).abs().max())); errors[sl]=pred-y[sl]
    check(delta<2e-4,'Independent parent training replay')
    v0=errors[mask].square().mean(0);a=v0/sd.square()-.001;check((a>0).all(),'Variance below chosen floor')
    bias=(a+torch.log(-torch.expm1(-a))).float()
    v=(F.softplus(bias.double())+.001)*sd.square();w=torch.exp(-.03*torch.arange(48,dtype=torch.float64))[None,:,None]
    gh=w*errors.clamp(-.5,.5);gg=w*errors/v
    def stats(m):return dict(huber=float(gh[m].square().mean().sqrt()),gaussian=float(gg[m].square().mean().sqrt()),rows=int(m.sum()))
    result={key:stats(m) for key,m in [('all',mask),('receiver',mask&receiver[:,None]),('defender',mask&~receiver[:,None])]};k=result['all']['huber']/result['all']['gaussian']
    return bias,k,dict(variance_yards2=v.tolist(),variance_raw_bias=bias.tolist(),gaussian_multiplier=k,output_gradient_rms_without_common_denominator=result,max_cached_parent_replay_difference_yards=delta)


def fit_one(arm,ck,x,y,h,receiver,starts,mu,sd,bias,k):
    start=time.monotonic();model=ChampionModel().eval().requires_grad_(False);model.load_state_dict(ck['state_dict']);var=model.head.head_var[0]
    var.weight.zero_();var.bias.copy_(bias);use_var=arm!='all_huber'
    for block in (model.pred_sequence_layer,model.head.model,model.head.head_mu):block.requires_grad_(True)
    var.requires_grad_(use_var); params=dict((n,p) for n,p in model.named_parameters() if p.requires_grad)
    ema={n:p.detach().clone() for n,p in params.items()};opt=torch.optim.AdamW(params.values(),lr=.0001,weight_decay=.0001)
    history=[];updates=0;localclock=torch.arange(48); denom=2*498849/196
    for epoch in (121,122,123):
        order=np.random.default_rng(20261127+epoch).permutation(12544);rows=rec_rows=0;loss_sum=0.
        for group in order.reshape(-1,64):
            ids=np.concatenate([np.arange(starts[i],starts[i+1]) for i in group]); mask=localclock<h[ids,None];rec=receiver[ids]
            opt.zero_grad(set_to_none=True);pred,raw=decode(model,x[ids],use_var);loss=primary(arm,pred.double()*sd+mu,raw,y[ids],rec,mask,sd,k,denom)
            check(torch.isfinite(loss),'Invalid loss');loss.backward();torch.nn.utils.clip_grad_norm_(params.values(),10.,error_if_nonfinite=True);opt.step()
            with torch.no_grad():
                for n,p in params.items():ema[n].lerp_(p,.01)
            updates+=1;rows+=int(mask.sum());rec_rows+=int(mask[rec].sum());loss_sum+=loss.item()
        check(rows==498849 and rec_rows==int(h[receiver].sum()),'Incomplete role exposure')
        history.append(dict(pass_number=epoch,rows=rows,receiver_rows=rec_rows,defender_rows=rows-rec_rows,updates=196,mean_objective=loss_sum/196,order_sha256=hashlib.sha256(order.tobytes()).hexdigest()))
        print(arm,epoch,updates,'updates',round(time.monotonic()-start,1),'s',flush=True)
    if not use_var:check(var.weight.grad is None and var.bias.grad is None and not var.weight.any() and torch.equal(var.bias,bias),'Inactive variance changed')
    for n in ('head.head_var.0.weight','head.head_var.0.bias'):
        if n not in ema:ema[n]=model.state_dict()[n].clone()
    statepath=OUT/(arm+'.pt')
    with statepath.open('xb') as f:torch.save(dict(parent=PARENT,arm=arm,protocol=PROTOCOL,updates=updates,state=ema),f)
    return dict(history=history,updates=updates,active_trainable_elements=sum(p.numel() for p in params.values()),final_ema_sha256=sha(statepath),wall_seconds=time.monotonic()-start)


def main():
    cpu();ck=source();start=time.monotonic();x,y,prior,h,rec,starts,receipt=prepare(ck);model=ChampionModel().eval().requires_grad_(False);model.load_state_dict(ck['state_dict']);n=ck['conditions']['normalization']
    mu,sd=[torch.tensor([n[j][a] for a in ('dx','dy')],dtype=torch.float64) for j in ('target_mean','target_std')]
    bias,k,cal=calibrate(model,x,y,prior,h,rec,mu,sd);save(OUT/'calibration.json',cal);del prior
    print('Verified training cache and gradient scale:',json.dumps(cal),flush=True)
    fits={arm:fit_one(arm,ck,x,y,h,rec,starts,mu,sd,bias,k) for arm in ARMS}
    orders=[[e['order_sha256'] for e in f['history']] for f in fits.values()];check(all(v==orders[0] for v in orders) and all(f['updates']==588 for f in fits.values()),'Unmatched updates')
    save(OUT/'fit.json',dict(protocol_sha256=PROTOCOL,source_sha256=PARENT,fit_code_sha256=sha(Path(__file__)),training_cache=receipt,role_scale_calibration=cal,fits=fits,seconds=time.monotonic()-start,allowed_cpu_ids=sorted(os.sched_getaffinity(0)),threads=torch.get_num_threads()))

if __name__=='__main__':main()
