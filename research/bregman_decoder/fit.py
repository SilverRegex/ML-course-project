"""Paired warm-start continuation of the unchanged champion decoder on original requests."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNTIME = ROOT / 'runtime/bregman_decoder'
sys.path.insert(0, str(ROOT / 'research/defender_control_variate'))
from train import CK, SOURCE, ChampionModel, DecoderFit, packed_mean, require, sha, write_json
from nfl_primary_path_scores import inertial_path_bregman

KEY = ['game_id', 'play_id', 'nfl_id']
PROTOCOL = '706e9ce765da60597be3786b95811fddc8ce2edcf267e8c76fd872100a773d62'
PRIMITIVE = '6f6ab46094c9b805d71ac1cc51234bd336224ccca5abd46bc909f485ac92cea4'
PHASE = '59e7a0dead3b0e07ebac49800ba50d0a80faebd5c41dc9ec474adbaa63c1ab20'
ORIGIN = '827e5006dcfe18f3bbcf87be9d5400348dc351722a22762c1d5dee22f40364ef'
SPLIT = 'c0c979e0572556c80ade0f72bff93551b122d3b1900e326a132ab0989d6ea48a'
ARMS = ('mse', 'bregman')


def verified(path, expected):
    require(sha(path) == expected, f'Changed artifact: {path}')
    return path


def cpu():
    require(os.getenv('CUDA_VISIBLE_DEVICES') == '', 'CPU-only execution')
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.random.default_generator.manual_seed(0)


def bregman(mean, target, mask, velocity):
    # Packed trajectories still retain every time step and both coordinate axes.
    return inertial_path_bregman(mean.unsqueeze(0), target.unsqueeze(0), mask.unsqueeze(0),
                                 velocity.unsqueeze(0), scale_yards=1.)


def check_math():
    gen = torch.Generator().manual_seed(0)
    y1, y2, f = [torch.randn(2, 5, 2, generator=gen, dtype=torch.float64) for _ in range(3)]
    v = torch.tensor([[3.,-2.],[-1.,2.]], dtype=torch.float64)
    mask = torch.arange(5)[None, :] < torch.tensor([[5],[3]])
    mean = (.8*y1+.2*y2).requires_grad_()
    risk = lambda z: .8*bregman(z,y1,mask,v)+.2*bregman(z,y2,mask,v)
    risk_delta = (risk(f)-risk(mean)-bregman(f,mean,mask,v)).item()
    mean_grad = torch.autograd.grad(risk(mean),mean)[0].abs().max().item()
    anchor = (torch.arange(1,6,dtype=torch.float64)[None,:,None]*.1*v[:,None]).requires_grad_()
    ga = torch.autograd.grad(bregman(anchor,y1,mask,v),anchor)[0]
    gm = torch.autograd.grad((anchor[mask]-y1[mask]).square().mean(),anchor)[0]
    at_anchor = (ga-gm).abs().max().item()
    f.requires_grad_(); grad = torch.autograd.grad(bregman(f,y1,mask,v),f)[0]
    z=(f-anchor).masked_fill(~mask[...,None],0.);e=(f-y1).masked_fill(~mask[...,None],0.)
    m=2*mask.sum(1); q=(1+z.square().sum((1,2))/m).sqrt(); dot=(z*e).sum((1,2))
    analytic=2/m.sum()*(e/q[:,None,None]-z*(dot/(m*q**3))[:,None,None]);hessian=(analytic-grad).abs().max().item()
    poisoned=y1.masked_fill(~mask[...,None],float('nan'));torch.testing.assert_close(bregman(f,poisoned,mask,v),bregman(f,y1,mask,v))
    require(max(abs(risk_delta),mean_grad,at_anchor,hessian)<1e-12,'Physical mean or gradient identity failed')
    return dict(asymmetric_mean_risk_identity_abs_error=risk_delta.__abs__(),at_conditional_mean_max_gradient=mean_grad,
                at_anchor_max_difference_from_mse_gradient=at_anchor,maximum_hessian_gradient_difference=hessian,poisoned_padding_equal=True)


def anchor_table(roster, record):
    parts=[]
    for week,group in roster.groupby('week'):
        p=ROOT / f'data/raw/train/input_2023_w{week:02d}.csv'
        blob=p.read_bytes();require(hashlib.sha256(blob).hexdigest()==record['raw_sha256'][p.name],'Raw input changed')
        a=pd.read_csv(io.BytesIO(blob), usecols=KEY+['frame_id','player_to_predict','num_frames_output','play_direction','x','y'])
        a=a[a.player_to_predict].merge(group[KEY[:2]+['play_index']],on=KEY[:2],validate='many_to_one').sort_values(KEY+['frame_id'])
        require(not a.duplicated(KEY+['frame_id']).any(),'Duplicate history keys')
        last_frame=a.groupby(KEY,sort=False).frame_id.transform('max')
        cut=a[a.frame_id.ge(last_frame-3)].groupby(KEY,sort=False)
        first,last=cut.first(),cut.last();n=last.frame_id-first.frame_id
        require((cut.size()==n+1).all() and n.between(0,3).all(),'Gapped release clock')
        sign=np.where(last.play_direction.eq('right'),1.,-1.)
        for axis in 'xy':
            last['v'+axis]=np.where(n>0,(last[axis]-first[axis])*sign/(.1*n.clip(lower=1)),0.)
        parts.append(last.reset_index())
    # The archived cache uses string IDs, sorted before packing requested players first.
    tracks=pd.concat(parts,ignore_index=True);tracks['archive_slot_order']=tracks.nfl_id.astype(str)
    return tracks.sort_values(['play_index','archive_slot_order'],ignore_index=True)


def prepare(ck):
    split=ROOT/'data/cache/leading_reference/split.json'
    roster=pd.DataFrame(json.loads(verified(split,SPLIT).read_bytes())['training']).astype(dict(game_id='int64',play_id='int64'))
    roster['play_index']=np.arange(len(roster));require(len(roster)==12544 and set(roster.week)==set(range(1,17)) and roster.game_id.nunique()==240,'Wrong training roster')
    pre=json.loads(verified(ROOT/'research/phase_decoder/extraction.json',PHASE).read_bytes());rec=json.loads(verified(ROOT/'research/origin_innovation/extraction_manifest.json',ORIGIN).read_bytes())
    require(ck['conditions']['normalization']['contract_sha256']==pre['normalization_sha256']==rec['normalization_sha256'] and CK==pre['checkpoint_sha256']==rec['checkpoint_sha256'],'Mismatched frozen state')
    with np.load(verified(ROOT/'runtime/phase_decoder/training.npz',pre['features_sha256'])) as cache:
        x=torch.from_numpy(cache['features'][:,:256].copy());pi,h=cache['plays'],cache['length']
    tr=anchor_table(roster,rec);require(len(tr)==40981 and np.array_equal(pi,tr.play_index) and np.array_equal(h,tr.num_frames_output) and h.sum()==498849,'Unmatched context and request layout')
    ix=np.repeat(np.arange(len(tr)),h);t=np.arange(len(ix))-np.repeat(np.cumsum(h)-h,h)
    keys=pd.MultiIndex.from_arrays([*(tr[k].to_numpy()[ix] for k in KEY),t+1],names=KEY+['frame_id'])
    require(keys.is_unique,'Repeated requested frame')
    raw=ROOT/'runtime/origin_innovation/extraction'
    def table(name,cols):
        p=raw/('train_'+name+'.parquet');f=pd.read_parquet(verified(p,rec['artifacts'][p.name]),columns=KEY+['frame_id']+cols).set_index(KEY+['frame_id'],verify_integrity=True)
        require(len(keys)==len(f) and (f.index.get_indexer(keys)>=0).all(),'Training label/key mismatch')
        return f.reindex(keys)
    forecast=table('features',['release_x','release_y','pred_x','pred_y']);labels=table('labels',['x','y'])
    release=tr[['x','y']].to_numpy()[ix];sgn=np.where(tr.play_direction.eq('right'),1.,-1.)[ix,None]
    require(np.array_equal(forecast[['release_x','release_y']].to_numpy(),release),'Release anchor mismatch')
    def pack(xy):
        a=np.zeros((len(tr),48,2),np.float64);a[ix,t]=(xy-release)*sgn;require(np.isfinite(a).all(),'Invalid training displacements');return torch.from_numpy(a)
    target=pack(labels[['x','y']].to_numpy());prior=pack(forecast[['pred_x','pred_y']].to_numpy())
    return x,target,prior,torch.from_numpy(tr[['vx','vy']].to_numpy()),torch.from_numpy(h),np.searchsorted(pi,np.arange(12545))


def gradient_stats(source,x,y,prior,v,h,mu,sd):
    departure=[];ratios=[];parity=0.
    for start in range(0,len(x),256):
        ix=slice(start,start+256);mask=torch.arange(48)[None,:]<h[ix,None]
        with torch.no_grad(): pred=packed_mean(source,x[ix],slice(None)).double()*sd+mu
        parity=max(parity,float((pred[mask]-prior[ix][mask]).abs().max()));pred.requires_grad_()
        grad=torch.autograd.grad(bregman(pred,y[ix],mask,v[ix]),pred)[0]
        grad_mse=torch.autograd.grad((pred[mask]-y[ix][mask]).square().mean(),pred)[0]
        den=torch.linalg.vector_norm(grad_mse.flatten(1),dim=1)
        require((den>0).all(),'Zero reference gradient in ratio diagnostic')
        ratio=torch.linalg.vector_norm(grad.flatten(1),dim=1)/den
        anchor=torch.arange(1,49,dtype=torch.float64)[None,:,None]*v[ix,None,:]/10
        dep=((pred.detach()-anchor).masked_fill(~mask[...,None],0.).square().sum((1,2))/(2*h[ix])).sqrt()
        departure.extend(dep.tolist());ratios.extend(ratio.tolist())
    require(parity<2e-4,'Frozen context decoding differs from keyed training champion forecasts')
    dep=np.asarray(departure);r=np.asarray(ratios);records={}
    for group,valid in [('all',np.ones(len(dep),bool)),('over_ten_frames',h.numpy()>10)]:
        records[group]=[]
        for lo,hi in [(0,1),(1,2),(2,4),(4,np.inf)]:
            rr=r[valid&(dep>=lo)&(dep<hi)]
            records[group].append(dict(min_departure_yards=lo,max_departure_yards=hi if np.isfinite(hi) else None,tracks=len(rr),
                                       gradient_ratio_quantiles_10_50_90=np.quantile(rr,[.1,.5,.9]).tolist() if len(rr) else []))
    return dict(training_tracks=len(dep),max_parent_coordinate_difference_yards=parity,statistics=records)


def run(output):
    cpu();verified(HERE/'protocol.md',PROTOCOL);verified(ROOT/'src/nfl_primary_path_scores.py',PRIMITIVE)
    output.mkdir(parents=True,exist_ok=False);start=time.monotonic();check=check_math()
    ck=torch.load(verified(SOURCE,CK),weights_only=True,map_location='cpu');source=ChampionModel().eval().requires_grad_(False);source.load_state_dict(ck['state_dict'],strict=True)
    x,y,prior,v,h,starts=prepare(ck);contract=ck['conditions']['normalization']
    mu,sd=[torch.tensor([contract[key][a] for a in ('dx','dy')],dtype=torch.float64) for key in ('target_mean','target_std')]
    diagnostic=gradient_stats(source,x,y,prior,v,h,mu,sd);write_json(output/'sanity.json',dict(math=check,**diagnostic));prep=time.monotonic()-start
    print('Pre-fit sanity',json.dumps(diagnostic),flush=True);del prior
    fits={}
    for arm in ARMS:
        solver=DecoderFit(source);require(sum(p.numel() for p in solver.params.values())==407362,'Decoder scope')
        begun=time.monotonic();history=[]
        for epoch in (121,122,123):
            order=np.random.default_rng(20261127+epoch).permutation(12544);rows=0;loss_sum=sse=0.
            for ids in order.reshape(-1,64):
                ix=np.concatenate([np.arange(starts[j],starts[j+1]) for j in ids]);mask=torch.arange(48)[None,:]<h[ix,None]
                solver.opt.zero_grad(set_to_none=True);pred=packed_mean(solver.model,x[ix],slice(None)).double()*sd+mu
                error=(pred[mask]-y[ix][mask]).square().mean();loss=error if arm=='mse' else bregman(pred,y[ix],mask,v[ix])
                require(torch.isfinite(loss),'Nonfinite objective');loss.backward();torch.nn.utils.clip_grad_norm_(solver.params.values(),10.,error_if_nonfinite=True);solver.opt.step()
                with torch.no_grad():
                    for k,p in solver.params.items():solver.ema[k].lerp_(p,.01)
                n=int(mask.sum());rows+=n;loss_sum+=float(loss.detach())*n;sse+=float(error.detach())*n
            require(rows==498849,'Incomplete original requests');history.append(dict(pass_number=epoch,rows=rows,updates=196,objective=loss_sum/rows,
                          training_mse_yards2=sse/rows,order_sha256=hashlib.sha256(order.tobytes()).hexdigest()))
            print(f'{arm} pass {epoch}, {rows} rows, {time.monotonic()-begun:.1f}s',flush=True)
        state=solver.final_state();changed=sorted(k for k,p in state.items() if not torch.equal(p,ck['state_dict'][k]));require(changed==sorted(solver.params),'Unexpected changed tensors')
        path=output/(arm+'.pt');torch.save(dict(model='champion',state_dict=state,normalization=contract,protocol_sha256=PROTOCOL,source_sha256=CK,updates=588,arm=arm),path)
        fits[arm]=dict(seconds=time.monotonic()-begun,epochs=history,updates=588,changed_tensors=changed,checkpoint_sha256=sha(path))
    require([r['order_sha256'] for r in fits['mse']['epochs']]==[r['order_sha256'] for r in fits['bregman']['epochs']],'Unmatched training order')
    write_json(output/'fit.json',dict(protocol_sha256=PROTOCOL,primitive_sha256=PRIMITIVE,phase_receipt_sha256=PHASE,origin_manifest_sha256=ORIGIN,
               phase_features_sha256='beed22c52fbb1d7240dfc89028db95c4b35c8323aae71f4dd09ccf25267a1f79',split_sha256=SPLIT,source_sha256=CK,normalization_sha256=contract['contract_sha256'],
               parameters=sum(p.numel() for p in source.parameters()),trainable=407362,training=dict(plays=12544,games=240,rows=498849,tracks=len(x)),
               preprocessing_and_diagnostics_seconds=prep,sanity_sha256=sha(output/'sanity.json'),fit_code_sha256=sha(Path(__file__)),
               dependencies={k:sha(ROOT/k) for k in ('research/defender_control_variate/train.py','research/decoder_adaptation/run.py','src/nfl_champion.py')},
               fits=fits,math_threads=4,seed=0))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=RUNTIME/'fit');run(p.parse_args().output)
