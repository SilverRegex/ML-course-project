"""Learn to distinguish real trajectory assignments while retaining coordinate risk."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT))
from research.member_reliability.experiment import paired_inputs, PREVIOUS
from research.tail_expectation.study import World,KEYS as KEY,sha,check,dump,INPUTS
from research.seed_objective_ensemble import evaluate as agg

PROTOCOL='4aa5280441011fa85995c63feb11cc10c72801f410f033199793980787a2eac1';PAIRS='745e062af20fdd75322b32b0b5e00ffebec0dc15cd4dfba531ca4d819a06746a';MAN='827e5006dcfe18f3bbcf87be9d5400348dc351722a22762c1d5dee22f40364ef';ARMS=('point','assignment')

def read(p):return json.loads(p.read_bytes())


def data(split):
    w=World(split);ids,ix,st,h,i,g,_,_,ident=paired_inputs(ROOT/'runtime/member_reliability',split);check(np.array_equal(ix,w.track) and np.array_equal(w.keys,ids.iloc[st][KEY[:3]]) and np.array_equal(h,w.h),'Integrated parent layout mismatch');return w,ids,i,g,ident


def pairing(w):
    p=ROOT/'research/vicinal_trajectories/pairs.parquet';check(sha(p)==PAIRS,'Wrong real pair list');f=pd.read_parquet(p);index=pd.MultiIndex.from_arrays(w.keys.T,names=KEY[:3]);idx=[]
    for n in ('anchor','donor'):
        k=pd.MultiIndex.from_arrays([f[n+'_'+c] for c in KEY[:3]],names=KEY[:3]);v=index.get_indexer(k);check(np.all(v>=0) and np.array_equal(w.h[v],f[n+'_horizon']) and np.array_equal(w.defender[v],f[n+'_player_role']=='Defensive Coverage'),'Pair identity/role/horizon mismatch');idx.append(v)
    a,b=idx;check(len(a)==16631 and len(np.unique([*a,*b]))==2*len(a) and np.all(w.keys[a,0]!=w.keys[b,0]),'Pairing is not disjoint and cross-game');donor=np.arange(len(w.keys));donor[a]=b;donor[b]=a;return donor


def blocks(donor,epoch):
    pairs=[(i,j) if i<j else (i,) for i,j in enumerate(donor) if i<=j];order=np.random.default_rng(20261128+epoch).permutation(len(pairs));batch=[]
    for j in order:
        z=pairs[j]
        if len(batch)+len(z)>256:yield np.array(batch);batch=[]
        batch.extend(z)
    if batch:yield np.array(batch)


class Head(torch.nn.Module):
    def __init__(self,mu,sd):
        super().__init__();self.register_buffer('mu',mu);self.register_buffer('sd',sd);self.first=torch.nn.Linear(len(mu),64);self.out=torch.nn.Linear(64,6);torch.nn.init.zeros_(self.out.weight);torch.nn.init.zeros_(self.out.bias)

    def forward(self,x,h):
        coef=2*self.out(F.silu(self.first((x-self.mu)/self.sd))).tanh().view(-1,3,2);t=torch.arange(1,49,dtype=x.dtype);u=(t/h[:,None]).clamp(max=1);phi=torch.stack(((1-u)**2,2*u*(1-u),u*u),dim=-1);return (phi@coef)*(.1*t[None,:,None])


def contrast(pred,target,horizon,a,b,temp=.25):
    if not len(a):return pred.new_zeros(()),0,0
    h=horizon[a];check(torch.equal(h,horizon[b]),'Contrasted different horizons');mask=torch.arange(pred.shape[1])[None,:]<h[:,None]
    # W−C = mean_over_frames_and_axes((prediction_a-prediction_b)*(target_a-target_b)).
    diffs=(pred[a]-pred[b])*(target[a]-target[b]);diff=diffs.masked_fill(~mask[...,None],0).sum((1,2))/(2*h)
    n=2*h;weighted=(F.softplus(-diff/temp)*n).sum()/horizon.sum()
    return weighted,int((diff.detach()>0).sum()),int(n.sum())


def fit(run):
    w,ids,base,_,shards=data('training');pair=pairing(w);mp=ROOT/'runtime/origin_innovation/extraction/manifest.json';check(sha(mp)==MAN,'Unverified anchor/label files');art=read(mp)['artifacts'];src=mp.parent/'train_features.parquet';lab=mp.parent/'train_labels.parquet';check(sha(src)==art[src.name] and sha(lab)==art[lab.name],'Changed raw anchors or training truth');idx=pd.MultiIndex.from_frame(ids);f=pd.read_parquet(src,columns=KEY+['release_x','release_y']).set_index(KEY,verify_integrity=True).loc[idx];truth=pd.read_parquet(lab,columns=KEY+['x','y']).set_index(KEY,verify_integrity=True).loc[idx];anchor=f.to_numpy();check(np.array_equal(anchor,anchor[w.row_starts[:-1]][w.track]),'Release position changes within track');sign=w.sign[w.track,None]
    unpack=lambda v:torch.zeros(len(w.keys),48,2,dtype=torch.float64).index_put_((torch.from_numpy(w.track),torch.from_numpy(w.t-1)),torch.from_numpy(v))
    p=unpack((base-anchor)*sign);y=unpack((truth.to_numpy()-anchor)*sign);check(np.abs((truth.to_numpy()-base)*sign-w.target.numpy()).max()<2e-5,'Archived parent/truth residual mismatch');h=torch.from_numpy(w.h);mu=w.x.double().mean(0).float();sd=w.x.double().std(0,correction=0).clamp_min(.001).float();stats={};run.mkdir(parents=True,exist_ok=False)
    for arm in ARMS:
        torch.manual_seed(37);head=Head(mu,sd);opt=torch.optim.AdamW(head.parameters(),lr=.0005,weight_decay=.0001);history=[];order=hashlib.sha256();steps=0
        for ep in range(6):
            seen=np.zeros(len(pair),int);rows=matched=wins=npairs=0;ss=0.
            for ix in blocks(pair,ep):
                n=h[ix];mask=torch.arange(48)[None,:]<n[:,None];pt=p[ix]+head(w.x[ix],n).double();gt=y[ix];order.update(np.asarray([len(ix),*ix],dtype='<i8').tobytes());seen[ix]+=1;loc={j:k for k,j in enumerate(ix)};a=np.nonzero(ix<pair[ix])[0];b=np.array([loc[pair[ix[j]]] for j in a],dtype=int);c,wins_now,used=contrast(pt,gt,n,a,b);loss0=(pt[mask]-gt[mask]).square().mean();loss=loss0+c*(.25*.25 if arm=='assignment' else 0.);check(loss.isfinite(),'Nonfinite objective');opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),10.,error_if_nonfinite=True);opt.step();steps+=1;count=int(mask.sum());rows+=count;matched+=used;wins+=wins_now;npairs+=len(a);ss+=loss0.detach().item()*count
            check(np.all(seen==1) and (rows,matched,npairs)==(498849,382396,16631),'Incomplete training exposure');history.append(dict(rows=rows,matched=matched,pairs=npairs,updates=steps,pre_update_correct_assignments=wins,mse_yards2=ss/rows));print(arm,ep+1,'/6 passes, updates',steps,flush=True)
        path=run/(arm+'.pt');torch.save(dict(state=head.state_dict(),arm=arm,protocol=PROTOCOL),path);stats[arm]=dict(sha256=sha(path),parameters=sum(p.numel() for p in head.parameters()),order=order.hexdigest(),steps=steps,epochs=history)
    check(all(stats['point'][k]==stats['assignment'][k] for k in ('order','steps','parameters')),'Unmatched correction fits');dump(run/'fit.json',dict(protocol=PROTOCOL,code=sha(Path(__file__)),pairs=PAIRS,integrated=INPUTS['training'],shards=shards,states=stats,anchor_table=art[src.name],truth_table=art[lab.name]))


@torch.inference_mode()
def forecast(run):
    rec=read(run/'fit.json');check((rec['protocol'],rec['code'])==(PROTOCOL,sha(Path(__file__))),'Changed study');w,f,base,_,shards=data('validation');f=f.copy();f[['original_x','original_y']]=base;h=torch.from_numpy(w.h);mask=torch.arange(48)[None,:]<h[:,None]
    for arm in ARMS:
        path=run/(arm+'.pt');check(sha(path)==rec['states'][arm]['sha256'],'Wrong final state');ck=torch.load(path,map_location='cpu',weights_only=True);check(ck['arm']==arm and ck['protocol']==PROTOCOL,'Incorrect fit binding');head=Head(torch.zeros(292),torch.ones(292)).eval();head.load_state_dict(ck['state']);res=head(w.x,h).double()[mask].numpy();f[[arm+'_x',arm+'_y']]=base+w.sign[w.track,None]*res
    f=f.sort_values(KEY,ignore_index=True);check(len(f)==62758 and not f.duplicated(KEY).any() and np.isfinite(f.to_numpy()).all(),'Incomplete or invalid forecasts');path=run/'points.parquet';check(not path.exists(),'Existing release');f.to_parquet(path,index=False);dump(run/'seal.json',dict(points=sha(path),shards=shards,fit=sha(run/'fit.json')))


def score(run,out):
    seal=read(run/'seal.json');p=run/'points.parquet';q=ROOT/'runtime/objective_transport/forecasts.parquet';check(sha(p)==seal['points'] and sha(run/'fit.json')==seal['fit'] and sha(q)==PREVIOUS,'Sealed source changed');s=agg.seed;f=pd.read_parquet(p);r=pd.read_parquet(q);truth,raw=s.read_truth(json.loads(s.checked_bytes(s.SNAPSHOT,s.SNAPSHOT_HASH)));check(f[KEY].equals(r[KEY]) and f[KEY].equals(truth[KEY]) and f.game_id.nunique()==32 and len(f[KEY[:2]].drop_duplicates())==1559,'Raw roster mismatch');y=truth[['x','y']].to_numpy();points={a:s.xy(f,a) for a in ('original',*ARMS)};delta=np.max(abs(points['original']-s.xy(r,'integrated')));g=s.xy(r,'gaussian');points.update({'blend_'+a:(v+g)/2 for a,v in list(points.items())});e={a:s.squared_errors(v-y) for a,v in points.items()};check(delta<=2e-4 and abs(s.pooled_rmse(e['blend_original'])-.4706903013433474)<2e-6,'Unmodified pair did not reproduce');stats={};tables=[]
    for name,m in dict(all=np.ones(len(f),bool),week17=truth.week.eq(17),week18=truth.week.eq(18),receivers=truth.player_role.eq('Targeted Receiver'),late_defenders=truth.player_role.eq('Defensive Coverage')&f.frame_id.gt(10)).items():
        ids=f.game_id[m];ss=pd.DataFrame(dict(game=ids.to_numpy(),rows=1,**{a:v[m] for a,v in e.items()})).groupby('game').sum();tables.append(ss.reset_index().assign(scope=name));stats[name]=dict(rows=int(m.sum()),rmse={a:s.pooled_rmse(v[m]) for a,v in e.items()},gains={a+'_vs_'+b:dict(**s.paired_game_bootstrap(e[a][m],e[b][m],ids,2000,0),wins=int((ss[a]<ss[b]).sum())) for prefix in ('','blend_') for a in [prefix+'assignment'] for b in [prefix+'point',prefix+'original']})
    out.mkdir(parents=True,exist_ok=False);pd.concat(tables).to_csv(out/'games.csv',index=False,float_format='%.17g');allg=stats['all']['gains'];dump(out/'result.json',dict(fit=read(run/'fit.json'),seal=seal,raw=raw,baseline_max_coordinate_delta=delta,scopes=stats,game_sums=sha(out/'games.csv'),meets_target=stats['all']['rmse']['blend_assignment']<=.45,promote=allg['blend_assignment_vs_blend_original']['improvement_yards']>=.005 and allg['blend_assignment_vs_blend_point']['ci95_low_yards']>0));print(json.dumps(stats['all'],indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',choices=['fit','forecast','score']);ap.add_argument('run',type=Path);ap.add_argument('--output',type=Path);a=ap.parse_args();check(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and len(os.sched_getaffinity(0))<=4 and sha(HERE/'protocol.md')==PROTOCOL,'Require frozen CPU experiment');torch.set_num_threads(len(os.sched_getaffinity(0)));torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    if a.action=='score':score(a.run,a.output)
    elif a.action=='fit':fit(a.run)
    else:forecast(a.run)
