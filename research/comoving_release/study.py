"""Compare identical continuations with field and co-moving decoder representations."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT))
from research.comoving_release.chart import chart,drift
from research.context_suffix import run as common
from research.role_corridor_energy import release_data as rd
from research.seed_objective_ensemble import evaluate as agg

KEY=rd.KEYS; ARMS=('field','moving');PROTO='d4b3891ed1a0cd25460a76a5e5e152b8fe90a5508b309e7ca137d8da46c100f4'
REF='a295a3b87514472cefb42855a58a21281d817b34a15865930f0cc1bf23731f60'
check=rd.require;sha=rd.sha;dump=rd.write_json

def read(path):return json.loads(path.read_bytes())

def pins():
    frozen={'research/context_suffix/run.py':'d545953729d0afd200faf3c420c84ed8980539041c285d7045cff8bef5fb7c0e','research/role_corridor_energy/release_data.py':'ab759d1aed4ee4533a2af983032c34e7fb84346fc043fa65e79152a8945ff8d1','research/role_corridor_serving/predictor.py':'645c1fca0e13cb9851623432c76f6fad38e940e1fd44b3874ddddc81740203c5'}
    check(sha(HERE/'protocol.md')==PROTO and all(sha(ROOT/k)==v for k,v in frozen.items()),'Frozen upstream source changed')
    return dict(**frozen,chart=sha(HERE/'chart.py'),study=sha(Path(__file__)),checkpoint=common.GAUSSIAN_SHA,protocol=PROTO)


def batched(raw, roster):
    batch=[]
    for scene in rd.observed_plays(raw,roster):
        batch.append(scene)
        if len(batch)==64:yield batch;batch=[]
    if batch:yield batch


@torch.no_grad()
def representations(source,norm,scenes,verify=False):
    plays=[s[-1] for s in scenes];u=np.stack([drift(p) for p in plays]);views=(plays,[chart(p,v) for p,v in zip(plays,u,strict=True)])
    x={};base={};parity={}
    for name,items in zip(ARMS,views,strict=True):
        b=common.stacked(items,norm,[0]*len(scenes));z=common.frozen_features(source,b); choose=b['requested_player_mask']; active=b['player_mask'];pred=common.predict_packed(source,z,active,choose)
        if verify:
            parity[name]=float((source(b)['mean'][choose]-pred).abs().max());check(parity[name]<2e-5,'Packed head differs from source')
        x[name]=z;dense=pred.new_zeros((*choose.shape,*pred.shape[1:]));dense[choose]=pred;base[name]=dense
    return x,base,active,choose,u,parity


@torch.no_grad()
def prepare(source,norm):
    f,raw_ids=rd.roster('training');n=len(f);shape=(n,22);x={a:torch.empty(*shape,256) for a in ARMS};base={a:torch.empty(*shape,48,2) for a in ARMS};active=torch.zeros(shape,dtype=torch.bool);requested=torch.zeros_like(active);h=torch.zeros(n,dtype=torch.long);y=torch.zeros(*shape,48,2);i=0;raw_hashes={};speeds=[];parity=None;group_order=[]
    for w,grp in f.groupby('week'):
        obs=rd.raw_table('input',w,grp,raw_ids);truth=rd.raw_table('output',w,grp,raw_ids).sort_values(KEY,ignore_index=True)
        iy=truth.groupby(KEY[:2],sort=False).indices;players=truth.nfl_id.to_numpy();frames=truth.frame_id.to_numpy();true_xy=truth[['x','y']].to_numpy()
        for group in batched(obs,grp):
            z,b,av,rq,u,p=representations(source,norm,group,i==0);d=slice(i,i+len(group));active[d]=av;requested[d]=rq
            if i==0:parity=p
            for a in ARMS:x[a][d]=z[a];base[a][d]=b[a]
            for j,(g,k,play) in enumerate(group):
                nt,t=play.targets,play.horizon;rows=iy[g,k];sg=-1 if play.left else 1;h[i+j]=t
                check(np.array_equal(players[rows],np.repeat(play.ids[:nt],t)) and np.array_equal(frames[rows],np.tile(np.arange(1,t+1),nt)),'Misaligned training motion')
                y[i+j,:nt,:t]=torch.from_numpy(sg*(true_xy[rows].reshape(nt,t,2)-play.release[:nt,None]));group_order.append((int(g),int(k)))
            speeds.extend(np.linalg.norm(u,axis=-1));i+=len(group)
        for which in ('input','output'):
            key=f'data/raw/train/{which}_2023_w{w:02}.csv';raw_hashes[key]=raw_ids[key]
        print('Prepared',w,'of 16 weeks;',i,'plays',flush=True)
    check(i==n==12544 and len(set(group_order))==12544 and int((requested.sum(1)*h).sum())==498849 and f.game_id.nunique()==240,'Training roster differs')
    check(group_order==list(f.sort_values('week',kind='stable')[KEY[:2]].itertuples(index=False,name=None)),'Batch order does not match weekly roster')
    return (x,base,active,requested,h,y),dict(plays=i,rows=498849,games=240,order_sha256=hashlib.sha256(np.asarray(group_order,'<i8').tobytes()).hexdigest(),mean_drift_yards_per_second=float(np.mean(speeds)),max_drift_yards_per_second=float(max(speeds)),packed_max_error=parity,raw=raw_hashes)


def train(arm,source,norm,data,run):
    x,base,active,req,h,y=data; model=copy.deepcopy(source).eval().requires_grad_(False);att=model.encoder.layers[-1];branches=(model.pred_sequence_layer,model.head.model,model.head.head_mu)
    for b in (att,*branches):b.requires_grad_(True)
    params={k:p for k,p in model.named_parameters() if p.requires_grad};ema={k:p.detach().clone() for k,p in params.items()}
    optimizer=torch.optim.AdamW([{'params':att.parameters(),'lr':.00002},{'params':[p for m in branches for p in m.parameters()],'lr':.00005}],weight_decay=.0001)
    mu,sd=common.physical(norm);frame=torch.arange(48);records=[];steps=0
    for epoch in range(2):
        order=np.random.default_rng(20261128+epoch).permutation(len(h));rows=0;sse=0.
        for ix in order.reshape(-1,64):
            choose=req[ix];valid=frame<h[ix,None].expand(-1,22)[choose][:,None];pred=common.predict_packed(model,x[arm][ix],active[ix],choose)
            correction=pred-base[arm][ix][choose]; point=(base['field'][ix][choose]+correction)*sd+mu
            if steps==0:check(float(correction.detach().abs().max())<2e-5,'Arms do not start from the field prediction')
            loss=(point[valid]-y[ix][choose][valid]).square().mean();check(torch.isfinite(loss),'Nonfinite loss');optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(params.values(),10.,error_if_nonfinite=True);optimizer.step()
            with torch.no_grad():
                for k,w in params.items():ema[k].lerp_(w,.01)
            count=int(valid.sum());rows+=count;sse+=float(loss.detach())*count;steps+=1
            if steps%98==0:print(arm,steps,'/392 updates',flush=True)
        check(rows==498849,'Incomplete exposure');records.append(dict(rows=rows,mse_yards2=sse/rows,order_sha256=hashlib.sha256(order.tobytes()).hexdigest()))
    check(steps==392 and sum(p.numel() for p in params.values())==1460290,'Unexpected optimization budget');path=run/(arm+'.pt');torch.save(dict(arm=arm,updated=ema,protocol=PROTO,source=common.GAUSSIAN_SHA),path)
    return dict(sha256=sha(path),epochs=records,updates=steps,parameters=sum(p.numel() for p in params.values()),keys=sorted(params))


def fit(run):
    identities=pins();run.mkdir(parents=True,exist_ok=False);source,norm=common.gaussian();start=time.monotonic();d,manifest=prepare(source,norm);fits={a:train(a,source,norm,d,run) for a in ARMS};check(fits['field']['keys']==fits['moving']['keys'] and [e['order_sha256'] for e in fits['field']['epochs']]==[e['order_sha256'] for e in fits['moving']['epochs']],'Arms differ in training schedule');dump(run/'fit.json',dict(pins=identities,training=manifest,fits=fits,seconds=time.monotonic()-start,torch=str(torch.__version__),threads=torch.get_num_threads(),numpy=np.__version__))


@torch.inference_mode()
def predict(run):
    rec=read(run/'fit.json');check(rec['pins']==pins(),'Changed training sources');source,norm=common.gaussian();models={};mu=np.array([norm['target_mean'][c] for c in ('dx','dy')]);sd=np.array([norm['target_std'][c] for c in ('dx','dy')]);rows=[]
    for a in ARMS:
        path=run/(a+'.pt');ck=rd.serving.load_pinned(path,rec['fits'][a]['sha256']);check(ck['protocol']==PROTO and ck['source']==common.GAUSSIAN_SHA and ck['arm']==a and sorted(ck['updated'])==rec['fits'][a]['keys'],'Wrong weights');model=copy.deepcopy(source);s=model.state_dict();s.update(ck['updated']);model.load_state_dict(s,strict=True);models[a]=model
    roster,files=rd.roster('validation')
    for w,group in roster.groupby('week'):
        obs=rd.raw_table('input',w,group,files)
        for scenes in batched(obs,group):
            z,b,act,req,u,_=representations(source,norm,scenes);base=b['field'][req].double().numpy()*sd+mu;alternate=b['moving'][req].double().numpy()*sd+mu;means={'original':base}
            for a in ARMS:means[a]=base+(common.predict_packed(models[a],z[a],act,req).double().numpy()-b[a][req].double().numpy())*sd
            start=0
            for j,(g,k,p) in enumerate(scenes):
                n,t=p.targets,p.horizon;ix=slice(start,start+n);sign=-1 if p.left else 1;origin=p.release[:n,None];clock=.1*np.arange(1,t+1);row=dict(game_id=g,play_id=k,nfl_id=np.repeat(p.ids[:n],t),frame_id=np.tile(np.arange(1,t+1),n),week=w)
                d={a:v[ix,:t] for a,v in means.items()};d['unanchored']=alternate[ix,:t]+clock[:,None]*u[j]
                for a,v in d.items():row[a+'_x'],row[a+'_y']=(origin+sign*v).reshape(-1,2).T
                rows.append(pd.DataFrame(row));start+=n
            check(start==len(base),'Dropped requested track')
    f=pd.concat(rows).sort_values(KEY,ignore_index=True);check(len(f)==62758 and not f.duplicated(KEY).any() and np.isfinite(f.to_numpy()).all(),'Invalid coordinates');p=run/'members.parquet';check(not p.exists(),'Existing seal');f.to_parquet(p,index=False);dump(run/'seal.json',dict(fit=sha(run/'fit.json'),forecast=sha(p),protocol=PROTO))


def score(run,out):
    rec=read(run/'seal.json');check(rec['fit']==sha(run/'fit.json') and rec['forecast']==sha(run/'members.parquet') and rec['protocol']==PROTO and read(run/'fit.json')['pins']==pins(),'Changed sealed result');s=agg.seed;f=pd.read_parquet(run/'members.parquet');p=ROOT/'runtime/objective_transport/forecasts.parquet';check(sha(p)==REF,'Changed reference');r=pd.read_parquet(p);truth,raw=s.read_truth(json.loads(s.checked_bytes(s.SNAPSHOT,s.SNAPSHOT_HASH)));cols=KEY+['week'];check(f[cols].equals(r[cols]) and f[cols].equals(truth[cols]) and not f.duplicated(KEY).any() and f.game_id.nunique()==32 and len(f[KEY[:2]].drop_duplicates())==1559,'Wrong raw universe');y=truth[['x','y']].to_numpy();points={k:s.xy(f,k) for k in ('original','field','moving','unanchored')};points.update({'blend_'+k:(v+s.xy(r,'integrated'))/2 for k,v in list(points.items())});delta=float(np.abs(points['original']-s.xy(r,'gaussian')).max());check(delta<=.0002 and abs(np.sqrt(np.square(points['blend_original']-y).mean())-.4706903013433474)<=2e-6,'Baseline parity failed');errors={a:s.squared_errors(v-y) for a,v in points.items()};results={};parts=[]
    for label,m in dict(all=np.ones(len(y),bool),week17=f.week==17,week18=f.week==18,late_defenders=(truth.player_role=='Defensive Coverage')&(f.frame_id>10)).items():
        g=f.game_id[m];gs=pd.DataFrame(dict(game_id=g.to_numpy(),rows=1,**{a:e[m] for a,e in errors.items()})).groupby('game_id').sum();parts.append(gs.reset_index().assign(scope=label));pairs={}
        for prefix in ('','blend_'):
            for b in ('field','original'):
                a=prefix+'moving';k=prefix+b;pairs[a+'_vs_'+k]=dict(**s.paired_game_bootstrap(errors[a][m],errors[k][m],g,2000,0),games_won=int((gs[a]<gs[k]).sum()))
        results[label]=dict(rows=int(m.sum()),rmse={a:s.pooled_rmse(e[m]) for a,e in errors.items()},pairs=pairs)
    out.mkdir(parents=True,exist_ok=False);pd.concat(parts).to_csv(out/'games.csv',index=False,float_format='%.17g');d=results['all'];dump(out/'result.json',dict(seal=rec,fit=read(run/'fit.json'),baseline_max_abs=delta,scopes=results,raw=raw,game_sums=sha(out/'games.csv'),target_met=d['rmse']['blend_moving']<=.45,promote=d['pairs']['blend_moving_vs_blend_field']['ci95_low_yards']>0 and d['pairs']['blend_moving_vs_blend_original']['improvement_yards']>=.005));print(json.dumps(d,indent=2))


if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__);arg.add_argument('phase',choices=['fit','predict','score']);arg.add_argument('run',type=Path);arg.add_argument('--output',type=Path);a=arg.parse_args();check(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and len(os.sched_getaffinity(0))<=8,'CPU only');torch.set_num_threads(len(os.sched_getaffinity(0)));torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    if a.phase=='fit':fit(a.run)
    elif a.phase=='predict':predict(a.run)
    else:score(a.run,a.output)
