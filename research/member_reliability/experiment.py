"""Fit a track-level reliability gate without development outcomes; score its sealed forecasts."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT))
from research.context_suffix.run import gaussian, stacked
from research.role_corridor_energy import release_data as rd
from research.tail_expectation.study import INPUTS,KEYS,sha,dump,check
from research.objective_transport.gateway import GAUSSIAN_SHA
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'research/crossfit_champion')]
from analyze_leading import squared_errors,pooled_rmse,paired_game_bootstrap
import folds

PROTO='fc23e499e32416cc08a19ea6de3bae5f49b32dc6fcb7855461dc48ac3a8a3ffd'
TRAIN_MEAN='d0e8265364e3c3173d47e42eb3b2b8857f046f6ff42dfcf31b72144f99ddb126'
PREVIOUS='a295a3b87514472cefb42855a58a21281d817b34a15865930f0cc1bf23731f60'
ARMS={'constant':0,'context':6,'uncertainty':12}


@torch.inference_mode()
def extract(root,shard):
    check(0<=shard<6,'Expected shard 0 through 5'); model,norm=gaussian(); split='training' if shard<4 else 'validation';roster,files=rd.roster(split)
    weeks=list(range(1+4*shard,5+4*shard)) if shard<4 else [17+shard-4];table=[];check(not (root/f'shard_{shard}').exists(),'Existing shard')
    mu=np.array([norm['target_mean'][k] for k in ('dx','dy')]);scale=np.array([norm['target_std'][k] for k in ('dx','dy')]);inputs={}
    for w in weeks:
        group=roster[roster.week==w];raw=rd.raw_table('input',w,group,files);inputs[w]=files[f'data/raw/train/input_2023_w{w:02}.csv'];batch=[]
        def emit():
            plays=[v[2] for v in batch];outputs=model(stacked(plays,norm,[0]*len(plays)));m=outputs['mean'].numpy().astype(float);var=(torch.nn.functional.softplus(outputs['raw_variance'].float())+.001).numpy().astype(float)*scale**2
            for j,(game,play,p) in enumerate(batch):
                h=p.horizon;n=p.targets;xy=p.release[:n,None,:]+(-1 if p.left else 1)*(m[j,:n,:h]*scale+mu)
                sig=np.sqrt(var[j,:n,[min(h,10)-1,h-1],:].mean(-1)).T
                table.append(pd.DataFrame(dict(game_id=game,play_id=play,nfl_id=np.repeat(p.ids[:n],h),frame_id=np.tile(np.arange(1,h+1),n),week=w,gx=xy[:,:,0].ravel(),gy=xy[:,:,1].ravel(),gs1=np.repeat(sig[:,0],h),gsH=np.repeat(sig[:,1],h))))
            batch.clear()
        for item in rd.observed_plays(raw,group):
            batch.append(item)
            if len(batch)==64:emit()
        if batch:emit()
        print('sealed input week',w, 'plays',len(group),flush=True)
    t=pd.concat(table).sort_values(KEYS,ignore_index=True);check(not t.duplicated(KEYS).any() and np.isfinite(t.to_numpy()).all() and (t[['gs1','gsH']]>0).all().all(),'Invalid forecasts')
    out=root/f'shard_{shard}';out.mkdir(parents=True,exist_ok=False);p=out/'gaussian.parquet';t.to_parquet(p,index=False)
    dump(out/'receipt.json',dict(weeks=weeks,rows=len(t),plays=t.groupby(KEYS[:2]).ngroups,source=sha(Path(__file__)),protocol=PROTO,weight_sha256=GAUSSIAN_SHA,raw_input_sha256=inputs,table_sha256=sha(p)))


def gatefit(features,V,U,train,width):
    x=features[train,:width];mu=x.mean(0);sd=x.std(0).clip(.001);X=np.column_stack((np.ones(len(x)),(x-mu)/sd));v=V[train]
    check(np.isfinite(X).all() and v.sum()>0,'Singular fusion population');normal=X.T@(X*v[:,None]);normal.flat[::len(normal)+1]+=.20*v.sum()
    return dict(mu=mu.tolist(),sd=sd.tolist(),b=np.linalg.solve(normal,X.T@U[train]).tolist())


def weight(record,x):
    b=np.asarray(record['b']);return np.clip(.5+b[0]+((x[:,:len(b)-1]-np.array(record['mu']))/np.array(record['sd']))@b[1:],0,1)


def paired_inputs(root,split):
    training=split=='training';p=ROOT/'runtime/late_defender_specialist'/(split+'.npz');check(sha(p)==INPUTS[split],'Integrated observations changed')
    with np.load(p,allow_pickle=False) as data:
        keys,h,role,x=[data[k] for k in ('keys','h','defender','x')];
        if not training:i=data['xy']
    if training:
        p=ROOT/'runtime/route_timing/training_parent.npy';check(sha(p)==TRAIN_MEAN,'Integrated training forecasts changed');i=np.load(p,allow_pickle=False)
    idx=np.repeat(np.arange(len(h)),h);starts=np.r_[0,h.cumsum()[:-1]];step=1+np.arange(len(idx))-starts[idx];ids=pd.DataFrame(keys[idx],columns=KEYS[:3]).assign(frame_id=step)
    tables=[];receipts={}
    for k in (range(4) if training else range(4,6)):
        d=root/f'shard_{k}';s=json.loads((d/'receipt.json').read_bytes());check(s['protocol']==PROTO and s['source']==sha(Path(__file__)) and s['table_sha256']==sha(d/'gaussian.parquet') and s['weight_sha256']==GAUSSIAN_SHA,'Changed Gaussian shard');tables.append(pd.read_parquet(d/'gaussian.parquet'));receipts[k]=sha(d/'receipt.json')
    table=pd.concat(tables,ignore_index=True).set_index(KEYS,verify_integrity=True);ix=pd.MultiIndex.from_frame(ids);check(ix.is_unique and len(ix)==len(table)==(498849 if training else 62758) and ix.isin(table.index).all(),'Wrong track/frame universe');table=table.loc[ix]
    g=table[['gx','gy']].to_numpy();d=g-i;v=np.add.reduceat(np.square(d).sum(1),starts);end=starts+h-1
    check(x.shape==(len(h),292) and np.array_equal(x[:,283].astype(bool),~role),'Unexpected integrated feature layout');a=np.log(np.sqrt(np.mean(np.square(x[:,279:283].astype(float).reshape(-1,2,2)*2),axis=-1)).clip(.03));b=np.log(table[['gs1','gsH']].to_numpy()[starts].clip(.03));features=np.column_stack((role,np.log(h),np.linalg.norm(x[:,284:286].astype(float)*5,axis=1),np.log1p(np.linalg.norm(x[:,286:288].astype(float)*10,axis=1)),np.log1p(np.sqrt(v/(2*h))),np.log1p(np.sqrt(np.square(d[end]).mean(1))),a,b,a-b))
    check(np.isfinite(features).all() and features.shape==(len(h),12),'Invalid fusion covariates');return ids,idx,starts,h,i,g,v,features,receipts


def fit(root):
    ids,idx,starts,h,i,g,v,X,receipts=paired_inputs(root,'training');manifest,train=folds.inputs();truth=folds.raw_rows(train,manifest,folds.RAW,coordinates=True).set_index(KEYS,verify_integrity=True);y=truth.loc[pd.MultiIndex.from_frame(ids),['x','y']].to_numpy()
    d=g-i;m=(i+g)/2;u=np.add.reduceat((d*(y-m)).sum(1),starts);groups=ids.game_id.to_numpy()[starts];splitpath=ROOT/'research/proxy_targets/training_game_screen.json';check(sha(splitpath)=='98241cec96b2682331b1e08642dd6774e43dc30ef57987145dd2dc1afa6d4eb0','Changed gate folds');held=json.loads(splitpath.read_bytes())['folds']
    check(len(held)==5 and all(len(z)==48 for z in held) and sorted(sum(held,[]))==np.unique(groups).tolist(),'Invalid game partition');case={};allcoef={};coverage=np.zeros(len(groups));oof={a:np.empty(len(groups)) for a in ARMS}
    for games in held:
        test=np.isin(groups,games);coverage[test]+=1
        for a,n in ARMS.items():oof[a][test]=weight(gatefit(X,v,u,~test,n),X[test]);
    check(np.all(coverage==1),'Wrong cross-fit exposure');case['midpoint']=pooled_rmse(squared_errors(m-y))
    for a,n in ARMS.items():
        case[a]=pooled_rmse(squared_errors(i+d*oof[a][idx,None]-y));allcoef[a]=gatefit(X,v,u,np.ones(len(groups),bool),n)
    dump(root/'fit.json',dict(protocol=PROTO,source=sha(Path(__file__)),training_shards=receipts,training_integrated=TRAIN_MEAN,rows=len(y),tracks=len(h),games=len(np.unique(groups)),oof_scores_conditional_on_in_sample_backbones=case,coefficients=allcoef));print(case,flush=True)


def seal(root):
    rec=json.loads((root/'fit.json').read_bytes());check(rec['source']==sha(Path(__file__)) and rec['protocol']==PROTO,'Fit mismatch');ids,idx,starts,h,i,g,v,X,receipts=paired_inputs(root,'validation');out=ids.copy()
    prior=ROOT/'runtime/objective_transport/forecasts.parquet';check(sha(prior)==PREVIOUS,'Wrong verified baseline');baseline=pd.read_parquet(prior,columns=KEYS+['integrated_x','integrated_y','gaussian_x','gaussian_y']).set_index(KEYS).loc[pd.MultiIndex.from_frame(ids)]
    for n,p in [('integrated',i),('gaussian',g)]:check(abs(p-baseline[[n+'_x',n+'_y']].to_numpy()).max()<.0002,'Member parity failed: '+n)
    d=g-i;out[['midpoint_x','midpoint_y']]=(i+g)*.5;out[['integrated_x','integrated_y']]=i;out[['gaussian_x','gaussian_y']]=g;summary={}
    for a in ARMS:
        w=weight(rec['coefficients'][a],X);out[[a+'_x',a+'_y']]=i+d*w[idx,None];summary[a]=dict(mean=float(w.mean()),min=float(w.min()),max=float(w.max()),clipped_tracks=int(((w==0)|(w==1)).sum()))
    path=root/'forecasts.parquet';check(not path.exists(),'Refusing to overwrite forecasts');out.sort_values(KEYS,ignore_index=True).to_parquet(path,index=False);dump(root/'seal.json',dict(protocol=PROTO,fit_sha256=sha(root/'fit.json'),forecasts_sha256=sha(path),validation_shards=receipts,weights=summary))


def minimum(y,i,g,group):
    """Squared distance to a line segment in the concatenated coordinate space of each group."""
    d=g-i;z=y-i;v=np.bincount(group,weights=np.square(d).sum(1));u=np.bincount(group,weights=(d*z).sum(1));w=np.divide(u,v,out=np.full_like(u,.5),where=v>0).clip(0.,1.);grad=v*w-u
    check(np.max(np.maximum(grad*w, -grad*(1-w)))<1e-8,'Hindsight solution violates convex first-order optimality')
    return pooled_rmse(squared_errors(i+d*w[group,None]-y))


def score(root,dest):
    from research.role_priority.diagnostics_routing import read_truth,checked_bytes,SNAPSHOT,SNAPSHOT_HASH
    sealrec=json.loads((root/'seal.json').read_bytes());rec=json.loads((root/'fit.json').read_bytes());p=root/'forecasts.parquet'
    check(sealrec['fit_sha256']==sha(root/'fit.json') and sealrec['forecasts_sha256']==sha(p) and rec['source']==sha(Path(__file__)) and sealrec['protocol']==rec['protocol']==PROTO,'Changed seal')
    f=pd.read_parquet(p);t,raw=read_truth(json.loads(checked_bytes(SNAPSHOT,SNAPSHOT_HASH)));check(t[KEYS].equals(f[KEYS]) and len(t)==62758,'Wrong raw evaluation set');y=t[['x','y']].to_numpy();pts={n:f[[n+'_x',n+'_y']].to_numpy() for n in ['midpoint','integrated','gaussian',*ARMS]};e={n:squared_errors(z-y) for n,z in pts.items()};result={};tables=[]
    for name,mask in dict(all=np.ones(len(t),bool),week17=t.week.eq(17),week18=t.week.eq(18),receivers=t.player_role.eq('Targeted Receiver'),late_defenders=t.player_role.eq('Defensive Coverage')&t.frame_id.gt(10)).items():
        games=t.game_id[mask];q=pd.DataFrame(dict(game_id=games,rows=1,**{n:z[mask] for n,z in e.items()})).groupby('game_id').sum();tables.append(q.reset_index().assign(scope=name));result[name]=dict(rows=int(mask.sum()),yards={n:pooled_rmse(z[mask]) for n,z in e.items()},uncertainty_gain_over={n:dict(**paired_game_bootstrap(e['uncertainty'][mask],e[n][mask],games,2000,0),wins=int((q.uncertainty<q[n]).sum())) for n in ('midpoint','constant','context','integrated','gaussian')})
    groups={'cohort':np.zeros(len(t),int),'play':t.groupby(KEYS[:2],sort=False).ngroup().to_numpy(),'track':t.groupby(KEYS[:3],sort=False).ngroup().to_numpy(),'frame':np.arange(len(t))}
    floor={n:minimum(y,pts['integrated'],pts['gaussian'],gr) for n,gr in groups.items()};check(np.all(np.diff(list(floor.values()))<=1e-12) and floor['cohort']<=result['all']['yards']['midpoint']+1e-12,'Inconsistent oracle capacity')
    dest.mkdir(parents=True,exist_ok=False);pd.concat(tables,ignore_index=True).to_csv(dest/'games.csv',index=False,float_format='%.17g');c=result['all']['uncertainty_gain_over'];dump(dest/'result.json',dict(protocol=PROTO,seal=sealrec,fit=rec,scores=result,hindsight_only_rmse_floor=floor,hindsight_weights_exported=False,target_yards=.45,practical_screen=c['midpoint']['improvement_yards']>=.005 and c['context']['ci95_low_yards']>0,achieved=result['all']['yards']['uncertainty']<=.45,raw_sha256=raw,games_sha256=sha(dest/'games.csv')));print(json.dumps({'deployable':result['all'],'hindsight_only':floor},indent=2))


if __name__=='__main__':
    c=argparse.ArgumentParser(description=__doc__);c.add_argument('action',choices=['extract','fit','seal','score']);c.add_argument('root',type=Path);c.add_argument('--shard',type=int);c.add_argument('--output',type=Path,default=HERE/'fixed_final');args=c.parse_args()
    check(sha(HERE/'protocol.md')==PROTO and os.getenv('CUDA_VISIBLE_DEVICES')=='','CPU or protocol mismatch');torch.set_num_threads(min(len(os.sched_getaffinity(0)),4));torch.set_num_interop_threads(1)
    if args.action=='extract':extract(args.root,args.shard)
    elif args.action=='fit':fit(args.root)
    elif args.action=='seal':seal(args.root)
    else:score(args.root,args.output)
