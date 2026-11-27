"""True-origin comparison of a fixed champion residual head with/without request context."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'research/role_priority')]
from nfl_champion import ChampionModel
from nfl_leading_dataset import LeadingPlayDataset,leading_collate
from nfl_reference_predict import _load_reference
from evaluate_discovery_final import load_inputs,read_raw
from analyze_leading import KEYS,paired_game_bootstrap,pooled_rmse,squared_errors
from fold_shared_readout import sha
import fit_leading_normalization as norm

CK='940b9bc75f61819462a847648acb86b6cf967d907684b1cc17dc2b50a82ebd2c'
PRED='77b1aaec7ef4a8a741517faaf5acd4093fa3b0b7b38f5a4de244953bf6941bae'
CONFIG=dict(loss='squared_error',max_iter=80,max_leaf_nodes=15,learning_rate=.05,l2_regularization=5.,min_samples_leaf=80,max_bins=127,early_stopping=False,random_state=0)


def raw_release(split, cache_manifest):
    plays=split[['game_id','play_id','week']].copy().astype('int64');out=[];hashes={};files={r['path']:r['sha256'] for r in cache_manifest['dataset_files']}
    for w,p in plays.groupby('week'):
        path=f'data/raw/train/input_2023_w{w:02d}.csv';raw=ROOT/path;h=sha(raw)
        if h!=files[path]:raise ValueError('Raw observations changed')
        hashes[path]=h;f=pd.read_csv(raw,usecols=KEYS+['player_to_predict','player_role']).merge(p[KEYS[:2]],on=KEYS[:2],validate='many_to_one')
        f=f.drop(columns='frame_id').drop_duplicates();out.append(f)
    a=pd.concat(out).set_index(KEYS[:3]).sort_index()
    if not a.index.is_unique:raise ValueError('Inconsistent raw request/role within player history')
    if set(a.player_to_predict.unique())!={True,False}:raise ValueError('Invalid request flags')
    return a,hashes


def context(other,xy,velocity,target_xy,ball,receiver):
    if not other.any():return np.array([0]+[np.nan]*9)
    pos=xy[other];gap=pos-target_xy; dist=np.linalg.norm(gap,axis=1);near=np.argmin(dist)
    return np.r_[len(pos),gap.mean(0),gap[near],dist[near],velocity[other][near],np.linalg.norm(pos-ball,axis=1).min(),np.linalg.norm(pos-receiver,axis=1).min()]


def build(split,cache,cond,model,reference,config):
    s=cache[split];raw,source=raw_release(s,cond['cache_manifest']);ds=LeadingPlayDataset(reference,config,s,cache['data'],train=False)
    dl=torch.utils.data.DataLoader(ds,batch_size=64,shuffle=False,num_workers=2,collate_fn=leading_collate)
    rows=[];meta=[];forecasts=[];targets=[];signs=[];base_dim=None;physical_std=ds.target_std
    for batch,b in enumerate(dl):
        with torch.inference_mode():output=model({k:b[k] for k in ('static','dynamic','player_mask')})['mean'].numpy().astype(float)
        for i,j in enumerate(b['index'].tolist()):
            sample=s.iloc[j];item=cache['data'][sample.game_play_id]; info=item['i_info_df'];gid,pid=int(sample.game_id),int(sample.play_id)
            who=info.nfl_id.astype(int).to_numpy();check=raw.loc[(gid,pid)].loc[who]; role=check.player_role.to_numpy();req=check.player_to_predict.to_numpy();n=len(who)
            if (not np.array_equal(role,info.player_role) or not np.array_equal(req,b['requested_player_mask'][i,:n]) or not np.array_equal(req,info.player_to_predict) or len(check)!=n):raise ValueError('Raw input flag or identity mismatch')
            h=int(b['forecast_horizon'][i]);future=item['o_df'];pcount=req.sum();mapping=future.nfl_id.astype(int).to_numpy().reshape(pcount,h)
            if not (np.array_equal(mapping,np.broadcast_to(who[req,None],mapping.shape)) and np.array_equal(future.frame_id.to_numpy().reshape(pcount,h),np.broadcast_to(np.arange(1,h+1),mapping.shape))):raise ValueError('Future track alignment mismatch')
            source_xy=future[['original_x','original_y']].to_numpy(float).reshape(pcount,h,2)
            directions=future.play_direction.unique();sign=1 if directions.tolist()==['right'] else -1 if directions.tolist()==['left'] else 0
            if not sign: raise ValueError('Unknown play direction')
            pos=b['positions'][i,:n,-1].numpy();vel=b['velocities'][i,:n,-1].numpy(); ball=b['ball'][i].numpy(); receiver=np.where(role=='Targeted Receiver')[0]
            if len(receiver)!=1:raise ValueError('Need one observed targeted receiver')
            ri=receiver[0];norm_disp=output[i,:pcount,:h]; pred_delta=norm_disp*physical_std+ds.target_mean
            # Same canonical-to-source conversion as reference_rows, using the unrounded (double) release origin.
            anchor=future[['x_last','y_last']].to_numpy(float).reshape(pcount,h,2);world=anchor+pred_delta
            if sign==-1:world=np.array([120.,53.3])-world
            defenders=role=='Defensive Coverage';t=np.arange(1,h+1)*.1
            for k,slot in enumerate(np.flatnonzero(req)):
                if slot!=k: raise ValueError('Pinned source slot contract changed')
                idx=np.column_stack([np.full(h,gid),np.full(h,pid),np.full(h,who[slot]),np.arange(1,h+1),np.full(h,defenders[slot])]);meta.append(idx);forecasts.append(world[k]);targets.append(source_xy[k]);signs.append(np.full(h,sign))
                if not defenders[slot]:continue
                other=defenders.copy();other[slot]=False
                gap=pos[ri]-pos[slot];dest=ball-pos[slot];relv=vel[ri]-vel[slot];gall=context(other,pos,vel,pos[slot],ball,pos[ri]);greq=context(other&req,pos,vel,pos[slot],ball,pos[ri]);
                def broadcast(a):return np.broadcast_to(a,(h,len(a)))
                fixed=np.r_[pos[slot],vel[slot],vel[ri],gap,dest,relv,np.linalg.norm(gap),np.linalg.norm(dest),gall]; basic=np.column_stack([t,np.full(h,h),t/(h*.1),broadcast(fixed),pred_delta[k],pred_delta[k]/t[:,None]])
                if base_dim is not None and base_dim!=basic.shape[1]:raise ValueError('Feature dimension changed')
                base_dim=basic.shape[1];rows.append(np.column_stack([basic,broadcast(greq)]).astype(np.float32))
        if batch%50==0:print(split,batch+1,len(dl),flush=True)
    diff=lambda a:np.concatenate(a)
    return diff(rows),base_dim,diff(meta),diff(forecasts),diff(targets),diff(signs),source


def run(a):
    if os.getenv('CUDA_VISIBLE_DEVICES')!='' or os.getenv('OMP_NUM_THREADS')!='1' or a.output.exists() or sha(a.checkpoint)!=CK or sha(a.baseline)!=PRED:raise ValueError('Require new CPU run and pinned references')
    a.output.mkdir(parents=True);torch.set_num_threads(8);c=torch.load(a.checkpoint,weights_only=True,map_location='cpu');cond=c['conditions'];cache,contract=load_inputs(ROOT/'data/cache/leading_reference',cond,norm);ref,cfg=_load_reference(norm.SOURCE);ref=norm.apply_normalization(ref,contract);model=ChampionModel().eval();model.load_state_dict(c['state_dict'])
    train,cut,train_keys,tr,ty,seq,train_hash=build('training',cache,cond,model,ref,cfg)
    dev,cut2,keys,base,dy,sign,dev_hash=build('validation',cache,cond,model,ref,cfg);train_mask=train_keys[:,-1].astype(bool);mask=keys[:,-1].astype(bool)
    if (len(tr)!=498849 or train_mask.sum()!=356646 or mask.sum()!=44792 or len(dy)!=62758 or cut!=cut2):raise ValueError('Invalid universe')
    fixed=pd.read_parquet(a.baseline).sort_values(KEYS).reset_index(drop=True);raw,hashes=read_raw(ROOT/'data/raw/train',cache['validation'],cond['cache_manifest']['dataset_files'],False)
    order=np.lexsort(tuple(keys[:,i] for i in (3,2,1,0)))
    if (not np.array_equal(keys[order,:4],raw[KEYS]) or not np.array_equal(keys[order,:4],fixed[KEYS]) or not np.array_equal(dy[order],raw[['x','y']]) or np.max(np.abs(base[order]-fixed[['pred_x','pred_y']].to_numpy()))>2e-4):raise ValueError('Independent raw or champion replay mismatch')
    tm=train_keys[train_mask,3]*.1; y=(ty-tr)[train_mask]*seq[train_mask,None]/tm[:,None]; w=tm**2
    from sklearn import __version__ as sklearn_version
    def fit(pair):
        arm,axis=pair;last=(cut if arm=='without_request_set' else train.shape[1]); est=HistGradientBoostingRegressor(**CONFIG).fit(train[:,:last],y[:,axis],sample_weight=w);z=est.predict(dev[:,:last]);return (arm,axis),z
    with ThreadPoolExecutor(max_workers=4) as pool:z=dict(pool.map(fit,[(arm,axis) for arm in ('without_request_set','with_request_set') for axis in (0,1)]))
    e={'champion':squared_errors(base-dy)}; table=pd.DataFrame(keys[:,:4],columns=KEYS);table[['x','y']]=dy;table[['base_x','base_y']]=base
    for arm in ('without_request_set','with_request_set'):
        pred=base.copy();pred[mask]+=np.stack([z[(arm,j)] for j in range(2)],axis=1)*sign[mask,None]*(keys[mask,3,None]*.1);e[arm]=squared_errors(pred-dy);table[[arm+'_x',arm+'_y']]=pred
    weeks=raw.set_index(KEYS)['week'].reindex(pd.MultiIndex.from_frame(table[KEYS])).to_numpy()
    if set(weeks)!={17,18}:raise ValueError('Invalid week join')
    fp=a.output/'predictions.parquet';table.iloc[order].to_parquet(fp,index=False)
    scores={k:{'pooled':pooled_rmse(v),'defender_late':pooled_rmse(v[mask&(keys[:,3]>10)]),'defender':pooled_rmse(v[mask]),'receiver':pooled_rmse(v[~mask]),'week17':pooled_rmse(v[weeks==17]),'week18':pooled_rmse(v[weeks==18])} for k,v in e.items()};pairs={k+' vs '+b:paired_game_bootstrap(e[k],e[b],keys[:,0],resamples=2000,seed=0) for k,b in [('without_request_set','champion'),('with_request_set','champion'),('with_request_set','without_request_set')]}
    r=dict(protocol='54e0026',code_sha256=sha(Path(__file__)),source_checkpoint_sha256=CK,baseline_sha256=PRED,raw_input_sha256={**train_hash,**dev_hash},raw_validation_sha256=hashes,train_defender_rows=int(train_mask.sum()),validation_rows=len(keys),seed=0,sklearn=sklearn_version,config=CONFIG,
           base_feature_count=cut,extra_features=dev.shape[1]-cut,scores=scores,comparisons=pairs,pass_screen=scores['champion']['pooled']-scores['with_request_set']['pooled']>=.005 and scores['with_request_set']['pooled']<scores['without_request_set']['pooled'],predictions_sha256=sha(fp))
    (a.output/'result.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n');print(json.dumps(scores),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--baseline',type=Path,required=True);run(p.parse_args())
