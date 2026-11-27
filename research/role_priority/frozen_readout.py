"""Refit frozen Huber champion's last linear map on true-release training plays only."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import pickle
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from nfl_champion import ChampionModel
from nfl_leading_dataset import LeadingPlayDataset, leading_collate, reference_rows
from nfl_reference_predict import _load_reference
import fit_leading_normalization as norm
from analyze_leading import KEYS, pooled_rmse, paired_game_bootstrap, squared_errors

CHECKPOINT='940b9bc75f61819462a847648acb86b6cf967d907684b1cc17dc2b50a82ebd2c'
FORECAST='77b1aaec7ef4a8a741517faaf5acd4093fa3b0b7b38f5a4de244953bf6941bae'
CACHE='755699f90f1b62e38429cbd6e354b739fcdd47ce311af89062318cfce372b5dd'

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def solve(xx, xy):
    n=xx[-1,-1]; xbar=xx[:-1,-1]/n; ybar=xy[-1]/n
    cov=xx[:-1,:-1]/n-np.outer(xbar,xbar); cross=xy[:-1]/n-np.outer(xbar,ybar)
    reg=.01*np.trace(cov)/len(xbar)
    if n<=0 or reg<=0:raise ValueError('No training variance or exposure')
    w=np.linalg.solve(cov+reg*np.eye(len(xbar)),cross)
    return np.vstack((w, ybar-xbar@w))


def run(args):
    if os.getenv('CUDA_VISIBLE_DEVICES')!='' or sha(args.checkpoint)!=CHECKPOINT or sha(args.baseline)!=FORECAST:
        raise ValueError('CPU-only; fixed final checkpoint and independent baseline required')
    torch.set_num_threads(args.threads);p=args.output;p.mkdir(parents=True,exist_ok=False)
    ck=torch.load(args.checkpoint,weights_only=True,map_location='cpu');cond=ck['conditions']
    if not (ck['epoch']==120 and ck['model_kind']=='ema' and ck['model']=='champion' and cond['arguments']['loss']=='temporal_huber'):
        raise ValueError('Wrong reference model')
    cp=ROOT/'data/cache/leading_reference/data.pkl'
    if sha(cp)!=CACHE or cond['cache_sha256']!=CACHE:raise ValueError('Wrong training cache')
    with cp.open('rb') as f:c=pickle.load(f)
    ref,cfg=_load_reference(norm.SOURCE);contract=cond['normalization'];norm.verify_cache_binding(contract,c);ref=norm.apply_normalization(ref,contract)
    model=ChampionModel().eval();model.load_state_dict(ck['state_dict']);captured=[]
    model.head.head_mu.register_forward_pre_hook(lambda module,inputs:captured.append(inputs[0]))
    xx=np.zeros((2,33,33));xy=np.zeros((2,33,2));counts=np.zeros(2,dtype=int); coefs={}
    frames={}; feature_parity=0.; started=time.monotonic()
    for split in ('training','validation'):
        ds=LeadingPlayDataset(ref,cfg,c[split],c['data'],train=False);loader=torch.utils.data.DataLoader(ds,batch_size=64,shuffle=False,num_workers=2,collate_fn=leading_collate)
        if (len(ds),set(c[split].week)) != ((12544,set(range(1,17))) if split=='training' else (1559,{17,18})):raise ValueError('Unexpected split')
        pred={k:[] for k in ('champion','shared','role')}; roles=[]
        for step,b in enumerate(loader):
            with torch.inference_mode(): out=model({k:b[k] for k in ('dynamic','static','player_mask')})['mean']
            z=captured.pop().reshape(*out.shape[:2],32,48).permute(0,1,3,2).contiguous().numpy();mask=b['target_mask'].numpy(); row=b['static'].numpy()[:,:,:2]
            if not ((row.sum(-1)[mask.any(-1)]==1).all() and (b['forecast_shift']==0).all()):raise ValueError('Unknown role or virtual origin')
            r=row[:,:,1].astype(bool);rd=np.broadcast_to(r[...,None],mask.shape)[mask].astype(int); x=np.pad(z[mask].astype(float),((0,0),(0,1)),constant_values=1.)
            if split=='training':
                y=(b['target'][mask].double().numpy()-out[mask].double().numpy())*ds.target_std
                for i in (0,1):
                    xi=x[rd==i];yi=y[rd==i];xx[i]+=xi.T@xi;xy[i]+=xi.T@yi;counts[i]+=len(xi)
            else:
                pred['champion'].extend(out.numpy());roles.extend(rd.tolist())
                for k in ('shared','role'):
                    d=np.where(rd[:,None]==1, x@coefs[k][1],x@coefs[k][0]); a=out.double().numpy(); a[mask]+=d/ds.target_std;pred[k].extend(a)
            if step%30==0:print(split,step,'of',len(loader),round(time.monotonic()-started,1),'s',flush=True)
        if split=='training':
            if counts.sum()!=498849:raise ValueError('Training target coverage mismatch')
            common=solve(xx.sum(0),xy.sum(0));coefs={'shared':[common,common],'role':[solve(xx[i],xy[i]) for i in (0,1)]}
            (p/'coefficients.json').write_text(json.dumps({k:[v.tolist() for v in arr] for k,arr in coefs.items()},allow_nan=False)+'\n')
        else:
            for k,values in pred.items():
                f=reference_rows(ds,values);f['role']=roles
                for col in KEYS:f[col]=f[col].astype('int64')
                frames[k]=f.sort_values(KEYS).reset_index(drop=True)
    base=pd.read_parquet(args.baseline).sort_values(KEYS).reset_index(drop=True); out=frames['champion'];cols=['pred_x','pred_y'];a=out[cols].to_numpy()
    truth=[];raw_hash={}
    for w in (17,18):
        path=ROOT/f'data/raw/train/output_2023_w{w}.csv';raw_hash[path.name]=sha(path);truth.append(pd.read_csv(path,usecols=KEYS+['x','y']))
    raw=pd.concat(truth).sort_values(KEYS).reset_index(drop=True)
    if (not raw[KEYS].equals(out[KEYS]) or not base[KEYS].equals(out[KEYS]) or len(raw)!=62758 or raw.game_id.nunique()!=32
            or not np.array_equal(raw[['x','y']],base[['x','y']]) or not np.array_equal(raw[['x','y']],out[['x','y']])):raise ValueError('Raw target mismatch')
    feature_parity=np.abs(a-base[cols].to_numpy()).max()
    e={k:squared_errors(f[cols].to_numpy()-raw[['x','y']].to_numpy()) for k,f in frames.items()};scores={k:pooled_rmse(v) for k,v in e.items()}
    if abs(scores['champion']-.47903334227097266)>2e-6 or feature_parity>2e-4:raise ValueError(f'Baseline replay mismatch {scores} max {feature_parity}')
    hashes={}; data=raw.copy(); data['role']=out.role
    for k,f in frames.items():
        for col in cols:data[k+'_'+col]=f[col]
    data.to_parquet(p/'predictions.parquet',index=False)
    comparisons={}
    for k,ref in [('shared','champion'),('role','champion'),('role','shared')]:
        comparisons[k+'_vs_'+ref]=paired_game_bootstrap(e[k],e[ref],raw.game_id,resamples=2000,seed=0)
    result={'protocol_commit':'e04ccb4','script_sha256':sha(Path(__file__)),'base_checkpoint_sha256':CHECKPOINT,'cache_sha256':CACHE,'base_predictions_sha256':FORECAST,
            'normalization_sha256':contract['contract_sha256'],'raw_hash':raw_hash,'train_rows_by_role':counts.tolist(),'development_rows':len(raw),'development_games':32,
            'base_replay_max_difference_yards':float(feature_parity),'scores':scores,'paired_games':comparisons,'per_role':{k:[pooled_rmse(v[out.role==i]) for i in (0,1)] for k,v in e.items()},
            'predictions_sha256':sha(p/'predictions.parquet'),'coefficients_sha256':sha(p/'coefficients.json'),'seconds':time.monotonic()-started,'threads':args.threads}
    (p/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(result['scores']),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--checkpoint',type=Path,required=True);parser.add_argument('--baseline',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--threads',type=int,default=8);run(parser.parse_args())
