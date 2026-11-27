"""Re-estimate frozen champion normalization moments using training observations only."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'research/role_priority'),str(ROOT/'src'),str(ROOT/'scripts')]
from fold_shared_readout import sha
from nfl_champion import ChampionModel
from nfl_leading_dataset import LeadingPlayDataset, leading_collate
from nfl_reference_predict import _load_reference
from train_leading import evaluate
from evaluate_discovery_final import load_inputs, read_raw
from analyze_leading import KEYS, paired_game_bootstrap, pooled_rmse, squared_errors
import fit_leading_normalization as norm


def recalibrate(model, loader):
    devices={k:v for k,v in model.named_modules() if isinstance(v,torch.nn.BatchNorm1d)}
    moments={}; calls={k:0 for k in devices}; hooks=[]
    def register(name):
        def collect(_module, args):
            x=args[0].detach(); axes=(0,2) if x.ndim==3 else (0,)
            if x.ndim not in (2,3):raise ValueError('Unexpected BN activation rank')
            var,mu=torch.var_mean(x,dim=axes,correction=0);mu=mu.double();var=var.double();n=x.numel()//x.shape[1]
            prev=moments.get(name)
            if prev is None: moments[name]=(n,mu,n*var)
            else:
                a,old,m2=prev; delta=mu-old; new=a+n
                moments[name]=(new,old+delta*(n/new),m2+n*var+delta.square()*(a*n/new))
            calls[name]+=1
        return collect
    model.eval()
    for k,mod in devices.items():
        mod.train();hooks.append(mod.register_forward_pre_hook(register(k)))
    count=0
    try:
        with torch.inference_mode():
            for i,b in enumerate(loader):
                if b['forecast_shift'].ne(0).any():raise ValueError('Virtual forecast origin')
                model({k:b[k] for k in ('dynamic','static','player_mask')});count+=len(b['static'])
                if i%40==0: print('calibration batch',i+1,'/',len(loader),flush=True)
    finally:
        for h in hooks:h.remove()
        model.eval()
    if count!=12544 or set(moments)!=set(devices) or set(calls.values())!={len(loader)}:raise ValueError('Calibration exposure mismatch')
    return {k:(mu,m2/n) for k,(n,mu,m2) in moments.items()}


def blend(model,moments,weight):
    changed=[]
    for k,(mu,var) in moments.items():
        bn=model.get_submodule(k); old=bn.running_mean.double().clone(); v=bn.running_var.double().clone()
        new=old*(1-weight)+mu*weight
        vnew=v*(1-weight)+weight*var+weight*(1-weight)*(old-mu).square()
        if not torch.isfinite(new).all() or not torch.isfinite(vnew).all() or (vnew<0).any():raise ValueError('Invalid BN moments')
        bn.running_mean.copy_(new);bn.running_var.copy_(vnew);changed.append(k)
    return changed


def run(a):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or a.output.exists():raise ValueError('Require fresh output and CPU only')
    torch.set_num_threads(8); original='940b9bc75f61819462a847648acb86b6cf967d907684b1cc17dc2b50a82ebd2c'
    if sha(a.checkpoint)!=original:raise ValueError('Wrong frozen champion')
    a.output.mkdir(parents=True);ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True);cond=ck['conditions'];src=ck['state_dict']
    cache,contract=load_inputs(ROOT/'data/cache/leading_reference',cond,norm);ref,cfg=_load_reference(norm.SOURCE)
    ref=norm.apply_normalization(ref,contract); train=cache['training'];permutation=np.random.default_rng(20261127).permutation(len(train))
    if len(train)!=12544 or set(train.week)!=set(range(1,17)):raise ValueError('Training provenance mismatch')
    ds=LeadingPlayDataset(ref,cfg,train.iloc[permutation].reset_index(drop=True),cache['data'],train=False)
    dl=lambda ds:torch.utils.data.DataLoader(ds,batch_size=64,shuffle=False,num_workers=2,collate_fn=leading_collate)
    model=ChampionModel();model.load_state_dict(src);moments=recalibrate(model,dl(ds));dev=cache['validation'];ds=LeadingPlayDataset(ref,cfg,dev,cache['data'])
    raw,hashes=read_raw(ROOT/'data/raw/train',dev,cond['cache_manifest']['dataset_files'],False);truth=raw[['x','y']].to_numpy();err={};scores={};artifacts={}
    for name,w in [('source',0.),('true_release',1.),('half',.5)]:
        model.load_state_dict(src);model.eval()
        if w:blend(model,moments,w)
        changed={k for k,v in model.state_dict().items() if not torch.equal(v,src[k])}; allowed={f'{n}.{suffix}' for n in moments for suffix in ('running_mean','running_var')}
        if not changed<=allowed or bool(changed)!=bool(w):raise ValueError('Unexpected model-state change')
        score,f=evaluate(model,dl(ds),ds,torch.device('cpu'))
        for k in KEYS:f[k]=f[k].astype('int64')
        f=f.sort_values(KEYS).reset_index(drop=True)
        if len(raw)!=62758 or raw.game_id.nunique()!=32 or not f[KEYS].equals(raw[KEYS]) or not np.array_equal(f[['x','y']],truth):raise ValueError('Raw truth/keys mismatch')
        e=squared_errors(f[['pred_x','pred_y']].to_numpy()-truth);scores[name]=pooled_rmse(e);err[name]=e
        if abs(scores[name]-score)>1e-12 or (name=='source' and abs(score-.47903334227097266)>2e-6):raise ValueError('Baseline or score not reproduced')
        fp=a.output/(name+'.parquet');f.to_parquet(fp,index=False);artifacts[name]=dict(predictions_sha256=sha(fp),buffer_tensors_changed=len(changed));print(name,scores[name],flush=True)
        if w:
            bpath=a.output/(name+'_buffers.pt');torch.save({k:model.state_dict()[k] for k in sorted(allowed)},bpath);artifacts[name]['buffers_sha256']=sha(bpath)
    result=dict(protocol='874556f',source_sha256=original,code_sha256=sha(Path(__file__)),normalization=contract['contract_sha256'],train_plays=len(train),validation_rows=len(raw),raw_sha256=hashes,scored_games=32,
                bn_layers=len(moments),score=scores,arms=artifacts,intervals={n:paired_game_bootstrap(e,err['source'],raw.game_id,resamples=2000,seed=0) for n,e in err.items() if n!='source'})
    (a.output/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True);run(p.parse_args())
