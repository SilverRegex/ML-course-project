"""Freeze true-release proposals and pack release observations for two matched response fits."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUN = ROOT / 'runtime/anchored_receiver_response'
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts')]
from nfl_receiver_response import ReceiverResponseModel
from nfl_champion import ChampionModel
from nfl_leading_dataset import LeadingPlayDataset, leading_collate
from nfl_exploration_common import request_mask, observation_inputs
from nfl_reference_predict import _load_reference
from evaluate_discovery_final import load_inputs
import fit_leading_normalization as norm

CK = '940b9bc75f61819462a847648acb86b6cf967d907684b1cc17dc2b50a82ebd2c'
PARENT = ROOT/'runtime/role_priority/champion_huber_final.pt'
PROTOCOL = '79516a838f072bf5d163440b6d94e9e0be2ea7fd87392a8b99fc21caa1bbf606'
ARCHIVE = ROOT/'runtime/discovery_slices/champion_temporal_huber/evaluation/final_predictions.parquet'
ARCHIVE_SHA = '77b1aaec7ef4a8a741517faaf5acd4093fa3b0b7b38f5a4de244953bf6941bae'
ARMS = ('alternatives','mean_only')


def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def digest_parameters(model, *, prior_only=False):
    d=hashlib.sha256()
    for name,p in model.named_parameters():
        if prior_only and name.startswith('response.'): continue
        d.update(name.encode()); d.update(p.detach().cpu().numpy().tobytes())
    return d.hexdigest()


def load_source(split):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or sha(PARENT)!=CK or sha(HERE/'protocol.md')!=PROTOCOL:
        raise ValueError('CPU policy, checkpoint or frozen protocol mismatch')
    ck=torch.load(PARENT,map_location='cpu',weights_only=True)
    if (ck['model'],ck['selection'],ck['epoch'])!=('champion','fixed_final_pass',120):raise ValueError('Wrong source checkpoint')
    cache,contract=load_inputs(ROOT/'data/cache/leading_reference',ck['conditions'],norm)
    train,dev=cache['training'],cache['validation']
    if (set(train.week)!=set(range(1,17)) or set(dev.week)!={17,18} or set(train.game_id)&set(dev.game_id)
            or len(train)!=12544 or len(dev)!=1559):raise ValueError('Unexpected chronological split')
    ref,cfg=_load_reference(norm.SOURCE)
    ds=LeadingPlayDataset(norm.apply_normalization(ref,contract),cfg,cache[split],cache['data'],train=False)
    m=ChampionModel().eval().requires_grad_(False);m.load_state_dict(ck['state_dict'],strict=True)
    return ds,m,ck['conditions'],contract


@torch.no_grad()
def release(b, normalized):
    """Gather the observed receiver and requested defenders; no dependence on labels."""
    valid=request_mask(b,48); static=b['static']; active=b['player_mask']; bs=len(active); rows=torch.arange(bs)
    rec=active & (static[...,1]==1);defender=active & (static[...,0]==1)
    if (rec.sum(1)>1).any() or (rec & defender).any():raise ValueError('Ambiguous receiver/defender')
    present=rec.any(1); idx=rec.long().argmax(1); last=torch.arange(20).expand(bs,-1).masked_fill(~b['history_mask'],-1).amax(1)
    xy=b['positions'][rows,:,last];vel=b['velocities'][rows,:,last]; h=b['forecast_horizon']
    physical=normalized.float()*b['target_std'].float()+b['target_mean'].float()
    di,dp=(valid.any(-1) & defender & present[:,None]).nonzero(as_tuple=True)
    return dict(rec_base=physical[rows,idx],rec_velocity=vel[rows,idx],ball_gap=b['ball']-xy[rows,idx],
                length=h,rec_req=valid[rows,idx].any(-1)&present,def_base=physical[di,dp],
                gap=xy[di,idx[di]]-xy[di,dp],relative_v=vel[di,idx[di]]-vel[di,dp],
                di=di,dp=dp,ri=idx,present=present,forecast_mask=valid,defender=defender,receiver=rec)


class ResponseHead(ReceiverResponseModel):
    """Reuse the two mathematical primitives and original head initialization."""
    def __init__(self,mode):
        super().__init__(response_mode=mode)
        del self.backbone
        nn.init.zeros_(self.response[-1].weight);nn.init.zeros_(self.response[-1].bias)

    def forward(self, x, *, collapse=False):
        # One requested defender per packed row. The original response has identical
        # arithmetic at P=1 and requires no across-defender operations.
        t=torch.arange(1,x['rec_base'].shape[1]+1,dtype=torch.float32)*.1
        base=x['rec_base'];di=x['di']
        paths,scale,logits,weights=self._receiver_paths(base,x['rec_velocity'],x['ball_gap'],x['length'],t)
        if self.response_mode=='mean_only' or collapse:
            routes=base[:,None];w=torch.ones_like(weights[:,:1])
        else:
            routes=paths.detach(); w=weights.detach()
        raw=self._defender_response(routes[di],x['def_base'][:,None],x['gap'][:,None],x['relative_v'][:,None],t)[:,0]
        delta=(raw*w[di,:,None,None]).sum(1)
        mask=torch.arange(len(t))[None,:]<x['length'][di,None]
        return dict(delta=delta.masked_fill(~mask[...,None],0.),paths=paths,scale=scale,logits=logits,weights=weights)


def losses(x,o):
    frame=torch.arange(x['rec_base'].shape[1]);mask=frame[None]<x['length'][:,None];defmask=mask[x['di']]
    if defmask.any():
        err=(o['delta'][defmask]-x['def_error'][defmask]);mse=err.square().mean()
    else: mse=o['delta'].sum()*0.
    recmask=mask & x['rec_req'][:,None]
    # Compute the physical likelihood in FP64 from normalized labels and fixed
    # affine metadata, as in the source. One latent route spans the whole request.
    y=x['rec_target'].double()*x['std'].double()+x['center'].double()
    z=(o['paths'].double()-y[:,None])/o['scale'].double()
    density=-.5*(np.log(2*np.pi)+2*o['scale'].double().log()+z.square())
    joint=density.masked_fill(~recmask[:,None,:,None],0.).sum((-1,-2))+o['logits'].double().log_softmax(-1)
    nll=-torch.logsumexp(joint,-1)[x['rec_req']].sum()/(2*recmask.sum()).clamp_min(1)
    return mse,nll


def audit_roles(ds, files):
    """Bind per-slot cached observations/requests to weekly raw input IDs and role flags."""
    records={v['path']:v['sha256'] for v in files}; hashes={}; expected=[];actual=[]
    for row in ds.frame.itertuples(index=False):
        item=ds.data[row.game_play_id]; h=item['o_data'].shape[1]; info=item['i_info_df'];n=item['o_data'].shape[0]
        if not np.array_equal(info.player_to_predict.to_numpy(),np.arange(len(info))<n):raise ValueError('Cached request slot mismatch')
        for pid,role,requested in zip(info.nfl_id,info.player_role,info.player_to_predict,strict=True):
            expected.append((int(row.game_id),int(row.play_id),int(pid),role,bool(requested),h))
    cols=['game_id','play_id','nfl_id','player_role','player_to_predict','num_frames_output']
    for w,g in ds.frame.groupby('week'):
        name=f'data/raw/train/input_2023_w{w:02d}.csv';path=ROOT/name;hashes[name]=sha(path)
        if hashes[name]!=records[name]:raise ValueError('Raw weekly input digest mismatch')
        r=pd.read_csv(path,usecols=cols)[cols].drop_duplicates();keys=pd.MultiIndex.from_frame(g[cols[:2]].astype('int64'))
        actual.extend(r.loc[pd.MultiIndex.from_frame(r[cols[:2]]).isin(keys)].itertuples(index=False,name=None))
    if sorted(actual)!=sorted(expected):raise ValueError('Weekly role, player, request or duration mismatch')
    return hashes


def extract():
    start=time.monotonic();torch.set_num_threads(8);ds,m,cond,contract=load_source('training')
    loader=torch.utils.data.DataLoader(ds,batch_size=64,shuffle=False,num_workers=3,collate_fn=leading_collate)
    fields='rec_base rec_velocity ball_gap length rec_req def_base gap relative_v di rec_target def_error'.split()
    arrays={k:[] for k in fields}; nplay=nr=nd=nt=0
    for it,b in enumerate(loader,1):
        obs=observation_inputs(b)
        with torch.inference_mode():mu=m(obs)['mean']
        x=release(obs,mu);rows=torch.arange(len(mu));di,dp=x['di'],x['dp']
        if b['forecast_shift'].any() or not torch.equal(x['forecast_mask'],b['target_mask']):raise ValueError('Request mismatch')
        if not torch.equal(b['index'],torch.arange(nplay,nplay+len(mu))):raise ValueError('Training order mismatch')
        x['rec_target']=b['target'][rows,x['ri']]; x['def_error']=(b['target'][di,dp]-mu[di,dp])*b['target_std']
        x['di']=di+nplay; nplay+=len(mu);nd+=int(x['length'][di].sum());nr+=int(x['length'][x['rec_req']].sum());nt+=int(b['target_mask'].sum())
        for k in fields:arrays[k].append(x[k].numpy())
        if it==1 or it%25==0:print(f'frozen proposals {it}/{len(loader)}, {time.monotonic()-start:.1f}s',flush=True)
    if nplay!=12544 or nt!=498849 or nr+nd!=nt:raise ValueError('Unexpected training row coverage')
    arrays={k:np.concatenate(v) for k,v in arrays.items()};arrays.update(std=b['target_std'].numpy(),center=b['target_mean'].numpy())
    dest=RUN/'training.npz';np.savez(dest,**arrays)
    hashes=audit_roles(ds,cond['cache_manifest']['dataset_files'])
    write_json(HERE/'training_data.json',dict(plays=nplay,games=int(ds.frame.game_id.nunique()),total_rows=nt,receiver_rows=nr,defender_rows=nd,
        receiver_trajectories=int(arrays['rec_req'].sum()),defender_trajectories=len(arrays['di']),training_sha256=sha(dest),checkpoint_sha256=CK,
        protocol_sha256=PROTOCOL,normalization_sha256=contract['contract_sha256'],cache_sha256=cond['cache_sha256'],raw_input_sha256=hashes,
        seconds=time.monotonic()-start,source_sha256=sha(HERE/'experiment.py')))
    print(f'Frozen cache verified, {nr} receiver and {nd} defender rows.',flush=True)


if __name__=='__main__':extract()
