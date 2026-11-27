"""Smooth release-only correction; endpoint and interior features come from the selected base."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
KEY = ['game_id', 'play_id', 'nfl_id', 'frame_id']
OBS = KEY + ['week', 'player_role', 'play_direction', 'horizon', 'release_x', 'release_y']
PRED = KEY + ['pred_x', 'pred_y']


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def digest_array(array, dtype):
    return hashlib.sha256(np.ascontiguousarray(array, dtype=dtype).tobytes()).hexdigest()


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


def ordered(table):
    require(all(pd.api.types.is_integer_dtype(table[k]) for k in KEY), 'Noninteger forecast keys')
    require(not table[KEY].isna().any().any() and (table[KEY]>0).all().all() and not table.duplicated(KEY).any(), 'Null, invalid or duplicate keys')
    return table.sort_values(KEY).reset_index(drop=True)


@dataclass
class Layout:
    rows: pd.DataFrame
    base: np.ndarray
    features: np.ndarray
    signs: np.ndarray
    track: np.ndarray
    step: np.ndarray
    play: np.ndarray
    basis: torch.Tensor
    mask: torch.Tensor


def assemble(observations, prediction):
    rows = ordered(observations[OBS]); pred = ordered(prediction[PRED]); require(rows[KEY].equals(pred[KEY]), 'Observation/base key sets differ')
    cols = ['horizon','player_role','play_direction','week','release_x','release_y']
    track_groups = rows.groupby(KEY[:3], sort=False)
    require(track_groups[cols].nunique(dropna=False).eq(1).all().all() and not rows[cols].isna().any().any(), 'Inconsistent release metadata')
    first = rows.drop_duplicates(KEY[:3]); horizon=first.horizon.to_numpy(); step=rows.frame_id.to_numpy()-1; track=track_groups.ngroup().to_numpy()
    require(pd.api.types.is_integer_dtype(horizon) and np.all((horizon>=1)&(horizon<=48)) and np.array_equal(np.bincount(track),horizon) and np.all(step<horizon[track]), 'Missing or invalid requested frame')
    require(set(first.player_role)<= {'Defensive Coverage','Targeted Receiver'} and set(first.play_direction)<= {'left','right'}, 'Invalid role/direction')
    require(first.groupby(KEY[:2])[['week','horizon','play_direction']].nunique().eq(1).all().all(),'Inconsistent play metadata')
    base=pred[['pred_x','pred_y']].to_numpy(dtype='float64');release=first[['release_x','release_y']].to_numpy(dtype='float64');require(np.isfinite(base).all() and np.isfinite(release).all(),'Nonfinite valid coordinates')
    sign=np.where(first.play_direction.eq('left'),-1.,1.); canonical=np.where(sign[:,None]>0,release,[120.,53.3]-release)
    n=len(first);i=np.arange(n);path=np.zeros((n,49,2));path[track,step+1]=(base-release[track])*sign[track,None]
    times=horizon[:,None]*np.array([.25,.5,.75,1.]); lo=times.astype(int); frac=(times-lo)[...,None]
    knots=(1-frac)*path[i[:,None],lo]+frac*path[i[:,None],np.minimum(lo+1,horizon[:,None])]
    features=np.column_stack((first.player_role.eq('Targeted Receiver'),horizon,canonical,knots.reshape(n,8),path[:,1],path[i,horizon]-path[i,horizon-1]))
    k=np.arange(1,49)[None,:]; valid=k<=horizon[:,None];u=np.minimum(k/horizon[:,None],1.)
    basis=np.stack(((1-u)**3,3*(1-u)**2*u,3*(1-u)*u**2,u**3),axis=-1)*(.1*k[...,None]);basis[~valid]=0
    return Layout(rows,base,features,sign,track,step,first.groupby(KEY[:2],sort=False).ngroup().to_numpy(),torch.from_numpy(basis.astype('float32')),torch.from_numpy(valid))


class Head(nn.Module):
    def __init__(self, center, scale):
        super().__init__()
        self.register_buffer('center',torch.as_tensor(center,dtype=torch.float32));self.register_buffer('scale',torch.as_tensor(scale,dtype=torch.float32))
        self.net=nn.Sequential(nn.Linear(16,32),nn.SiLU(),nn.Linear(32,8));nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)

    def forward(self,features,basis):
        v=1.5*self.net((features-self.center)/self.scale).reshape(-1,4,2).tanh()
        return torch.bmm(basis,v)


def train_scaler(features):
    center=features.mean(0); scale=features.std(0);scale[scale<1e-6]=1.
    return center,scale


def fit(layout, truth, stage, arm, identity):
    start=time.monotonic(); require(layout.rows[KEY].equals(truth[KEY]),'Training truth keys differ'); xy=truth[['x','y']].to_numpy(dtype='float64');require(np.isfinite(xy).all(),'Nonfinite training truth')
    nrows=len(xy); nplays=len(np.unique(layout.play));require((nrows,nplays,len(layout.features))==(498849,12544,40981),'Full official training split required')
    center,scale=train_scaler(layout.features);torch.random.default_generator.manual_seed(731);model=Head(center,scale)
    initial=hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001);features=torch.tensor(layout.features,dtype=torch.float32)
    targets=torch.zeros((*layout.mask.shape,2));targets[layout.track,layout.step]=torch.tensor((xy-layout.base)*layout.signs[layout.track,None],dtype=torch.float32)
    per_play=np.split(np.arange(len(features)),np.searchsorted(layout.play,np.arange(1,nplays)));den=2*nrows/196
    orders=hashlib.sha256();losses=[];steps=0
    for epoch in range(12):
        order=np.random.default_rng(20261128+epoch).permutation(nplays);orders.update(order.astype('<i8').tobytes());ss=0.;seen=0
        for batch in order.reshape(196,64):
            idx=np.concatenate([per_play[p] for p in batch]); diff=(model(features[idx],layout.basis[idx])-targets[idx])[layout.mask[idx]];sse=diff.square().sum()
            opt.zero_grad(set_to_none=True);(sse/den).backward();nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();ss+=float(sse.detach());seen+=len(diff);steps+=1
        require(seen==nrows,'Lost requested training frame');losses.append(ss/(2*seen)); print(f'{arm} pass {epoch+1}/12, updates {steps}, train MSE {losses[-1]:.7f}',flush=True)
    torch.save(model.state_dict(),stage/'head.pt')
    rec=dict(arm=arm,identity=identity,rows=nrows,tracks=len(features),plays=nplays,games=layout.rows.game_id.nunique(),updates=steps,initial_parameters_sha256=initial,play_order_sha256=orders.hexdigest(),raw_keys_sha256=digest_array(truth[KEY],'<i8'),labels_sha256=digest_array(xy,'<f8'),base_xy_sha256=digest_array(layout.base,'<f8'),head_sha256=sha(stage/'head.pt'),parameters=sum(p.numel() for p in model.parameters()),scaler_mean=model.center.tolist(),scaler_std=model.scale.tolist(),epoch_online_training_mse=losses,seconds=time.monotonic()-start)
    dump(stage/'receipt.json',rec);return rec


@torch.inference_mode()
def apply_head(folder,layout):
    receipt=json.loads((folder/'receipt.json').read_text());require(sha(folder/'head.pt')==receipt['head_sha256'],'Fitted head hash differs')
    model=Head(np.zeros(16),np.ones(16));model.load_state_dict(torch.load(folder/'head.pt',weights_only=True,map_location='cpu'));model.eval()
    require(model.center.tolist()==receipt['scaler_mean'] and model.scale.tolist()==receipt['scaler_std'],'Stored train-only scaler differs')
    delta=model(torch.tensor(layout.features,dtype=torch.float32),layout.basis).numpy()[layout.track,layout.step]
    out=layout.base+delta*layout.signs[layout.track,None];require(np.isfinite(out).all(),'Nonfinite correction');return out
