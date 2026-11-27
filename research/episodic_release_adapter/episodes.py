"""One support set per play and one query feature row per requested future frame."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNTIME = ROOT/'runtime/episodic_release_adapter'
SOURCE = ROOT/'runtime/origin_innovation/extraction'
PROTOCOL = '58a49b07df563db39c90ef3622b74e0be5efb718c60f1d4f09b6f2677270c1ab'
MANIFEST = '827e5006dcfe18f3bbcf87be9d5400348dc351722a22762c1d5dee22f40364ef'
ARMS = ('mean_support','observed_support')
KEYS = ['game_id','play_id','nfl_id','frame_id']
SUPPORT_COLS = [f'innov_{k}_{a}' for k in range(1,5) for a in 'xy']
COLS = KEYS + ['week','player_role','play_direction','horizon','eligible'] + [p+'_'+a for p in ('release','pred','earlier') for a in 'xy'] + SUPPORT_COLS


def require(ok, text):
    if not ok: raise ValueError(text)


def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def write_json(path,obj):
    with path.open('x') as f: f.write(json.dumps(obj,indent=2,allow_nan=False)+'\n')


def manifest():
    p=ROOT/'research/origin_innovation/extraction_manifest.json'
    require(sha(p)==MANIFEST and sha(HERE/'protocol.md')==PROTOCOL,'Source manifest or protocol changed')
    return json.loads(p.read_bytes())


def tensor(array): return torch.from_numpy(np.asarray(array,dtype=np.float32))


def spans(starts, sizes, indices):
    size=sizes[indices]; groups=np.repeat(np.arange(len(indices)),size)
    offsets=np.arange(len(groups))-np.repeat(size.cumsum()-size,size)
    return starts[indices][groups]+offsets,groups,offsets


@dataclass
class Episodes:
    frame: pd.DataFrame
    support: torch.Tensor
    errors: torch.Tensor
    query: torch.Tensor
    track_starts: np.ndarray
    track_sizes: np.ndarray
    row_starts: np.ndarray
    row_sizes: np.ndarray
    eligible: np.ndarray
    signs: np.ndarray

    def batch(self,indices):
        ix,group,slot=spans(self.track_starts,self.track_sizes,indices)
        rows,plays,_=spans(self.row_starts,self.row_sizes,indices)
        shape=(len(indices),int(self.track_sizes[indices].max()))
        sx=torch.zeros(*shape,4,7); e=torch.zeros(*shape,4,2);mask=torch.zeros(shape,dtype=torch.bool)
        sx[group,slot]=self.support[ix];e[group,slot]=self.errors[ix];mask[group,slot]=torch.from_numpy(self.eligible[indices][group])
        return rows,(sx,e,mask,self.query[rows],torch.from_numpy(plays))


def assemble(frame):
    f=frame[COLS].sort_values(KEYS,ignore_index=True)
    require(not f.duplicated(KEYS).any() and set(f.player_role)<= {'Targeted Receiver','Defensive Coverage'}
            and set(f.play_direction)<= {'left','right'},'Invalid forecast roster')
    tracks=f[f.frame_id.eq(1)].reset_index(drop=True);h=tracks.horizon.to_numpy(np.int64);idx=np.repeat(np.arange(len(h)),h)
    clock=f.frame_id.to_numpy(np.int64);start=np.r_[0,h.cumsum()[:-1]]
    require(len(idx)==len(f) and np.array_equal(f[KEYS[:3]].to_numpy(),tracks[KEYS[:3]].to_numpy()[idx])
            and np.array_equal(clock,np.arange(1,len(f)+1)-start[idx]),'Discontinuous query layout')
    sign=np.where(tracks.play_direction.eq('left'),-1.,1.)[:,None]
    role=tracks.player_role.eq('Targeted Receiver').to_numpy().astype(float)
    release=tracks[['release_x','release_y']].to_numpy();base=f[['pred_x','pred_y']].to_numpy();early=f[['earlier_x','earlier_y']].to_numpy()
    field=np.array([120.,53.3]);loc=(np.where(sign>0,release,field-release)-field/2)/(field/2)
    step=base-np.vstack((base[:1],base[:-1])); step[start]=base[start]-release
    endpoint=base[start+h-1];time=clock/10.
    query=np.column_stack((role[idx],time,h[idx]/20.,clock/h[idx],loc[idx],(base-release[idx])*sign[idx]/10,
                           step*sign[idx],(endpoint[idx]-base)*sign[idx]/10,(early-base)*sign[idx]/5))
    support=np.zeros((len(tracks),4,7));support[:,:,0]=role[:,None];support[:,:,1]=np.arange(1,5)/4.
    support[:,:,2]=h[:,None]/20.;support[:,:,3:5]=loc[:,None,:];support[:,:,5:7]=(step[start]*sign)[:,None,:]
    response=tracks[SUPPORT_COLS].to_numpy().reshape(-1,4,2)*sign[:,None,:]
    require(np.isfinite(query).all() and np.isfinite(response).all() and np.isfinite(support).all(),'Nonfinite observations')
    tg=tracks.groupby(KEYS[:2],sort=False);rs=f.groupby(KEYS[:2],sort=False).size().to_numpy();ts=tg.size().to_numpy()
    require(tg.eligible.nunique().eq(1).all() and np.array_equal(f.eligible.to_numpy(),tracks.eligible.to_numpy()[idx]),'Mixed support eligibility')
    return Episodes(f,tensor(support),tensor(response),tensor(query),np.r_[0,ts.cumsum()[:-1]],ts,np.r_[0,rs.cumsum()[:-1]],rs,
                    tg.eligible.first().to_numpy(bool),sign[idx])


class ReleaseAdapter(nn.Module):
    def __init__(self,means):
        super().__init__()
        self.register_buffer('role_means',means.clone())
        self.design=nn.Sequential(nn.Linear(7,16),nn.SiLU(),nn.Linear(16,8))
        self.head=nn.Sequential(nn.Linear(14,24),nn.SiLU(),nn.Linear(24,10))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)

    def forward(self,sx,errors,mask,query,play,observed):
        design=.5*self.design(sx).tanh().reshape(*sx.shape[:-1],2,4)
        role=sx[...,0]*2-1
        fixed=torch.zeros_like(design);fixed[...,0,0]=1;fixed[...,1,1]=1;fixed[...,0,2]=role;fixed[...,1,3]=role
        a=((fixed+design)*sx[...,1,None,None]*mask[:,:,None,None,None]).flatten(1,3)
        y=errors if observed else self.role_means[sx[:,:,0,0].long()]
        y=y.masked_fill(~mask[:,:,None,None],0.).reshape(len(sx),-1,1)
        n=(8*mask.sum(1)).clamp_min(1).reshape(-1,1,1)
        at=a.transpose(1,2); gram=at@a/n+.05*torch.eye(4,device=a.device)
        state=torch.linalg.solve(gram,at@y/n).squeeze(-1)
        out=self.head(query)
        change=out[:,:2]+(out[:,2:].reshape(-1,2,4)*state[play,None,:]).sum(-1)
        corr=.5*query[:,1:2]*change.tanh()*mask.any(1)[play,None]
        return corr,state
