"""Monotone crossing probabilities and physical mean of a finite residual law."""
from pathlib import Path
import hashlib
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT/'runtime/ordinal_trajectory'
PROTOCOL = '45138f46cc3abed0bc0eb519fc62ce399c8679d2826b88624fd502f02252f01b'
CACHE_SHA = 'beed22c52fbb1d7240dfc89028db95c4b35c8323aae71f4dd09ccf25267a1f79'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def save_json(path,obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


def make_grid(resid):
    r = np.asarray(resid, dtype='float64').ravel()
    magnitude = np.abs(r)
    radius = np.quantile(magnitude,.995)
    extreme = magnitude[magnitude>radius].mean()
    positive = radius*(np.arange(1,17)/16.)**2
    center = np.r_[-positive[::-1],0.,positive]
    atoms = np.r_[-extreme,center,extreme]
    cuts = np.r_[-radius,(center[1:]+center[:-1])/2,radius]
    mirrored = np.sort(np.r_[-r,r]); count = len(mirrored)-np.searchsorted(mirrored,cuts,side='right')
    p = (count+.5)/(len(mirrored)+1)
    logits = np.log(p)-np.log1p(-p)
    assert len(cuts)==34 and np.all(np.diff(atoms)>0) and np.all(np.diff(cuts)>0)
    return dict(atoms=atoms.tolist(),cuts=cuts.tolist(),init_logits=logits.tolist(),radius_yards=float(radius),tail_atom_yards=float(extreme))


def representation(grid,resid):
    r=np.asarray(resid,dtype='float64').ravel(); cuts=np.array(grid['cuts']); atoms=np.array(grid['atoms'])
    index=np.searchsorted(cuts,r,side='left'); err=atoms[index]-r; tails=(index==0)|(index==len(atoms)-1)
    return dict(coordinates=len(r),rmse_yards=float(np.sqrt(np.mean(err**2))),bias_yards=float(err.mean()),
                tail_fraction=float(tails.mean()),tail_count=int(tails.sum()),tail_mse_contribution=float(np.sum(err[tails]**2)/len(r)),
                interior_mse_contribution=float(np.sum(err[~tails]**2)/len(r)),tail_conditional_rmse=float(np.sqrt(np.mean(err[tails]**2))))


class OrdinalReadout(nn.Module):
    def __init__(self,grid):
        super().__init__()
        self.track=nn.Linear(269,64);self.frame=nn.Linear(67,64);self.output=nn.Linear(64,68)
        nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)
        for key in ('cuts','atoms','init_logits'):
            self.register_buffer(key,torch.tensor(grid[key],dtype=torch.float32))
        self.register_buffer('delta',self.atoms.diff())
        self.register_buffer('gaps',(-self.init_logits.diff()).clamp_min(1e-5))

    def forward(self,x,length):
        # Evaluate each requested coordinate only. Packed row order is track-major.
        track,t=torch.where(torch.arange(48)[None,:]<length[:,None])
        k=(t+1).float(); phase=k/length[track];time=torch.stack((k/48,phase,phase.square()),-1)
        hidden=torch.cat((F.silu(self.track(x))[track],time),dim=-1)
        raw=self.output(F.silu(self.frame(hidden))).unflatten(-1,(2,34))
        anchor=raw[...,:1]+self.init_logits[16]
        gaps=self.gaps*(3*torch.tanh(raw[...,1:]/3)).exp()
        left=anchor+gaps[...,:16].flip((-1,)).cumsum(-1).flip((-1,))
        right=anchor-gaps[...,16:].cumsum(-1)
        prob=torch.cat((left,anchor,right),-1).sigmoid()
        mean=self.atoms[0]+(prob*self.delta).sum(-1)
        return mean,prob,track,t

    def brier(self,p,r):
        events=(r[...,None]>self.cuts).to(p.dtype)
        return ((p-events).square()*self.delta).sum(-1)/(self.atoms[-1]-self.atoms[0])
