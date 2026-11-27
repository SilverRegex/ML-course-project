"""Smooth phase-gated residual and matched exposure schedules."""
import numpy as np
import torch
from torch import nn


class Head(nn.Module):
    def __init__(self,width):
        super().__init__(); self.hidden=nn.Linear(width,48);self.output=nn.Linear(48,8)
        nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)

    def forward(self,x,basis):
        coeff=1.5*self.output(torch.nn.functional.silu(self.hidden(x))).reshape(-1,4,2).tanh()
        return torch.bmm(basis,coeff)


def basis_at(t,duration,onset):
    u=(t/duration).clamp(0,1);a=(t-onset).clamp_min(0)
    return torch.stack(((1-u)**3,3*u*(1-u)**2,3*u.square()*(1-u),u**3),-1)*(a.square()/(a+.5))[...,None]


def basis_table():
    lengths=torch.arange(1,49,dtype=torch.float64)[:,None,None]*.1
    clock=torch.arange(1,49,dtype=torch.float64)[None,None,:]*.1
    start=torch.arange(11,dtype=torch.float64)[None,:,None]*.1
    return basis_at(clock,lengths,start).float()


def selection(arm,h,defender,pi,starts,gen):
    active=np.ones(len(h),dtype=bool);onset=np.zeros(len(h),dtype=int);count=h.copy()
    if arm=='shared':return active,onset,count
    d=defender & (h>10)
    if arm=='specialist':return d,np.full(len(h),10),np.maximum(h-10,0)
    if arm!='matched':raise ValueError(arm)
    active[:]=False;count=np.maximum(h-10,0)
    for j in np.flatnonzero(np.bincount(pi,weights=d)):
        ids=np.arange(starts[j],starts[j+1]); selected=gen.choice(ids,size=d[ids].sum(),replace=False)
        active[selected]=True;onset[selected]=gen.integers(0,11,size=len(selected))
    if not np.array_equal(np.bincount(pi,weights=active*count),np.bincount(pi,weights=d*count)):
        raise ValueError('Mismatched row exposure by play')
    return active,onset,count
