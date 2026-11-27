"""Finite-horizon positive-definite trajectory optimization with implicit first derivatives."""
import ctypes
from functools import lru_cache
from pathlib import Path

import torch
from torch import nn
from torch.autograd.function import once_differentiable

HERE=Path(__file__).resolve().parent
OUT=HERE.parents[1]/'runtime/optimal_control'

@lru_cache(maxsize=1)
def kernel():
    lib=ctypes.CDLL(str(OUT/'band.so')); ptr=ctypes.c_void_p
    lib.forward.argtypes=[ctypes.c_int,ctypes.c_int]+[ptr]*6; lib.forward.restype=ctypes.c_int
    lib.backward.argtypes=[ctypes.c_int,ctypes.c_int]+[ptr]*10; lib.backward.restype=None
    return lib

class BandedBridge(torch.autograd.Function):
    @staticmethod
    def forward(ctx, targets, endpoint, weights, horizon):
        if targets.ndim!=4 or targets.shape[2:]!=(4,2): raise ValueError('Expected [track,frame,4,2] targets')
        b,h=targets.shape[:2]
        if endpoint.shape!=(b,2) or weights.shape!=(b,6) or horizon.shape!=(b,) or horizon.dtype!=torch.int64:
            raise ValueError('Invalid bridge input shapes or horizon type')
        if any(x.device.type!='cpu' for x in (targets,endpoint,weights,horizon)): raise ValueError('CPU kernel required')
        if len({x.dtype for x in (targets,endpoint,weights)})!=1 or targets.dtype not in (torch.float32,torch.float64):
            raise ValueError('Use matching floating inputs')
        y,e,w=[x.double().contiguous() for x in (targets,endpoint,weights)]; n=horizon.contiguous()
        band=y.new_zeros(b,h,4); path=y.new_zeros(b,h,2)
        rc=kernel().forward(b,h,*(x.data_ptr() for x in (n,y,e,w,band,path)))
        if rc: raise ValueError(f'Invalid horizon, cost or SPD pivot (code {rc})')
        ctx.save_for_backward(n,y,e,w,band,path); ctx.dtype=targets.dtype
        return path.to(ctx.dtype)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        n,y,e,w,band,path=ctx.saved_tensors
        z=grad.to(torch.float64,copy=True,memory_format=torch.contiguous_format)
        dy,de,dw=[torch.zeros_like(x) for x in (y,e,w)]
        kernel().backward(*path.shape[:2],*(x.data_ptr() for x in (n,y,e,w,band,path,z,dy,de,dw)))
        return dy.to(ctx.dtype),de.to(ctx.dtype),dw.to(ctx.dtype),None


def solve(goals,terminal,weights,v0,a0,horizon):
    # Move contributions of the fixed historical positions to the RHS of each
    # difference row. Frame one is index zero in all the following arrays.
    t=.1*torch.arange(1,goals.shape[1]+1,dtype=goals.dtype)[None,:,None]; decay=torch.exp(-t/.35)
    velocity=.1*(v0[:,None]+.35*a0[:,None]*(1-decay))
    acceleration=.01*a0[:,None]*decay
    jerk=torch.zeros_like(velocity)
    pm1=-.1*v0; pm2=-.2*v0+.01*a0
    acceleration=acceleration.clone(); acceleration[:,0]-=pm1
    jerk[:,0]=pm2-3*pm1
    if goals.shape[1]>1: jerk[:,1]=pm1
    return BandedBridge.apply(torch.stack([goals,velocity,acceleration,jerk],2), terminal,weights,horizon)


def interpolate(coeff,h,capacity):
    k=coeff.shape[1]; coeff=torch.cat([torch.zeros_like(coeff[:,:1]),coeff],dim=1)
    tau=(k*torch.arange(1,capacity+1,dtype=coeff.dtype)[None]/h[:,None]).clamp_max(k)
    i=tau.long(); b=torch.arange(len(h))[:,None]
    return torch.lerp(coeff[b,i],coeff[b,(i+1).clamp_max(k)],(tau-i)[...,None])


class Decoder(nn.Module):
    def __init__(self,inputs,arm):
        super().__init__()
        if arm not in ('direct','solver'): raise ValueError('Unknown arm')
        self.arm=arm
        self.net=nn.Sequential(nn.Linear(inputs,128),nn.SiLU(),nn.Linear(128,18))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self,features,proposal,horizon,velocity,acceleration):
        raw=self.net(features).tanh(); cap=proposal.shape[1]
        if self.arm=='direct':
            path=proposal+interpolate(3*raw.reshape(-1,9,2),horizon,cap)
            return path.masked_fill((torch.arange(cap)[None]>=horizon[:,None])[...,None],0.)
        goal=proposal+interpolate(3*raw[:,:10].reshape(-1,5,2),horizon,cap)
        terminal=proposal[torch.arange(len(horizon)),horizon-1]+3*raw[:,10:12]
        weights=raw.new_tensor([1.,1.,.5,4.,6.,2.])*torch.exp(2*raw[:,12:])
        return solve(goal,terminal,weights,velocity,acceleration,horizon)
