"""A conditional distribution over learned changes of motion, in the release velocity frame."""
import numpy as np
import torch
from torch import nn

K=16


def axes(velocity):
    speed=np.linalg.norm(velocity,axis=-1,keepdims=True)
    along=np.divide(velocity,np.maximum(speed,1.));along[speed[:,0]<1]=[1.,0.]
    return np.stack((along,np.column_stack((-along[:,1],along[:,0]))),axis=-1)


def knots(xy,starts,lengths):
    """Interpolate packed release-relative paths, including the zero at frame zero."""
    t=lengths[:,None]*(np.arange(1,5)/4.);lo=np.floor(t).astype(int);hi=np.ceil(t).astype(int)
    def at(k): return np.where(k[...,None]>0,xy[starts[:,None]+np.maximum(k-1,0)],0.)
    return at(lo)*(1.-(t-lo)[...,None])+at(hi)*(t-lo)[...,None]


def weights(clock,lengths):
    phase=4.*clock/lengths
    return torch.as_tensor(np.maximum(1.-np.abs(phase[:,None]-np.arange(1,5)),0.),dtype=torch.float32)


class Head(nn.Module):
    def __init__(self,mean,sd):
        super().__init__();self.register_buffer('mean',mean);self.register_buffer('sd',sd)
        self.hidden=nn.Linear(len(mean),96);self.final=nn.Linear(96,K*9)
        nn.init.zeros_(self.final.weight);nn.init.zeros_(self.final.bias)

    def forward(self,x,centers,logprior):
        z=self.final(torch.nn.functional.silu(self.hidden((x-self.mean)/self.sd))).reshape(-1,K,9)
        logits=logprior+z[...,0];p=logits.softmax(-1);p0=logprior.softmax(-1)
        delta=2.*z[...,1:].tanh();cond=centers-(p0[...,None]*centers).sum(1)[:,None]+delta
        mean=((p-p0)[...,None]*centers+p[...,None]*delta).sum(1)
        return mean.reshape(-1,4,2),cond.reshape(-1,K,4,2),logits
