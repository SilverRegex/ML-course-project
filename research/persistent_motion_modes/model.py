"""Conditional residual-step laws with a common stationary state distribution."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class MotionLaw(nn.Module):
    def __init__(self, mean, scale):
        super().__init__()
        self.register_buffer('center', mean); self.register_buffer('scale', scale)
        self.register_buffer('bases', torch.tensor([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]]))
        self.embed=nn.Linear(len(mean),64);self.readout=nn.Linear(64,4+4*3*2)
        nn.init.zeros_(self.readout.weight);nn.init.zeros_(self.readout.bias)

    def forward(self,x,horizon):
        raw=self.readout(F.silu(self.embed((x-self.center)/self.scale)))
        t=torch.arange(1,int(horizon.max())+1,device=x.device,dtype=x.dtype)
        u=(t[None,:]/horizon[:,None]).clamp(max=1.)
        b=torch.stack(((1-u)**2,2*u*(1-u),u*u),-1)
        change=torch.einsum('btr,bkrd->btkd',b,raw[:,4:].reshape(-1,4,3,2))
        emission=.1*(.1*t).clamp(max=1.)[None,:,None,None]*(self.bases[None,None]+4.*change.tanh())
        return raw[:,:4],emission


def mean_path(logits,emission):
    return (logits.double().softmax(-1)[:,None,:,None]*emission.double()).sum(2).cumsum(1)


def log_likelihood(logits,emission,positions,horizon,rho):
    """Return the log density of each valid residual path, in physical yard units."""
    if rho not in (0.,.85) or emission.shape[:2]!=positions.shape[:2] or positions.shape[-1]!=2 or emission.shape[2:]!=(logits.shape[-1],2) or not ((horizon>=1)&(horizon<=positions.shape[1])).all():
        raise ValueError('Invalid state law, residual path, or horizon')
    t=torch.arange(1,positions.shape[1]+1,device=positions.device,dtype=torch.float64)
    mask=t<=horizon[:,None];y=positions.double().masked_fill(~mask[...,None],0.);step=y-F.pad(y[:,:-1],(0,0,1,0))
    sig=.015+.008*t;mu=emission.double().masked_fill(~mask[...,None,None],0.)
    logpdf=-.5*((step[:,:,None]-mu)/sig[None,:,None,None]).square().sum(-1) - 2*sig.log()[None,:,None]-math.log(2*math.pi)
    lp=logits.double().log_softmax(-1)
    if rho==0.:
        return torch.logsumexp(lp[:,None]+logpdf,-1).masked_fill(~mask,0.).sum(1)
    # A transition is either persistence or a fresh draw from pi. This computes the
    # full K-state forward recursion in O(T*K), without enumerating full paths.
    alpha=lp+logpdf[:,0];stay,reset=math.log(rho),math.log1p(-rho)
    for i in range(1,len(t)):
        pred=torch.logaddexp(alpha+stay,torch.logsumexp(alpha,-1,keepdim=True)+reset+lp)
        alpha=torch.where(mask[:,i,None],pred+logpdf[:,i],alpha)
    return torch.logsumexp(alpha,-1)
