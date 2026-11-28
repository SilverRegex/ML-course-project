"""A horizon-specific Haar covariance and an exact Gaussian score in physical coordinates."""
from collections import deque

import numpy as np
import torch
from torch.nn import functional as F


def haar(h):
    if type(h) is not int or not 1 <= h <= 48:
        raise ValueError('Expected a tracking horizon between one and 48 frames')
    rows = [np.full(h, h**-.5)]
    queue = deque([(0,h)])
    while queue:
        left,right = queue.popleft()
        if right-left < 2:continue
        mid=(left+right)//2; a=mid-left; b=right-mid
        row=np.zeros(h);row[left:mid]=np.sqrt(b/(a*(a+b)));row[mid:right]=-np.sqrt(a/(b*(a+b)))
        rows.append(row);queue.extend(((left,mid),(mid,right)))
    return np.stack(rows)


def estimate(standardized, horizon):
    if standardized.ndim!=3 or standardized.shape[2]!=2 or horizon.shape!=(len(standardized),) or not np.isin(horizon,range(1,49)).all():
        raise ValueError('Expected standardized 2D training paths with known valid lengths')
    states={}
    for h in range(1,49):
        w=haar(h);z=standardized[horizon==h,:h];n=len(z)
        if not np.isfinite(z).all():raise ValueError('Invalid observed training residual')
        c=np.einsum('kt,ntd->nkd',w,z,optimize=True);power=(np.square(c).sum(axis=0)+64)/(n+64)
        r=[]
        for d in range(2):
            k=(w.T*power[:,d])@w;sd=np.sqrt(np.diag(k));mat=.5*(k/sd[:,None]/sd[None,:]+np.eye(h)) if n else np.eye(h)
            r.append(mat)
        states[h]=(n,power,np.stack(r))
    return states


def tables(states, coordinate=False):
    p=np.zeros((49,2,48,48));ld=np.zeros((49,2))
    for h,(_,_,corr) in states.items():
        r=np.broadcast_to(np.eye(h),corr.shape) if coordinate else corr
        for d in range(2):
            L=np.linalg.cholesky(r[d]);inv=np.linalg.solve(L,np.eye(h));p[h,d,:h,:h]=inv.T@inv;ld[h,d]=2*np.log(np.diag(L)).sum()
    return torch.from_numpy(p),torch.from_numpy(ld)


def gaussian(mean,raw,target,h,scale,precision,logdet):
    """Score sum of track-axis NLLs divided by total observed coordinate count."""
    if mean.shape!=raw.shape or target.shape!=mean.shape or mean.shape[1:]!=(48,2) or h.shape!=(len(mean),) or not ((h>0)&(h<=48)).all():raise ValueError('Invalid trajectory shape or horizon')
    mask=torch.arange(48,device=h.device)[None,:]<h[:,None]
    mu=mean.double().masked_fill(~mask[...,None],0.); y=target.double().masked_fill(~mask[...,None],0.); rv=raw.double().masked_fill(~mask[...,None],0.)
    sigma=(F.softplus(rv)+.001).sqrt()*scale.double();z=((mu-y)/sigma).transpose(1,2).unsqueeze(-1)
    q=(z.transpose(-1,-2)@(precision[h]@z)).sum(); jac=sigma[mask].log().sum();return (.5*(q+logdet[h].sum())+jac)/(2*mask.sum())
