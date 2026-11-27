"""Monotone clock changes on an existing finite polyline, followed by bounded continuation."""
from itertools import product
import numpy as np

GRID=np.array([(0.,0.)]+[p for p in product((-.35,-.175,0.,.175,.35),repeat=2) if p!=(0.,0.)])


def clock(h,pair):
    s=np.arange(1,h-9,dtype=np.float64); q=(h-10)/2
    return 10+s+np.clip(pair[0]*np.minimum(s,q)+pair[1]*np.maximum(s-q,0),-3,3)


def retime(path,pair,extend=True):
    """path [tracks,H,2] begins at frame 1. Return the samples for frames 11:H."""
    h=path.shape[1]
    if h<=10: return path[:,10:].copy()
    t=clock(h,pair); sample=t.clip(1,h)-1; lower=sample.astype(int); frac=(sample-lower)[None,:,None]
    pos=path[:,lower]+frac*(path[:,np.minimum(lower+1,h-1)]-path[:,lower])
    if extend and np.any(t>h):
        start=max(10,h-3);step=(path[:,-1]-path[:,start-1])/(h-start)
        step=step/np.maximum(1.,np.linalg.norm(step,axis=-1,keepdims=True))  # <=1 yard/frame
        pos+=np.maximum(t-h,0)[None,:,None]*step[:,None]
    return pos


def fit_ridge(x,target):
    center=x.mean(0);scale=x.std(0).clip(1e-6);z=(x-center)/scale; intercept=target.mean(0)
    coef=np.linalg.solve(z.T@z+.10*len(z)*np.eye(z.shape[1]),z.T@(target-intercept))
    return center,scale,intercept,coef


def choose(x,norm,model):
    mu,sd,ic,beta=model;cross=((x-mu)/sd@beta+ic)*np.sqrt(norm)
    return np.argmax(2*cross-norm,axis=1)


def shuffled(choice,h,seed):
    bins=np.digitize(h,[16,21,31]);result=choice.copy();rng=np.random.default_rng(seed)
    for b in np.unique(bins):
        ids=np.flatnonzero(bins==b);result[ids]=choice[rng.permutation(ids)]
        assert np.array_equal(np.sort(result[ids]),np.sort(choice[ids]))
    return result
