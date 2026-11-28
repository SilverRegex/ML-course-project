"""Reconcile a single track's physical position, step, and step-change forecasts."""
from functools import lru_cache

import numpy as np
from scipy.linalg import solve_triangular


@lru_cache(maxsize=48)
def design(horizon):
    if not 1 <= horizon <= 48:
        raise ValueError('Expected 1 to 48 requested frames')
    identity=np.eye(horizon); difference=identity-np.eye(horizon,k=-1)
    design=np.vstack((identity,difference,difference@difference))
    design.flags.writeable=False
    return design


def reconcile(means,variances,previous,*,check_normal=False):
    """Arrays have shape [3,H,2], ordered position, first and second differences."""
    y=np.array(means,dtype=np.float64,copy=True); var=np.asarray(variances,dtype=np.float64); last=np.asarray(previous,dtype=np.float64)
    if y.ndim!=3 or y.shape[0]!=3 or y.shape[-1]!=2 or var.shape!=y.shape or last.shape!=(2,):
        raise ValueError('Expected three matched H-by-2 means/variances and a previous step')
    if not (np.isfinite(y).all() and np.isfinite(last).all() and np.isfinite(var).all() and (var>0).all()):
        raise ValueError('Finite moments and strictly positive variances required')
    h=y.shape[1]; A=design(h);y[2,0]+=last
    scale=var.reshape(3*h,2).T**-.5  # [axis, observation]
    M=scale[:,:,None]*A;rhs=y.reshape(3*h,2).T*scale
    q,r=np.linalg.qr(M,mode='reduced');v=np.einsum('aki,ak->ai',q,rhs)
    x=np.stack([solve_triangular(r[i],v[i],lower=False,check_finite=False) for i in (0,1)],axis=1)
    discrepancy=0.
    if check_normal:
        other=np.stack([np.linalg.solve(m.T@m,m.T@b) for m,b in zip(M,rhs,strict=True)],axis=1)
        discrepancy=float(abs(x-other).max())
        if discrepancy>1e-7:raise ArithmeticError('Physical reconciliation failed independent solve')
    return x,discrepancy
