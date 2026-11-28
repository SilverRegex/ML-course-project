import math
import numpy as np
import pytest
import torch
from torch.nn import functional as F
from research.route_spectrum.likelihood import haar,estimate,tables,gaussian


def test_haar_keeps_the_real_clock_and_norm():
    for h in range(1,49):
        w=haar(h);np.testing.assert_allclose(w@w.T,np.eye(h),rtol=0,atol=2e-15);x=np.sin(np.arange(h)*.91);np.testing.assert_allclose(np.sum((w@x)**2),x@x,rtol=2e-15,atol=1e-15)
    with pytest.raises(ValueError):haar(0)


def test_track_likelihood_and_gradients_against_distribution():
    rng=np.random.default_rng(713);lens=np.array([1,3,3,5,5,5]);z=rng.normal(size=(len(lens),48,2))
    for i,h in enumerate(lens):z[i,h:]=np.nan
    st=estimate(z,lens);np.testing.assert_array_equal(st[7][2][0],np.eye(7));sd=torch.tensor([1.2,2.3],dtype=torch.double)
    for h in lens:
        assert np.linalg.eigvalsh(st[h][2]).min()>=.5-1e-12;np.testing.assert_allclose(np.diagonal(st[h][2],axis1=1,axis2=2),1.)
    h=torch.tensor([3,1]);n=2;y=torch.from_numpy(rng.normal(size=(2,48,2)));mu=y.clone()+.6;v=torch.from_numpy(rng.normal(size=(2,48,2)));m=torch.arange(48)[None,:]<h[:,None]
    for a in (mu,v,y):a[~m]=float('nan')
    mu.requires_grad_();v.requires_grad_()
    for identity in (False,True):
        p,ld=tables(st,identity);loss=gaussian(mu,v,y,h,sd,p,ld);bs=[]
        for i,k in enumerate(h.tolist()):
            for j in range(2):
                R=torch.eye(k,dtype=torch.double) if identity else torch.from_numpy(st[k][2][j]);sig=(F.softplus(v[i,:k,j])+.001).sqrt()*sd[j];cov=sig[:,None]*R*sig[None,:];dist=torch.distributions.MultivariateNormal(mu[i,:k,j],covariance_matrix=cov);bs.append(-dist.log_prob(y[i,:k,j])-.5*k*math.log(2*math.pi))
        ref=sum(bs)/(2*h.sum());torch.testing.assert_close(loss,ref);a=torch.autograd.grad(loss,(mu,v));b=torch.autograd.grad(ref,(mu,v));
        for u,t in zip(a,b,strict=True):torch.testing.assert_close(u,t,rtol=1e-12,atol=1e-12);assert u[~m].count_nonzero()==0 and u.isfinite().all()
