"""Compare the compressed estimator with an explicit frame-level objective."""
import numpy as np
from study import apply, basis, normal_equations, track_design


def test_grouped_ridge_matches_explicit_physical_ensemble_fit():
    rng=np.random.default_rng(31);h=np.array([1,4,3,4,2,3]);st=np.r_[0,np.cumsum(h)[:-1]]
    x=rng.normal(size=(len(h),5));keep=np.array([True,False,True,True,False,True]);target=rng.normal(size=(sum(h),4))
    xx,xy=normal_equations(x,h,st,keep,target)
    rows=np.concatenate([np.arange(st[j],st[j]+h[j]) for j in np.flatnonzero(keep)])
    d=np.concatenate([np.einsum('ta,b->tab',basis(h[j]),x[j]).reshape(h[j],-1) for j in np.flatnonzero(keep)])
    np.testing.assert_allclose(xx,d.T@d,atol=1e-14);np.testing.assert_allclose(xy,d.T@target[rows],atol=1e-14)
    co=np.linalg.solve(xx+.2*np.eye(len(xx)),xy)
    state={'p_coef':co.reshape(3,5,4),'p_mean':np.zeros(4),'p_scale':np.ones(4)};f=rng.normal(size=(3,4))
    dense=np.stack([np.kron(basis(3),np.r_[v,1][None,:])@co for v in f]);np.testing.assert_allclose(apply(state,'p',f,3),dense,atol=1e-14)
    i,g,y,c=rng.normal(size=(4,17,2));np.testing.assert_allclose(np.square((i+g+c)/2-y),np.square(c-(2*y-i-g))/4,atol=1e-14)


def test_disagreement_uses_own_horizon_and_attack_direction():
    h=np.array([2,1]);st=np.array([0,2]);d=np.array([[1,3],[4,5],[7,8]]);x=np.array([[17],[18]])
    got=track_design(x,d,np.array([1,-1]),h,st);np.testing.assert_array_equal(got[:,0],x[:,0]);np.testing.assert_array_equal(got[0,1:].reshape(6,2),d[[0,1,1,1,1,1]]);np.testing.assert_array_equal(got[1,1:].reshape(6,2),np.tile(-d[2],(6,1)))
