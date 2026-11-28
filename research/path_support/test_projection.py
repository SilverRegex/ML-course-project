import numpy as np
from scipy.optimize import minimize

from research.path_support.project import solve


def test_simplex_projection_against_constrained_optimizer_including_singular_faces():
    random=np.random.default_rng(927)
    a=random.normal(size=(48,12,4));a[::3,:,2]=a[::3,:,1];a[1::3,:,:]=np.arange(4)[None,None,:]
    y=random.normal(size=(48,12));y[0]=a[0,:,0];y[1]=a[1].mean(1)
    g=a.swapaxes(1,2)@a;b=(a.swapaxes(1,2)@y[...,None])[...,0];w,v=solve(g,b)
    for A,Y,W in zip(a,y,w,strict=True):
        loss=lambda p: np.square(A@p-Y).sum()
        out=minimize(loss,np.full(4,.25),jac=lambda p:2*A.T@(A@p-Y),method='SLSQP',bounds=[(0.,1.)]*4,constraints=[dict(type='eq',fun=lambda p:p.sum()-1,jac=lambda p:np.ones(4))],options=dict(ftol=1e-12,maxiter=500))
        assert out.success;np.testing.assert_allclose(loss(W),loss(out.x),rtol=2e-9,atol=1e-11)
    assert v<1e-8
