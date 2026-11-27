import numpy as np
from scipy.optimize import minimize
from solve import solve


def test_quadratic_simplex_against_independent_optimizer():
    rng=np.random.default_rng(102);d=rng.normal(size=(7,30,10));d[:,:,0]=0;d[:,:,5]=d[:,:,4];d[0]=0
    g=d.transpose(0,2,1)@d;b=(d.transpose(0,2,1)@rng.normal(size=(7,30,1)))[...,0];w,diagnostic=solve(g,b);np.testing.assert_array_equal(w[0],np.eye(10)[0]);assert diagnostic['max_normalized_gap']<1e-7
    for i in range(1,7):
        reg=.1*g[i].diagonal().mean();a=g[i]+reg*np.eye(10);q=b[i]+reg*np.eye(10)[0];risk=lambda v:.5*v@a@v-q@v
        s=minimize(risk,np.eye(10)[0],jac=lambda v:a@v-q,bounds=[(0,1)]*10,constraints=[{'type':'eq','fun':lambda v:v.sum()-1,'jac':lambda v:np.ones(10)}],method='SLSQP',options={'ftol':1e-13,'maxiter':400})
        assert s.success and abs(risk(w[i])-risk(s.x))<1e-8
