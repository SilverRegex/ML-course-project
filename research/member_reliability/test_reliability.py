import numpy as np
from scipy.optimize import minimize_scalar

from experiment import gatefit,minimum,weight


def test_segment_floor_agrees_with_independent_scalar_optimization():
    rng=np.random.default_rng(31);i=rng.normal(size=(42,2));g=i+rng.normal(size=i.shape);y=rng.normal(size=i.shape)
    groups=np.repeat(np.arange(6),7);g[:7]=i[:7];y[7:14]=i[7:14]+2*(g[7:14]-i[7:14]);y[14:21]=i[14:21]-(g[14:21]-i[14:21])
    ss=0.
    for k in np.unique(groups):
        ix=groups==k
        def loss(w):return np.square(i[ix]+w*(g[ix]-i[ix])-y[ix]).sum()
        r=minimize_scalar(loss,method='bounded',bounds=(0.,1.),options={'xatol':1e-12})
        ss+=min(loss(0),loss(1),r.fun)
    np.testing.assert_allclose(minimum(y,i,g,groups),np.sqrt(ss/i.size),atol=1e-12,rtol=0)


def test_ridge_has_closed_form_constant_and_excludes_held_rows():
    x=np.array([[1.],[2.],[500.] ]);v=np.array([1.,3.,1000.]);u=np.array([.25,.75,-900.]);take=np.array([True,True,False]);rec=gatefit(x,v,u,take,0)
    np.testing.assert_allclose(weight(rec,x),.5+1/4.8);r=gatefit(x,v,u,take,1);x[2]=10000;u[2]=9000;assert gatefit(x,v,u,take,1)==r
