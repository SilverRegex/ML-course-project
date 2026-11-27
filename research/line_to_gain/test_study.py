import numpy as np
import pytest
from study import known,situation_expectation,state_features,ridge_apply,ridge_fit


def test_nonlinear_line_features_are_marginalized_exactly_at_goal():
    sc=np.array([107.,40.,40.]);release=np.array([109.,45.,35.]);px=release+1;ball=release+2
    pr=np.zeros((3,12));pr[:,0]=.6;pr[:,11]=.4
    m=situation_expectation(pr,sc,release,px,ball)
    np.testing.assert_allclose(m,.6*state_features(0,sc,release,px,ball)+.4*state_features(11,sc,release,px,ball));assert m[0,1]==pytest.approx(.24)
    prior=np.full(12,1/12.);q=known(np.array([-1,0,11]),prior);np.testing.assert_array_equal(q[0],prior);assert q[2,11]==1


def test_expected_design_equals_mixture_of_whole_conditional_forecasts():
    rng=np.random.default_rng(94);N=25;w=rng.dirichlet(np.ones(12),size=N);s=np.tile(50.,N);v=s+rng.normal(size=N);z=situation_expectation(w,s,v,v+1,v+5);x=rng.normal(size=(N,4));b=np.arange(1,N+1)/N; y=rng.normal(size=(N,2));coef=ridge_fit(np.column_stack((x,z)),y,b);pred=ridge_apply(coef,np.column_stack((x,z)),b);mix=sum(w[:,k,None]*ridge_apply(coef,np.column_stack((x,state_features(k,s,v,v+1,v+5))),b) for k in range(12));np.testing.assert_allclose(pred,mix,atol=1e-12)
