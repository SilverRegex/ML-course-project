import numpy as np
import pytest
from research.kinematic_reconciliation.solver import reconcile


def measurements(x,prev):
    steps=np.diff(np.vstack((np.zeros(2),x)),axis=0)
    accel=np.diff(np.vstack((prev,steps)),axis=0)
    return np.stack((x,steps,accel))


@pytest.mark.parametrize('h',[1,2,17,48])
def test_measured_motion_on_truncated_grid(h):
    rng=np.random.default_rng(35); x=rng.normal(size=(h,2)).cumsum(axis=0);prev=np.array([-.4,.3]);v=np.exp(rng.normal(size=(3,h,2)));y=measurements(x,prev);pred,err=reconcile(y,v,prev,check_normal=True);np.testing.assert_allclose(pred,x,rtol=1e-12,atol=1e-12);assert err<1e-11


def test_one_step_precision_and_acceleration_boundary():
    y=np.array([[[1.,4.]],[[3.,-2.]],[[8.,5.]]]);v=np.array([[[3.,.1]],[[.5,2]],[[7.,1.3]]]);p=np.array([-2.,3.]);z=y.copy();z[2,0]+=p;expected=(z/v).sum(0)/(1/v).sum(0);got,_=reconcile(y,v,p);np.testing.assert_allclose(got,expected)
    with pytest.raises(ValueError,match='positive'):reconcile(y,v*0,p)
