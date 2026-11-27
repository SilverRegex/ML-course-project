import numpy as np
import pytest

from experiment import ANGLES,matrix,rotate,restored,rd


@pytest.mark.parametrize('left',[False,True])
def test_rotation_and_restoration_in_physical_yards(left):
    rng=np.random.default_rng(5);m=rng.uniform(3,30,(3,7,6)).astype('float32');m[...,4:]=rng.uniform(0,360,(3,7,2));ball=np.array([66.,19.],dtype='float32')
    sign=-1 if left else 1;release=(rd.serving.FIELD-m[:,-1,:2] if left else m[:,-1,:2]).astype('float64');p=rd.serving.Play(np.arange(3),np.array(rd.serving.ROLES[:3]),2,5,left,m,ball,release,ball,np.arange(10));dx=rng.normal(size=(2,5,2));scale=np.array([4.,.7]);shift=np.array([.31,-.23]);center=m[:,-1,:2].astype('float64').mean(0)
    for a in ANGLES:
        q=rotate(p,a);R=matrix(a)
        np.testing.assert_allclose(q.motion[:,-1,:2].mean(0),center,rtol=0,atol=3e-6)
        np.testing.assert_allclose(q.ball-q.motion[0,0,:2],(ball-m[0,0,:2])@R.T,rtol=0,atol=6e-6)
        heading=lambda v:np.stack((np.cos(np.deg2rad(v.astype(float))),np.sin(np.deg2rad(v.astype(float)))),axis=-1)
        np.testing.assert_allclose(heading(q.motion[...,4:]),heading(m[...,4:])@R.T,rtol=0,atol=8e-7)
        np.testing.assert_array_equal(q.motion[...,2:4],m[...,2:4]); np.testing.assert_array_equal(q.ids,p.ids)
        mu=(dx@R.T-shift)/scale;np.testing.assert_allclose(restored(p,mu,a,scale,shift),release[:2,None]+sign*dx,rtol=0,atol=2e-14)
        assert (q is p)==(a==0)
