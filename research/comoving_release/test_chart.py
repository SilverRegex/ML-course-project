from types import SimpleNamespace
from dataclasses import dataclass
import numpy as np
import pytest
from chart import chart,drift

@dataclass
class Play:
    motion:np.ndarray;ball:np.ndarray;landing:np.ndarray;targets:int;horizon:int;left:bool

@pytest.mark.parametrize('left',[True,False])
def test_chord_velocity_and_event_geometry(left):
    u=np.array([3.,4.]);t=np.arange(-4,1)*.1;m=np.zeros((3,5,6));m[..., :2]=np.stack([p+np.outer(t,u) for p in ([8,7],[10,12],[2,90])]);m[...,2]=5;m[...,4]=np.rad2deg(np.arctan2(4,3));m[...,5]=317;m[-1,:,:2]+=np.outer(t,[8,-3]);ball=np.array([30,40]);land=np.array([120,53.3])-ball if left else ball;play=Play(m,ball,land,2,20,left);copy=m.copy();c=chart(play,drift(play));np.testing.assert_allclose(drift(play),u);np.testing.assert_allclose(c.motion[0,:,:2],np.tile([8,7],(5,1)),atol=1e-12);np.testing.assert_allclose(c.motion[:2,:,2],0,atol=1e-12);np.testing.assert_equal(c.motion[...,5],m[...,5]);np.testing.assert_equal(m,copy);np.testing.assert_equal(c.motion[:,-1,:2],m[:,-1,:2]);np.testing.assert_allclose(c.ball,ball-2*u);np.testing.assert_allclose(c.landing,land-(1-2*left)*2*u);np.testing.assert_allclose(c.motion[0,:,:2]-c.motion[2,:,:2],m[0,:,:2]-m[2,:,:2]);

def test_cap_and_short_prefix():
    m=np.zeros((1,2,6));m[0,1,0]=4.;p=SimpleNamespace(motion=m,targets=1);np.testing.assert_array_equal(drift(p),[7,0]);p.motion=m[:,:1];
    with pytest.raises(ValueError):drift(p)
