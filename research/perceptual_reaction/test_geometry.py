"""Analytic tests of proposed geometry, reaction delay and orientation independence."""
import numpy as np
import pytest
import torch

from geometry import features, wrapped
from fit import Reaction


def fixture():
    time=np.arange(11)*.1
    p=np.stack((50+2*time,25-time+.25*time**2),-1)[None]
    return p,np.array([[40.,28.]]),np.array([[59.,21.]]),np.array([10]),np.array([80.])


def nonzero(mode):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(12)
        model=Reaction(mode).eval()
        with torch.no_grad():
            model.gate[-1].weight.normal_(0,.15);model.response[-1].weight.normal_(0,.15)
        return model


def test_wrapped_bearing_derivative_and_elevation_in_yards():
    np.testing.assert_allclose(np.rad2deg(wrapped(np.deg2rad([-358,358,360,-360]))),[2,-2,0,0],atol=1e-13)
    # Observer faces +x (NFL 90 degrees). Relative azimuth crosses +179 to -179 degrees.
    bearing=np.deg2rad([178.,179.,-179.,-178.]);rel=10*np.stack((np.cos(bearing),np.sin(bearing)),-1)
    p=-rel[None];zeros=np.zeros((1,2));h=np.array([3]);o=np.array([90.]);_,g=features(p,zeros,zeros,h,o,True)
    np.testing.assert_allclose(np.rad2deg(g['bearing'][0]),np.rad2deg(bearing),atol=1e-12)
    np.testing.assert_allclose(np.rad2deg(g['bearing_rate'][0]),[0,10,20,10],atol=1e-11)
    np.testing.assert_allclose(g['elevation'][0,[0,-1]],np.arctan2([.3,-.7],10),atol=1e-14)
    np.testing.assert_allclose(g['elevation_rate'][:,1:],np.diff(g['elevation'])/.1)


@pytest.mark.parametrize('matrix', [np.diag([-1.,1.]),np.diag([1.,-1.]),np.array([[0.,-1.],[1.,0.]])])
@pytest.mark.parametrize('mode', ['control','view'])
def test_transformed_release_orientation_and_covariant_correction(matrix,mode):
    p,q,l,h,o=fixture();offset=np.array([8.2,3.9]); heading=np.stack((np.sin(np.deg2rad(o)),np.cos(np.deg2rad(o))),-1)@matrix.T
    ori=np.rad2deg(np.arctan2(heading[:,0],heading[:,1]));x,a=features(p,q,l,h,o,True)
    y,b=features(p@matrix.T+offset,q@matrix.T+offset,l@matrix.T+offset,h,ori,True)
    np.testing.assert_allclose(wrapped(b['bearing']-np.linalg.det(matrix)*a['bearing']),0,atol=1e-12)
    np.testing.assert_allclose(b['bearing_rate'],np.linalg.det(matrix)*a['bearing_rate'],atol=1e-12)
    np.testing.assert_allclose(a['elevation'],b['elevation'],atol=1e-12)
    net=nonzero(mode)
    with torch.no_grad():
        d1,g1=net(torch.from_numpy(x));d2,g2=net(torch.from_numpy(y))
    np.testing.assert_allclose(g1,g2,atol=1e-7);np.testing.assert_allclose(d2,d1.numpy()@matrix.T,atol=2e-7)
    assert d1.count_nonzero()>0


def test_delay_matches_analytic_and_gate_excludes_current_and_previous_frame():
    x=torch.zeros((1,7,24)); x[...,23]=2.;x[...,22]=.5
    model=Reaction('view');_,g=model(x)
    torch.testing.assert_close(g[0],1-torch.exp(-.1*torch.arange(-1.,6.).clamp_min(0)),rtol=0,atol=1e-7)
    x[:,2,23]=10.;_,other=model(x)
    torch.testing.assert_close(g[:,:4],other[:,:4],rtol=0,atol=0);assert other[0,4]>g[0,4]


@pytest.mark.parametrize('mode', ['control','view'])
def test_changing_later_proposed_positions_cannot_change_earlier_response(mode):
    p,q,l,h,o=fixture();after=p.copy();after[:,6:]+=np.array([10.,-7.]);net=nonzero(mode)
    x=features(p,q,l,h,o);y=features(after,q,l,h,o)
    np.testing.assert_array_equal(x[:,:5],y[:,:5]);assert not np.array_equal(x[:,5:],y[:,5:])
    da,ga=net(torch.from_numpy(x));db,gb=net(torch.from_numpy(y));torch.testing.assert_close(da[:,:5],db[:,:5],atol=0,rtol=0)
    torch.testing.assert_close(ga[:,:7],gb[:,:7],atol=0,rtol=0)


def test_degenerate_azimuth_and_missing_facing_and_control_excludes_all_view_info():
    p,q,l,h,o=fixture();p[:,1]=q+(l-q)*.1
    x,g=features(p,q,l,h,o,True); missing=features(p,q,l,h,np.array([np.nan]));flip=features(p,q,l,h,o+180)
    assert np.isfinite(x).all() and g['bearing_rate'][0,1]==0 and g['bearing_rate'][0,2]==0
    np.testing.assert_array_equal(missing[...,8:12],0);np.testing.assert_array_equal(missing[...,22],1)
    net=nonzero('control')
    for variant in (flip,missing):
        for a,b in zip(net(torch.from_numpy(x)),net(torch.from_numpy(variant)),strict=True):
            torch.testing.assert_close(a,b,rtol=0,atol=0)
