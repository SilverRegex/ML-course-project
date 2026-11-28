import numpy as np
import torch

from common import check
from model import FilterChampion, histories
from nfl_route_history import landmark_histories


def form(positions, ball=(0.,0.), receiver=0):
    return histories(positions,ball,receiver,np.zeros(4),np.ones(4))


def test_clocks_and_hidden_spike():
    for size in (2,11,20,26,39,52):
        clock=np.arange(size)
        path=np.stack((clock*.13+3.,clock*-2.+7.),-1)
        positions=np.stack((path,np.zeros_like(path),2*path))
        bands=form(positions)
        assert np.max(abs(bands[...,4:]))<1e-11
        assert not bands[3:].any() and not bands[:,:max(20-size,0)].any()
        ref=landmark_histories(positions,np.zeros(2),0,np.zeros(4),np.ones(4))
        np.testing.assert_array_equal(bands[...,:4],ref[...,:4])
    positions=np.zeros((2,39,2)); positions[1,35,0]=4.
    bands=form(positions)
    assert np.abs(bands[...,:4]).max()<1e-12 and np.abs(bands[...,8:]).max()<1e-12
    assert abs(bands[1,16,4]+4)<1e-12 and abs(bands[1,16,6]+4)<1e-12
    positions[1,:,0]=np.arange(39)**2
    bands=form(positions)
    np.testing.assert_allclose(bands[...,4:8],bands[...,8:],atol=1e-11)


def test_symmetries_and_time_reference():
    rng=np.random.default_rng(113); positions=rng.normal(size=(4,30,2)); ball=np.array([2.,5.]); base=form(positions,ball,2)
    times=np.linspace(0,29,20); native=np.arange(10,30)
    offsets=np.concatenate((ball-positions,positions[2]-positions),axis=2)
    for player in range(4):
        for axis in range(4):
            coarse=np.interp(times,np.arange(30),offsets[player,:,axis]); delta=offsets[player,native,axis]-np.interp(native,times,coarse)
            np.testing.assert_allclose(delta,base[player,:,4+axis],atol=4e-7)
    np.testing.assert_allclose(form(positions+[9,30],ball+[9,30],2),base,atol=2e-6)
    for matrix in (np.array([[0,-1],[1,0]]),np.diag([1,-1])):
        altered=form(positions@matrix,ball@matrix,2)
        np.testing.assert_allclose(altered.reshape(22,20,6,2),base.reshape(22,20,6,2)@matrix,atol=3e-6)
    order=[3,2,0,1];np.testing.assert_array_equal(form(positions[order],ball,1)[:4],base[order])


def test_mask_and_open_gradient():
    torch.manual_seed(7); length=torch.tensor([[True]*20,[False]*11+[True]*9]);active=torch.tensor([[True,True,False],[True,True,True]])
    batch=dict(dynamic=torch.randn(2,3,20,10),static=torch.randn(2,3,12),player_mask=active,history_mask=length,bands=torch.randn(2,3,20,12))
    valid=active[...,None]&length[:,None]; dirty={**batch,'bands':batch['bands'].masked_fill(~valid[...,None],torch.nan)}
    for arm in ('innovation','slow_proxy'):
        model=FilterChampion(arm).eval();model.detail[-1].weight.data.normal_(0,.001)
        output=model(batch)['mean'];torch.testing.assert_close(model(dirty)['mean'],output,atol=0,rtol=0)
        output.square().mean().backward();check(all(param.grad.abs().sum()>0 for param in model.detail.parameters()),'Detail gradient')
