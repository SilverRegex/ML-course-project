import numpy as np
import pytest
import torch
from nfl_route_history import landmark_histories
from nfl_route_clock import RouteClockModel
from nfl_champion import ChampionModel
from nfl_leading_objectives import leading_objective


def view(x, receiver=1):
    return landmark_histories(x,np.array([33.,18.]),receiver,np.zeros(4),np.ones(4))


def test_fractional_times_shared_with_receiver_and_distance_fallback():
    # Player 0 waits then runs; receiver moves at constant speed the entire time.
    t=np.arange(39);x=np.zeros((3,39,2));x[0,:,0]=np.maximum(t-20,0);x[1,:,0]=t;x[2,:,1]=.01*t
    z=view(x);q=np.arange(0,39,2);np.testing.assert_allclose(z[0,:,2],x[1,q,0]-x[0,q,0])
    # The receiver's unnormalized x equals physical time. Recover that time from
    # both independently interpolated offsets; solve phase analytically on each side.
    progress=np.linspace(0,1,20);u=np.where(progress<=10/38,76*progress,(2*progress+20/18)/(1/38+1/18));focal=np.maximum(u-20,0)
    np.testing.assert_allclose(z[0,:,4],33-focal,atol=2e-6);np.testing.assert_allclose(z[0,:,6],u-focal,atol=2e-6)
    np.testing.assert_array_equal(z[2,:,:4],z[2,:,4:]);np.testing.assert_allclose(z[1,:,:4],z[1,:,4:],atol=1e-6);np.testing.assert_array_equal(z[:3,-1,:4],z[:3,-1,4:]);assert not z[3:].any()


def test_causal_window_order_and_padding():
    rng=np.random.default_rng(710);x=rng.normal(size=(4,64,2));z=view(x);x[:,:-39]=np.nan;np.testing.assert_array_equal(view(x),z)
    short=view(x[:,-7:]);assert not short[:,:-7].any();np.testing.assert_array_equal(short[:4,-1],z[:4,-1])
    ix=[3,0,2,1];np.testing.assert_array_equal(view(x[ix],3)[:4],z[ix]);bad=x.copy();bad[0,-3]=np.nan
    with pytest.raises(ValueError):view(bad)


def test_gaussian_control_and_observation_only_replay():
    kw=dict(hidden_dim=16,heads=2,feature_multiplier=4,decoder_dim=4,layers=1,horizon=6)
    torch.manual_seed(440);m=RouteClockModel(clock='time',**kw).eval();ref=ChampionModel(**kw).eval();ref.load_state_dict(m.state_dict());dyn=torch.randn(2,3,20,10);hist=torch.cat((dyn[...,4:8],torch.randn_like(dyn[...,4:8])),-1)
    b=dict(dynamic=dyn,static=torch.randn(2,3,12),player_mask=torch.ones(2,3,dtype=torch.bool),route_landmarks=hist,target=torch.randn(2,3,6,2),auxiliary_target=torch.randn(2,3,6,4),target_mask=torch.ones(2,3,6,dtype=torch.bool));mse=leading_objective(ref(b),b,kind='gaussian')['loss'];assert torch.equal(m.training_objective(b)['loss'],mse)
    state=m(b)['mean'];b['target'].fill_(float('nan'));assert torch.equal(m(b)['mean'],state)
    with pytest.raises(ValueError):RouteClockModel(clock='random',**kw)
