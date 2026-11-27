"""Checks for cutoff causality, assignment identity, motion units and fold exclusion."""
import numpy as np
import torch

from contexts import FEATURE_DIM,scene_context
from fit import DefenderHead
from routes import assign,continue_routes,features,fit_ridges,historical_examples


def test_tie_and_missing_runner_preserve_assignment_identity():
    defenders=np.array([[0.,0.],[3.,0.]])
    runners=np.array([[-1.,0.],[1.,0.]])
    ids=np.array([9,3]);picked,ties=assign(defenders,runners,ids)
    assert ids[picked].tolist()==[3,3] and ties==1
    rev,ntie=assign(defenders,runners[::-1],ids[::-1]);np.testing.assert_array_equal(ids[::-1][rev],ids[picked]);assert ntie==1
    scene=(np.array([],int),np.empty((0,4,2)),np.array([1,2]),np.repeat(defenders[:,None],4,axis=1),1.,3)
    arms,sel,_,_=scene_context(scene,np.zeros((2,3,2)),None)
    np.testing.assert_array_equal(sel,[-1,-1]);assert arms['learned'].shape==(6,FEATURE_DIM)
    head=DefenderHead()
    with torch.no_grad():
        head.network[-1].bias.fill_(1.)
        delta=head(torch.from_numpy(arms['learned']),torch.ones(6),torch.zeros(6,dtype=torch.bool))
    assert delta.count_nonzero()==0


def test_prefix_only_features_and_strict_interior_labels():
    rng=np.random.default_rng(8);xy=rng.normal(size=(2,22,2));changed=xy.copy();changed[:,2:]+=31
    a=list(historical_examples([(17,xy)]))[0];b=list(historical_examples([(17,changed)]))[0]
    np.testing.assert_array_equal(a[1],b[1]);assert not np.array_equal(a[2],b[2]);assert a[2].shape==(2,12,2)
    changed=xy.copy();changed[:,-1]=np.nan
    for pair in zip(historical_examples([(17,xy)]),historical_examples([(17,changed)]),strict=True):
        for first,second in zip(*pair,strict=True):np.testing.assert_array_equal(first,second)


def test_velocity_yards_per_second_and_extrapolation_and_stationary_fallback():
    t=np.arange(15)*.1;xy=(np.array([32.,4.])+t[:,None]*np.array([3.,-1.]))[None]
    d=features(xy)[0].shape[-1];w=np.zeros((12,d,2));w[:,0,0]=np.linspace(.1,.5,12)
    cv,learned=continue_routes(xy,w,24);np.testing.assert_allclose(cv[0],np.arange(1,25)[:,None]*.1*np.array([3.,-1.]),atol=1e-12)
    np.testing.assert_allclose(learned[:,23],learned[:,11]+(learned[:,11]-learned[:,8])/.3*1.2)
    for pred in continue_routes(xy[:,:1],w,24):assert np.count_nonzero(pred)==0


def test_held_game_labels_cannot_change_its_predictor():
    rng=np.random.default_rng(44);histories=[(i,rng.normal(size=(10,40,2)).cumsum(1)) for i in range(4)]; folds={i:i for i in range(4)}
    original,_=fit_ridges(histories,folds); changed=list(histories);changed[0]=(0,histories[0][1].copy());changed[0][1][:,10:]+=8.
    altered,_=fit_ridges(changed,folds)
    np.testing.assert_array_equal(original[0],altered[0]);assert not np.allclose(original[4],altered[4])
