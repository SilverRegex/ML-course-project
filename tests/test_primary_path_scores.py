"""Check what the primary scores elicit, not just whether they produce a scalar."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from nfl_primary_path_scores import inertial_path_bregman, joint_scene_energy


def fixture():
    rng = torch.Generator().manual_seed(43)
    gen = lambda *dims: torch.randn(*dims, generator=rng, dtype=torch.float64)
    a, b, p = gen(2,2,3,2), gen(2,2,3,2), gen(2,2,3,2)
    mask = torch.tensor([[[1,0,1],[1,1,0]],[[0,0,0],[1,1,1]]],dtype=torch.bool)
    return a, b, p, mask, gen(2,2,2)


def test_asymmetric_bregman_elicits_mean_and_not_median():
    a,b,guess,mask,vel = fixture()
    prob=.8; mu=(prob*a+(1-prob)*b).requires_grad_(); score=lambda y,z: inertial_path_bregman(z,y,mask,vel)
    risk=lambda z: prob*score(a,z)+(1-prob)*score(b,z)
    assert abs(score(a,b)-score(b,a))>1e-5
    assert score(mu,guess)>0
    torch.testing.assert_close(risk(guess)-risk(mu),score(mu,guess),rtol=1e-12,atol=1e-13)
    torch.testing.assert_close(torch.autograd.grad(risk(mu),mu)[0],torch.zeros_like(mu),rtol=0,atol=2e-14)
    assert risk(mu)<risk(a)


def test_energy_distinguishes_joint_routes_with_identical_marginal_coordinates_and_mean():
    mask=torch.ones(1,2,1,dtype=torch.bool)
    def scene(x,y):return torch.tensor([[[[x,0.]],[[y,0.]]]],dtype=torch.float64)
    # Both players go left or both go right, never opposite. Both proposed
    # laws have identical per-player marginal distributions and point forecasts.
    a,b=scene(1,1),scene(-1,-1)
    correct=torch.stack((a,b),dim=1); wrong=torch.stack((scene(1,-1),scene(-1,1)),dim=1)
    logits=torch.zeros(1,2,dtype=torch.float64,requires_grad=True)
    risk=lambda x: .5*(joint_scene_energy(x,logits,a,mask)+joint_scene_energy(x,logits,b,mask))
    torch.testing.assert_close(correct.mean(1),wrong.mean(1))
    assert risk(wrong)>risk(correct)>0
    torch.testing.assert_close(torch.autograd.grad(risk(correct),logits)[0],torch.zeros_like(logits),rtol=0,atol=1e-14)


@pytest.mark.parametrize('which',['bregman','energy'])
def test_poisoned_padding_and_empty_track_have_no_gradient(which):
    a,b,guess,mask,vel=fixture()
    a,b,guess=[x.masked_fill(~mask[...,None],float('nan')) for x in (a,b,guess)]
    if which=='bregman':
        p=guess.requires_grad_();valid=mask[...,None].expand_as(p)
        loss=inertial_path_bregman(p,a,mask,vel.masked_fill(~mask.any(-1)[...,None],float('nan')))
    else:
        p=torch.stack((guess,b),dim=1).requires_grad_();valid=mask[:,None,...,None].expand_as(p)
        loss=joint_scene_energy(p,torch.zeros(2,2),a,mask)
    grad,=torch.autograd.grad(loss,p)
    assert torch.isfinite(loss) and torch.isfinite(grad).all() and (grad[~valid]==0).all() and grad[valid].abs().sum()>0
    with pytest.raises(ValueError):
        poisoned=a.clone();poisoned[mask]=float('nan')
        if which=='bregman':inertial_path_bregman(guess,poisoned,mask,vel)
        else:joint_scene_energy(p,torch.zeros(2,2),poisoned,mask)


def test_inertial_anchor_cancels_uniform_extra_velocity_and_preserves_timestamps():
    a,b,_,mask,v=fixture(); extra=torch.tensor([3.,-2.]);t=torch.arange(1,4,dtype=torch.float64)[:,None]/10
    loss=inertial_path_bregman(a,b,mask,v)
    torch.testing.assert_close(loss,inertial_path_bregman(a+t*extra,b+t*extra,mask,v+extra))


def test_coincident_modes_have_finite_gradient_and_no_diversity_bonus():
    a,_,_,mask,_=fixture(); modes=a[:,None].expand(-1,3,-1,-1,-1).clone().requires_grad_()
    value=joint_scene_energy(modes,torch.zeros(2,3),a,mask)
    assert value == 0
    assert torch.autograd.grad(value,modes)[0].eq(0).all()
