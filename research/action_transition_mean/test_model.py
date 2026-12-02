"""Numerical checks of the physical and statistical conventions used in the pilot."""
import inspect
import itertools

import numpy as np
import pytest
import torch

from research.action_transition_mean.model import (ActionHead, ARMS, K, displacement,
    measured_actions, occupancy_change, sequence_nll)
from research.motion_dictionary.model import axes


def test_exact_mean_and_gradient_by_enumerating_action_paths():
    torch.manual_seed(17)
    initial_logits = torch.randn(1, 3, dtype=torch.float64, requires_grad=True)
    transition_logits = torch.randn(1, 2, 3, 3, dtype=torch.float64, requires_grad=True)
    a, t = initial_logits.softmax(-1), transition_logits.softmax(-1)
    q = torch.randn(1, 3, 3, dtype=torch.float64).softmax(-1)
    centers = torch.randn(1, 3, 2, dtype=torch.float64)
    delta = occupancy_change(a, t, q)
    analytic = displacement(delta, centers, torch.tensor([8]))[0, :8]
    enumerated = torch.zeros_like(analytic)
    for seq in itertools.product(range(3), repeat=3):
        prob = a[0, seq[0]] * t[0, 0, seq[0], seq[1]] * t[0, 1, seq[1], seq[2]]
        action = centers[0, list(seq)] - q[0] @ centers[0]
        velocities = (action.repeat_interleave(3, 0)[:8]*.1).cumsum(0)
        enumerated = enumerated + prob*(velocities*.1).cumsum(0)
    torch.testing.assert_close(analytic, enumerated, atol=1e-14, rtol=1e-14)
    for g, ref in zip(torch.autograd.grad(analytic.square().sum(), (initial_logits, transition_logits), retain_graph=True),
                      torch.autograd.grad(enumerated.square().sum(), (initial_logits, transition_logits))):
        torch.testing.assert_close(g, ref, atol=1e-14, rtol=1e-13)


def test_previous_action_changes_future_marginal_and_position():
    initial = torch.tensor([[.8, .2]], dtype=torch.float64)
    q = torch.tensor([[[.5, .5], [.5,.5]]], dtype=torch.float64)
    matrix = torch.tensor([[[[.9,.1],[.2,.8]]]], dtype=torch.float64)
    equal_rows = matrix.mean(2, keepdim=True).expand_as(matrix)
    full = occupancy_change(initial, matrix, q)
    rank = occupancy_change(initial, equal_rows, q)
    torch.testing.assert_close((full+q)[0, 1], torch.tensor([.76,.24], dtype=torch.float64))
    torch.testing.assert_close((rank+q)[0, 1], torch.tensor([.55,.45], dtype=torch.float64))
    proto = torch.tensor([[[1.,0.],[-1.,0.]]], dtype=torch.float64)
    h = torch.tensor([5])
    gap = displacement(full,proto,h)-displacement(rank,proto,h)
    torch.testing.assert_close(gap[0, :3], torch.zeros_like(gap[0, :3]))
    assert gap[0, 4, 0].item() == pytest.approx(.0126)
    assert gap[0, 5].count_nonzero() == 0


def test_time_varying_rank_one_reduces_to_independent_block_probabilities():
    torch.manual_seed(18)
    q = torch.randn(2, 4, 5).double().softmax(-1)
    p = torch.randn(2, 4, 5).double().softmax(-1)
    matrix = p[:, 1:, None, :].expand(-1,-1,5,-1)
    actual = occupancy_change(p[:, 0], matrix, q)
    torch.testing.assert_close(actual+q, p, atol=1e-15, rtol=1e-13)


@pytest.mark.parametrize('horizon', [[1,2], [3,4,5,6,7]])
def test_action_measurement_recovers_known_accelerations_and_partial_blocks(horizon):
    h = np.array(horizon)
    v = np.arange(2*len(h)).reshape(-1,2)*1.5+1.
    paths, actions = [], []
    for n, length in enumerate(h):
        velocity = v[n].copy()
        steps = []
        for t in range(length):
            ac = np.array([n+1, -(1+t//3)])
            if t % 3 == 0:
                actions.append(ac)
            velocity += .1*ac
            steps.append(.1*velocity)
        paths.append(np.cumsum(steps, axis=0))
    recovered, lengths = measured_actions(np.vstack(paths), v, h)
    np.testing.assert_array_equal(lengths.sum(1), h)
    np.testing.assert_allclose(recovered[lengths > 0], actions, rtol=0, atol=4e-13)


def test_heading_fallback_and_coordinate_round_trip():
    v = np.array([[0.,0.],[0.,.99],[0.,1.],[-3.,4.]])
    basis = axes(v)
    np.testing.assert_array_equal(basis[:2], np.stack([np.eye(2)]*2))
    np.testing.assert_array_equal(basis[2,:,0], [0.,1.])
    np.testing.assert_allclose(basis[3,:,0], [-.6,.8])
    local = np.einsum('ni,nij->nj', v, basis)
    np.testing.assert_allclose(np.einsum('ni,nji->nj', local, basis), v, atol=1e-14)


@pytest.mark.parametrize('arm', ARMS)
def test_initial_physical_identity_label_free_signature_and_padding(arm):
    torch.manual_seed(31)
    head = ActionHead(torch.zeros(4), torch.ones(4), arm)
    assert list(inspect.signature(head.forward).parameters) == ['x','horizon','logprior','centers']
    x, h = torch.randn(3,4), torch.tensor([2,8,4])
    prior, centers = torch.randn(3,3,K).log_softmax(-1), torch.randn(3,K,2)
    pred, *_ = head(x, h, prior, centers)
    assert pred.count_nonzero() == 0
    with torch.no_grad():
        head.transition.bias.copy_(torch.randn(K*K))
        head.initial.bias.copy_(torch.randn(K))
    forecast, i, tr = head(x, h, prior, centers)
    poisoned = prior.clone()
    poisoned[0, 1:] = torch.nan
    poisoned[2, 2:] = torch.inf
    actual, _, _ = head(x, h, poisoned, centers)
    torch.testing.assert_close(actual, forecast, rtol=0, atol=0)
    assert actual[0, 2:].count_nonzero() == 0
    assert actual[2, 4:].count_nonzero() == 0
    if arm == 'rank_one':
        torch.testing.assert_close(tr[:,:,0], tr[:,:,1], rtol=0, atol=0)
    else:
        assert not torch.equal(tr[:,:,0], tr[:,:,1])
    labels = torch.tensor([[1,-99,200], [4,3,1], [2,3,-2]])
    loss = sequence_nll(i, tr, labels, h)
    reference = -sum(i.log_softmax(-1)[n, labels[n,0]] for n in range(3))
    for n, b in [(1,0),(1,1),(2,0)]:
        reference -= tr.log_softmax(-1)[n,b,labels[n,b],labels[n,b+1]]
    torch.testing.assert_close(loss, reference)
    (loss+forecast.square().sum()).backward()
    assert all(torch.isfinite(p.grad).all() for p in head.parameters())


def test_singleton_block_has_only_initial_likelihood():
    head = ActionHead(torch.zeros(2), torch.ones(2), 'state_dependent')
    h = torch.tensor([1,3])
    _, logit, transition = head(torch.zeros(2,2), h, torch.zeros(2,1,K), torch.ones(2,K,2))
    observed = sequence_nll(logit, transition, torch.zeros(2,1,dtype=torch.long), h)
    assert observed.item() == pytest.approx(2.*np.log(K))
