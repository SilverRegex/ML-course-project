"""Observation/request boundaries and shared encoder numerical contracts."""

import copy

import pytest
import torch

from nfl_exploration_common import (ObservedPlayEncoder, displacement_to_mean,
                                    latest_geometry, observation_inputs,
                                    request_mask, validate_observations)


@pytest.fixture(scope='module', autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def batch():
    torch.manual_seed(27)
    b, p, t = 2, 3, 20
    return {'dynamic': torch.randn(b, p, t, 10), 'static': torch.randn(b, p, 12),
            'player_mask': torch.tensor([[True, True, False], [True, False, True]]),
            'history_mask': torch.tensor([[False] * 17 + [True] * 3, [False] * 19 + [True]]),
            'positions': torch.randn(b, p, t, 2) + torch.tensor([30., 20.]),
            'velocities': torch.randn(b, p, t, 2), 'orientation': torch.randn(b, p, t, 2),
            'ball': torch.tensor([[45., 23.], [60., 15.]]),
            'target_mean': torch.tensor([2., -.3]), 'target_std': torch.tensor([3., 2.]),
            'forecast_horizon': torch.tensor([4, 2]),
            'requested_player_mask': torch.tensor([[True, False, False], [False, False, True]])}


def test_observation_allowlist_excludes_future_labels_without_reading(batch):
    batch.update(target=object(), target_mask=object(), auxiliary_target=object(), unknown=object())
    inputs = observation_inputs(batch)
    assert not {'target', 'target_mask', 'auxiliary_target', 'unknown'} & inputs.keys()
    assert inputs['forecast_horizon'] is batch['forecast_horizon']


def test_optional_known_pass_timing_is_preserved_without_future_labels(batch):
    assert 'forecast_shift' not in observation_inputs(batch)
    batch['forecast_shift'] = torch.tensor([2, 0])
    batch['target'] = object()
    inputs = observation_inputs(batch)
    assert inputs['forecast_shift'] is batch['forecast_shift']
    assert 'target' not in inputs


def test_request_layout_uses_only_known_player_and_horizon(batch):
    expected = torch.zeros(2, 3, 7, dtype=torch.bool)
    expected[0, 0, :4] = True
    expected[1, 2, :2] = True
    torch.testing.assert_close(request_mask(batch, 7), expected, rtol=0, atol=0)
    batch['target_mask'] = torch.ones(2, 3, 7, dtype=torch.bool)
    torch.testing.assert_close(request_mask(batch, 7), expected, rtol=0, atol=0)


@pytest.mark.parametrize('invalid', ['padding', 'zero', 'capacity', 'dtype', 'empty'])
def test_invalid_requests_fail(batch, invalid):
    if invalid == 'padding':
        batch['requested_player_mask'][0, 2] = True
    elif invalid == 'zero':
        batch['forecast_horizon'][0] = 0
    elif invalid == 'capacity':
        batch['forecast_horizon'][0] = 8
    elif invalid == 'dtype':
        batch['forecast_horizon'] = batch['forecast_horizon'].float()
    else:
        batch['requested_player_mask'][0] = False
    with pytest.raises(ValueError):
        request_mask(batch, 7)


def test_poisoned_padding_and_latest_observed_geometry(batch):
    actual = copy.deepcopy(batch)
    observed = batch['player_mask'][..., None] & batch['history_mask'][:, None]
    for name in ('dynamic', 'positions', 'velocities', 'orientation'):
        actual[name][~observed] = torch.nan
    actual['static'][~batch['player_mask']] = torch.inf
    a, mask, _ = validate_observations(actual)
    b, _, _ = validate_observations(batch)
    for name in a:
        torch.testing.assert_close(a[name], b[name], rtol=0, atol=0)
    geometry, _, active = latest_geometry(actual)
    torch.testing.assert_close(active, mask)
    torch.testing.assert_close(geometry['positions'][mask], batch['positions'][:, :, -1][mask])


def test_encoder_permutation_repeat_and_zero_padded_gradients(batch):
    model = ObservedPlayEncoder(hidden_dim=16).cpu().eval()
    permutation = torch.tensor([2, 0, 1])
    permuted = copy.deepcopy(batch)
    for name in ('dynamic', 'static', 'player_mask', 'positions', 'velocities', 'orientation', 'requested_player_mask'):
        permuted[name] = batch[name][:, permutation]
    output = model(batch)
    repeated = model(batch)
    changed = model(permuted)
    for name in output:
        torch.testing.assert_close(output[name], repeated[name], rtol=0, atol=0)
        torch.testing.assert_close(changed[name], output[name][:, permutation], rtol=1e-5, atol=1e-6)
    batch['dynamic'] = batch['dynamic'].requires_grad_()
    model(batch)['context'].square().sum().backward()
    assert torch.isfinite(batch['dynamic'].grad).all()
    observed = batch['player_mask'][..., None] & batch['history_mask'][:, None]
    assert torch.count_nonzero(batch['dynamic'].grad[~observed]) == 0


def test_gapped_history_compacts_in_chronological_order(batch):
    model = ObservedPlayEncoder(hidden_dim=16, spatial=False).cpu().eval()
    first = copy.deepcopy(batch)
    second = copy.deepcopy(batch)
    first['history_mask'][:] = False
    second['history_mask'][:] = False
    first['history_mask'][:, [4, 10, 19]] = True
    second['history_mask'][:, [17, 18, 19]] = True
    for name in ('dynamic', 'positions', 'velocities', 'orientation'):
        values = first[name][:, :, [4, 10, 19]].clone()
        first[name].zero_()
        second[name].zero_()
        first[name][:, :, [4, 10, 19]] = values
        second[name][:, :, [17, 18, 19]] = values
    torch.testing.assert_close(model(first)['context'], model(second)['context'], rtol=0, atol=0)


def test_empty_history_has_no_context(batch):
    batch['history_mask'][:] = False
    output = ObservedPlayEncoder(hidden_dim=16).cpu().eval()(batch)
    assert not output['active'].any()
    assert torch.count_nonzero(output['context']) == 0
    assert torch.count_nonzero(output['history']) == 0


def test_physical_displacement_affine_center_applied_once(batch):
    zero = torch.zeros(2, 3, 5, 2)
    mean = displacement_to_mean(zero, batch)
    torch.testing.assert_close(mean, (-batch['target_mean'] / batch['target_std']).expand_as(mean))
    torch.testing.assert_close(mean * batch['target_std'] + batch['target_mean'], zero, atol=1e-7, rtol=0)
