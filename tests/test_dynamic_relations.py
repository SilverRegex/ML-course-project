"""CPU acceptance: mechanistic counterexamples, units and cached request masks.

These checks do not measure NFL accuracy. Existing-cache checks are opt-in;
the legacy synthetic optimizer check requires a separate explicit opt-in.
No CUDA query, device initialization, package install or real-data training.
"""

import hashlib
import json
import math
import os
import pickle
from collections.abc import Mapping
from pathlib import Path

import pytest
import torch

from nfl_dynamic_relations import (
    DynamicRelationsModel,
    _pair_features,
    build_dynamic_relations_model,
    dynamic_relations_objective,
)
from nfl_exploration_common import OBSERVATION_FIELDS, request_mask


COMMON_OUTPUTS = ('mean', 'raw_variance', 'auxiliary_mean', 'auxiliary_raw_variance')
PLAYER_FIELDS = ('dynamic', 'static', 'positions', 'velocities', 'orientation',
                 'player_mask', 'requested_player_mask', 'raw_motion')
HISTORY_FIELDS = ('dynamic', 'positions', 'velocities', 'orientation', 'raw_motion')


@pytest.fixture(scope='module', autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def isolated_rng():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(3107)
        yield


@pytest.fixture
def batch():
    b, p, t = 2, 4, 20
    angles = torch.randn(b, p, t)
    return {
        'dynamic': torch.randn(b, p, t, 10),
        'static': torch.cat((torch.eye(4)[None].expand(b, -1, -1),
                             torch.randn(b, p, 8)), -1),
        'positions': torch.randn(b, p, t, 2) * 5 + torch.tensor([40., 20.]),
        'velocities': torch.randn(b, p, t, 2) * 2,
        'orientation': torch.stack((angles.cos(), angles.sin()), -1),
        'raw_motion': torch.randn(b, p, t, 6),
        'player_mask': torch.tensor([[True, True, True, False],
                                     [True, False, True, False]]),
        'history_mask': torch.tensor([[False] * 15 + [True, False, True, True, True],
                                      [False] * 16 + [True, True, False, True]]),
        'ball': torch.tensor([[55., 25.], [48., 13.]]),
        'target_mean': torch.tensor([0.75, -1.25]),
        'target_std': torch.tensor([2., 5.]),
        'requested_player_mask': torch.tensor([[True, False, False, False],
                                              [False, False, True, False]]),
        'forecast_horizon': torch.tensor([5, 3]),
    }


def clone(batch):
    return {name: value.clone() for name, value in batch.items()}


def small_model(**kwargs):
    configuration = dict(hidden_dim=16, relation_dim=4, score_dim=4,
                         horizon=5, return_relations=True)
    configuration.update(kwargs)
    return build_dynamic_relations_model(**configuration).cpu().eval()


def compare(actual, expected, rtol=1e-5, atol=1e-6):
    assert actual.keys() == expected.keys()
    for name in actual:
        torch.testing.assert_close(actual[name], expected[name], rtol=rtol, atol=atol, msg=name)


def test_default_capacity_schema_and_shapes(batch):
    model = DynamicRelationsModel(return_relations=True).cpu().eval()
    parameter_count = sum(value.numel() for value in model.parameters())
    assert parameter_count <= 3_000_000
    assert model.encoder.projection.in_features == 22
    assert model.encoder.attention is None
    with torch.no_grad():
        outputs = model(batch)
    for name in COMMON_OUTPUTS:
        assert outputs[name].shape == (2, 4, 48, 4 if name.startswith('auxiliary') else 2)
        assert torch.isfinite(outputs[name]).all()
    assert outputs['relation_weights'].shape == (2, 4, 6, 48)
    assert outputs['observed_relation_state'].shape == (2, 4, 5, 16)
    assert all(value.device.type == 'cpu' for value in outputs.values())


def test_compact_pair_recurrence_at_22_players(batch):
    expanded = clone(batch)
    for name in PLAYER_FIELDS:
        value = batch[name][:, :1]
        expanded[name] = value.expand(-1, 22, *value.shape[2:]).clone()
    expanded['player_mask'][:] = True
    expanded['requested_player_mask'][:] = False
    expanded['requested_player_mask'][:, 0] = True
    model = small_model()
    shapes = []
    hook = model.relations.register_forward_pre_hook(
        lambda module, args: shapes.append(tuple(tuple(value.shape) for value in args)))
    try:
        with torch.no_grad():
            model(expanded)
    finally:
        hook.remove()
    assert shapes
    assert all(state == (2, 22, 23, 4) and features == (2, 22, 23, 22)
               and mask == (2, 22, 23) for state, features, mask in shapes)


def test_analytic_geometry_and_transform_channels():
    positions = torch.tensor([[[0., 0.], [3., 4.], [6., 8.]]])
    velocities = torch.tensor([[[0., 0.], [-3., -4.], [0., 0.]]])
    orientation = torch.tensor([[[1., 0.], [0., 1.], [0., 0.]]])
    roles = torch.tensor([[[1., 0., 0., 0.], [1., 0., 0., 0.], [0., 0., 0., 0.]]])
    clock = torch.tensor([[0.2, 0.3, 0.5]])
    features = _pair_features(positions, velocities, orientation, roles, clock)
    # The neighbor is exactly five yards away and approaches at five yards/s.
    expected = torch.tensor([3/25, 4/25, -0.3, -0.4, 5/25, 0.5,
                             3/25, 4/25, 0., 1., 0., 0., 0.,
                             1., 0., 0., 0., 1., 0., 0.2, 0.3, 0.5])
    torch.testing.assert_close(features[0, 0, 1], expected)
    assert features[0, 0, 2, 18] == 1  # Explicit ball flag.
    transformed = _pair_features(positions + torch.tensor([20., -7.]),
                                 velocities + torch.tensor([4., 9.]),
                                 orientation, roles, clock)
    torch.testing.assert_close(features, transformed)
    rotation = torch.tensor([[0., -1.], [1., 0.]])
    rotated = _pair_features(positions @ rotation.T, velocities @ rotation.T,
                             orientation @ rotation.T, roles, clock)
    torch.testing.assert_close(rotated[..., :2], features[..., :2] @ rotation.T)
    torch.testing.assert_close(rotated[..., 2:4], features[..., 2:4] @ rotation.T)
    torch.testing.assert_close(rotated[..., 4:], features[..., 4:])
    coincident = positions.clone().requires_grad_()
    result = _pair_features(coincident, velocities, orientation, roles, clock)
    result.square().sum().backward()
    assert torch.isfinite(coincident.grad).all()


def test_chronology_changes_relations_with_identical_history_mean_and_endpoint(batch):
    changed = clone(batch)
    # Only reorder observed historical geometry; final geometry and all encoded
    # source features remain identical. A mean/final-geometry-only pool fails.
    slots = torch.tensor([15, 17, 18])
    reversed_slots = slots.flip(0)
    for name in ('positions', 'velocities', 'orientation'):
        changed[name][0, 1, slots] = batch[name][0, 1, reversed_slots]
        torch.testing.assert_close(changed[name][0, 1, slots].mean(0),
                                   batch[name][0, 1, slots].mean(0))
        torch.testing.assert_close(changed[name][..., -1, :], batch[name][..., -1, :])
    # Exercise the full context residual here; separate tests cover cautious
    # gating, which can suppress small random-initialization differences.
    model = small_model(gate=False)
    with torch.no_grad():
        original = model(batch)
        actual = model(changed)
    assert not torch.allclose(original['observed_relation_state'][0, 0, 1],
                              actual['observed_relation_state'][0, 0, 1], atol=1e-7, rtol=1e-6)
    assert not torch.allclose(original['relation_weights'][0, 0, :, 0],
                              actual['relation_weights'][0, 0, :, 0], atol=1e-7, rtol=1e-6)
    assert not torch.allclose(original['mean'][0, 0], actual['mean'][0, 0], atol=1e-7, rtol=1e-6)
    for name in original:
        torch.testing.assert_close(original[name][1], actual[name][1], rtol=0, atol=0)


def test_neighbor_arrangement_changes_relations_at_fixed_centroid(batch):
    changed = clone(batch)
    changed['positions'][0, 1] += torch.tensor([10., -7.])
    changed['positions'][0, 2] -= torch.tensor([10., -7.])
    torch.testing.assert_close(changed['positions'][0, :3].mean(0),
                               batch['positions'][0, :3].mean(0))
    model = small_model()
    with torch.no_grad():
        original, actual = model(batch), model(changed)
    assert not torch.allclose(original['relation_weights'][0, 0], actual['relation_weights'][0, 0])


def test_missing_frames_do_not_advance_relation_or_history_states(batch):
    shifted = clone(batch)
    for row in range(2):
        source = batch['history_mask'][row].nonzero().flatten()
        destination = torch.arange(len(source)) * 2 + 1
        shifted['history_mask'][row] = False
        shifted['history_mask'][row, destination] = True
        for name in HISTORY_FIELDS:
            shifted[name][row] = float('nan')
            shifted[name][row, :, destination] = batch[name][row, :, source]
    model = small_model()
    calls = []
    hook = model.relations.register_forward_pre_hook(lambda module, args: calls.append(args[2].clone()))
    try:
        with torch.no_grad():
            actual = model(shifted)
    finally:
        hook.remove()
    with torch.no_grad():
        original = model(batch)
    compare(actual, original, rtol=0, atol=0)
    # No invocation is made on a globally missing history slot.
    assert len(calls) == int(shifted['history_mask'].any(0).sum()) + model.horizon - 1


@pytest.mark.parametrize('mode', ['dynamic', 'frozen', 'none'])
@pytest.mark.parametrize('pool', ['softmax', 'entmax'])
def test_player_permutation_and_repeatability(batch, mode, pool):
    permutation = torch.tensor([2, 0, 3, 1])
    changed = clone(batch)
    for name in PLAYER_FIELDS:
        changed[name] = changed[name][:, permutation]
    model = small_model(relation_mode=mode, pool=pool)
    with torch.no_grad():
        original, repeated, actual = model(batch), model(batch), model(changed)
    compare(repeated, original, rtol=0, atol=0)
    for name in COMMON_OUTPUTS:
        torch.testing.assert_close(actual[name], original[name][:, permutation], rtol=1e-5, atol=1e-6)
    node_order = torch.cat((permutation, torch.tensor([4, 5])))
    torch.testing.assert_close(actual['relation_weights'],
                               original['relation_weights'][:, permutation][:, :, node_order],
                               rtol=1e-5, atol=1e-6)
    pair_order = node_order[:-1]
    for name in ('observed_relation_state', 'final_relation_state'):
        torch.testing.assert_close(actual[name], original[name][:, permutation][:, :, pair_order])


def test_dynamic_updates_and_precise_frozen_control(batch):
    dynamic, frozen = small_model(), small_model(relation_mode='frozen')
    frozen.load_state_dict(dynamic.state_dict(), strict=True)
    with torch.no_grad():
        actual, fixed = dynamic(batch), frozen(batch)
    torch.testing.assert_close(actual['observed_relation_state'], fixed['observed_relation_state'], rtol=0, atol=0)
    for name in COMMON_OUTPUTS:
        torch.testing.assert_close(actual[name][:, :, 0], fixed[name][:, :, 0], rtol=0, atol=0)
    torch.testing.assert_close(fixed['final_relation_state'], fixed['observed_relation_state'], rtol=0, atol=0)
    torch.testing.assert_close(fixed['relation_weights'], fixed['relation_weights'][..., :1].expand_as(
        fixed['relation_weights']), rtol=0, atol=0)
    assert not torch.allclose(actual['final_relation_state'], actual['observed_relation_state'])
    assert not torch.allclose(actual['relation_weights'][..., 1:], fixed['relation_weights'][..., 1:])
    assert not torch.allclose(actual['mean'][..., 1:, :], fixed['mean'][..., 1:, :])


def test_future_relation_geometry_is_joint_predictions_and_event_time(batch):
    model = small_model()
    captured = []
    hook = model.relations.register_forward_pre_hook(lambda module, args: captured.append(args[1].detach().clone()))
    try:
        with torch.no_grad():
            output = model(batch)
    finally:
        hook.remove()
    first_future = captured[int(batch['history_mask'].any(0).sum())]
    physical_first = output['mean'][:, :, 0] * batch['target_std'] + batch['target_mean']
    predicted_position = batch['positions'][:, :, -1] + physical_first
    expected_relative = (predicted_position[:, None] - predicted_position[:, :, None]) / 25.
    torch.testing.assert_close(first_future[0, 0, 1, :2], expected_relative[0, 0, 1])
    ball_relative = (batch['ball'] - predicted_position[:, 0]) / 25.
    torch.testing.assert_close(first_future[:, 0, -1, :2], ball_relative)
    # Event time at the first update is 0.1 s elapsed; request duration is 0.5/0.3 s.
    expected_clock = torch.tensor([[0.02, 0.08, 0.10], [0.02, 0.04, 0.06]])
    torch.testing.assert_close(first_future[:, 0, -1, -3:], expected_clock)
    shorter = clone(batch)
    shorter['forecast_horizon'][:] = 2
    with torch.no_grad():
        shorter_output = model(shorter)
    assert not torch.allclose(output['final_relation_state'], shorter_output['final_relation_state'])


@pytest.mark.parametrize('mode', ['dynamic', 'frozen', 'none'])
@pytest.mark.parametrize('decoder', ['increments', 'direct'])
def test_poisoned_padding_and_added_players_are_excluded(batch, mode, decoder):
    poisoned = clone(batch)
    valid = batch['player_mask'][..., None] & batch['history_mask'][:, None]
    for name in HISTORY_FIELDS:
        poisoned[name] = poisoned[name].masked_fill(~valid[..., None], float('nan'))
    poisoned['static'] = poisoned['static'].masked_fill(~batch['player_mask'][..., None], float('inf'))
    snapshot = clone(poisoned)
    model = small_model(relation_mode=mode, decoder=decoder)
    with torch.no_grad():
        original, actual = model(batch), model(poisoned)
    compare(actual, original, rtol=0, atol=0)
    for name in snapshot:
        torch.testing.assert_close(poisoned[name], snapshot[name], equal_nan=True, rtol=0, atol=0)
    for name in PLAYER_FIELDS:
        shape = (2, 2, *batch[name].shape[2:])
        padding = (torch.zeros(shape, dtype=torch.bool) if batch[name].dtype == torch.bool
                   else torch.full(shape, float('nan')))
        poisoned[name] = torch.cat((poisoned[name], padding), 1)
    with torch.no_grad():
        extended = model(poisoned)
    for name in COMMON_OUTPUTS:
        torch.testing.assert_close(extended[name][:, :4], original[name], rtol=1e-5, atol=1e-6)
        assert torch.count_nonzero(extended[name][:, 4:]) == 0
    node_order = torch.tensor([0, 1, 2, 3, 6, 7])
    torch.testing.assert_close(extended['relation_weights'][:, :4, node_order],
                               original['relation_weights'], rtol=1e-5, atol=1e-6)
    assert torch.count_nonzero(extended['relation_weights'][:, :, 4:6]) == 0


@pytest.mark.parametrize('mode', ['dynamic', 'frozen', 'none'])
def test_empty_history_empty_play_and_singleton_ball(batch, mode):
    model = small_model(relation_mode=mode)
    for empty_field in ('history_mask', 'player_mask'):
        empty = clone(batch)
        empty[empty_field][:] = False
        empty['requested_player_mask'][:] = False
        for name in HISTORY_FIELDS + ('static', 'ball'):
            empty[name][:] = float('nan')
        with torch.no_grad():
            output = model(empty)
        assert all(torch.isfinite(value).all() and torch.count_nonzero(value) == 0
                   for value in output.values())
    single = clone(batch)
    single['player_mask'][:] = False
    single['player_mask'][:, 0] = True
    single['requested_player_mask'][:] = single['player_mask']
    with torch.no_grad():
        output = model(single)
    assert torch.count_nonzero(output['relation_weights'][..., :4, :]) == 0
    torch.testing.assert_close(output['relation_weights'][:, 0].sum(1), torch.ones(2, 5))
    assert (output['relation_weights'][:, 0, 4] > 0).all()  # Ball remains accessible.


@pytest.mark.parametrize('mode', ['dynamic', 'frozen', 'none'])
@pytest.mark.parametrize('gate', [True, False])
def test_exact_null_value_and_residual_identity(batch, mode, gate):
    model = small_model(relation_mode=mode, gate=gate, pool='entmax')
    with torch.no_grad():
        model.null_score.weight.zero_()
        model.null_score.bias.fill_(1000.)
    contexts = []
    pool_hook = model.value.register_forward_hook(lambda module, args, output: contexts.append(output.detach()))
    try:
        with torch.no_grad():
            output = model(batch)
    finally:
        pool_hook.remove()
    weights = output['relation_weights']
    assert torch.count_nonzero(weights[..., :-1, :]) == 0
    torch.testing.assert_close(weights[..., -1, :][batch['player_mask']], torch.ones(5, 5))
    state = torch.randn(2, 4, 16)
    zero_context = model._pool_context(state, torch.randn(2, 16), weights[..., 0], batch['player_mask'])
    assert torch.count_nonzero(zero_context) == 0
    torch.testing.assert_close(model._fuse_context(state, zero_context), state, rtol=0, atol=0)
    assert contexts and any(torch.count_nonzero(value) > 0 for value in contexts)


@pytest.mark.parametrize('mode', ['frozen', 'none'])
def test_ball_remains_accessible_in_controls(batch, mode):
    model = small_model(relation_mode=mode)
    changed = clone(batch)
    changed['ball'][0] += torch.tensor([15., -10.])
    with torch.no_grad():
        original, actual = model(batch), model(changed)
    assert not torch.allclose(original['mean'][0, 0], actual['mean'][0, 0])
    if mode == 'none':
        assert torch.count_nonzero(original['relation_weights'][..., :4, :]) == 0
        assert torch.count_nonzero(original['observed_relation_state']) == 0
        neighbor = clone(batch)
        neighbor['dynamic'][0, 1] += 20.
        neighbor['static'][0, 1] -= 10.
        neighbor['positions'][0, 1] += 100.
        with torch.no_grad():
            neighbor_output = model(neighbor)
        for name in COMMON_OUTPUTS:
            torch.testing.assert_close(neighbor_output[name][0, 0], original[name][0, 0], rtol=0, atol=0)


def test_controls_retain_strict_parameter_schema_and_all_features(batch):
    base = small_model()
    for mode in ('dynamic', 'frozen', 'none'):
        for decoder in ('increments', 'direct'):
            for gate in (True, False):
                model = small_model(relation_mode=mode, decoder=decoder, gate=gate)
                model.load_state_dict(base.state_dict(), strict=True)
                assert model.state_dict().keys() == base.state_dict().keys()
                differentiable = clone(batch)
                for name in ('dynamic', 'static'):
                    differentiable[name].requires_grad_()
                mean = model(differentiable)['mean'][0, 0].square().sum()
                mean.backward()
                # Each retained feature must have a real differentiable route.
                dynamic_gradient = differentiable['dynamic'].grad[0, 0].abs().sum(0)
                static_gradient = differentiable['static'].grad[0, 0].abs()
                assert (dynamic_gradient > 0).all()
                assert (static_gradient > 0).all()


@pytest.mark.parametrize('decoder', ['increments', 'direct'])
@pytest.mark.parametrize('autocast', [False, True])
def test_physical_accumulation_and_anisotropic_centering_once(batch, decoder, autocast):
    model = small_model(decoder=decoder)
    with torch.no_grad():
        model.motion_head[-1].weight.zero_()
        model.motion_head[-1].bias.zero_()
        model.motion_head[-1].bias[:2] = torch.tensor([0.125, -0.25])
    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16, enabled=autocast):
        output = model(batch)
    k = torch.arange(1, 6).float()[None, None, :, None]
    baseline = batch['velocities'][:, :, -1, None] * 0.1 * k
    residual = torch.tensor([0.125, -0.25]) * (k if decoder == 'increments' else 1.)
    expected_physical = baseline + residual
    expected_mean = (expected_physical - batch['target_mean']) / batch['target_std']
    expected_mean = expected_mean.masked_fill(~batch['player_mask'][:, :, None, None], 0.)
    assert output['mean'].dtype == torch.float32
    torch.testing.assert_close(output['mean'], expected_mean, rtol=1e-6, atol=1e-6)
    # Different metadata changes only normalization, not physical trajectories.
    alternate = clone(batch)
    alternate['target_mean'] = torch.tensor([-3., 2.])
    alternate['target_std'] = torch.tensor([7., 0.5])
    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16, enabled=autocast):
        other = model(alternate)
    recovered = other['mean'] * alternate['target_std'] + alternate['target_mean']
    torch.testing.assert_close(recovered[batch['player_mask']],
                               expected_physical[batch['player_mask']], rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(other['final_relation_state'], output['final_relation_state'], rtol=0, atol=0)


class PoisonLabels(Mapping):
    """Extra label keys exist but ANY read raises, rather than merely using NaNs."""

    def __init__(self, observations):
        self.observations = observations

    def __iter__(self):
        return iter((*self.observations, 'target', 'target_mask', 'auxiliary_target', 'auxiliary_mask'))

    def __len__(self):
        return len(self.observations) + 4

    def __getitem__(self, name):
        if name not in OBSERVATION_FIELDS:
            raise AssertionError(f'Forward attempted a label read: {name}')
        return self.observations[name]


@pytest.mark.parametrize('mode', ['dynamic', 'frozen', 'none'])
def test_no_label_forward_request_nodes_and_optional_metadata(batch, mode):
    model = small_model(relation_mode=mode)
    with torch.no_grad():
        original, poisoned = model(batch), model(PoisonLabels(batch))
    compare(poisoned, original, rtol=0, atol=0)
    changed = clone(batch)
    changed['requested_player_mask'][:] = batch['player_mask']
    with torch.no_grad():
        different_request = model(changed)
    compare(different_request, original, rtol=0, atol=0)
    assert torch.count_nonzero(original['mean'][0, 1]) > 0  # Unrequested real context player.
    optional = {name: value for name, value in batch.items()
                if name not in ('forecast_horizon', 'requested_player_mask')}
    full_duration = clone(batch)
    full_duration['forecast_horizon'][:] = 5
    with torch.no_grad():
        compare(model(optional), model(full_duration), rtol=0, atol=0)


def supervision(batch):
    labeled = clone(batch)
    labeled['target_mask'] = request_mask(batch, 5)
    labeled['auxiliary_mask'] = labeled['target_mask'].clone()
    labeled['target'] = torch.full((2, 4, 5, 2), float('nan'))
    labeled['auxiliary_target'] = torch.full((2, 4, 5, 4), float('nan'))
    labeled['target'][labeled['target_mask']] = torch.tensor([0.25, -0.75])
    labeled['auxiliary_target'][labeled['auxiliary_mask']] = torch.tensor([1., -0.5, 0.75, -1.25])
    return labeled


def test_analytic_gaussian_loss_and_zero_unsupervised_output_gradient(batch):
    labeled = supervision(batch)
    variance = 2.
    raw = math.log(math.expm1(variance - 1e-3))
    output = {
        'mean': torch.zeros(2, 4, 5, 2, requires_grad=True),
        'raw_variance': torch.full((2, 4, 5, 2), raw, requires_grad=True),
        'auxiliary_mean': torch.zeros(2, 4, 5, 4, requires_grad=True),
        'auxiliary_raw_variance': torch.full((2, 4, 5, 4), raw, requires_grad=True),
    }
    result = dynamic_relations_objective(output, labeled)
    primary = 0.5 * (math.log(variance) + (0.25**2 + 0.75**2) / 2 / variance)
    auxiliary = 0.5 * (math.log(variance) + (1.**2 + 0.5**2 + 0.75**2 + 1.25**2) / 4 / variance)
    torch.testing.assert_close(result['loss'], torch.tensor(0.2 * primary + 0.8 * auxiliary))
    result['loss'].backward()
    for name, value in output.items():
        assert torch.isfinite(value.grad).all()
        assert torch.count_nonzero(value.grad[~labeled['target_mask']]) == 0
        assert torch.count_nonzero(value.grad[labeled['target_mask']]) > 0
    inconsistent = clone(labeled)
    inconsistent['target_mask'][0, 1, 0] = True
    with pytest.raises(ValueError, match='exactly match'):
        dynamic_relations_objective(output, inconsistent)
    inconsistent = clone(labeled)
    inconsistent['auxiliary_mask'][0, 1, 0] = True
    with pytest.raises(ValueError, match='subset'):
        dynamic_relations_objective(output, inconsistent)


def test_deterministic_finite_backward_without_parameter_updates(batch):
    model = small_model().train()
    before_parameters = {name: parameter.detach().clone()
                         for name, parameter in model.named_parameters()}
    labeled = supervision(batch)
    before_rng = torch.random.get_rng_state().clone()
    first = model(PoisonLabels(batch))
    loss = dynamic_relations_objective(first, labeled)['loss']
    loss.backward()
    gradients = {name: parameter.grad.clone() for name, parameter in model.named_parameters()
                 if parameter.grad is not None}
    assert gradients and all(torch.isfinite(value).all() for value in gradients.values())
    assert gradients['relations.cell.weight_ih'].abs().sum() > 0
    for row in (slice(2, 4), slice(4, 8), slice(8, 12)):
        assert gradients['motion_head.2.weight'][row].abs().sum() > 0
    model.zero_grad(set_to_none=True)
    second = model(batch)
    repeat_loss = dynamic_relations_objective(second, labeled)['loss']
    repeat_loss.backward()
    compare(second, first, rtol=0, atol=0)
    torch.testing.assert_close(repeat_loss, loss, rtol=0, atol=0)
    for name, parameter in model.named_parameters():
        if name in gradients:
            torch.testing.assert_close(parameter.grad, gradients[name], rtol=0, atol=0)
    torch.testing.assert_close(torch.random.get_rng_state(), before_rng, rtol=0, atol=0)
    for name, parameter in model.named_parameters():
        torch.testing.assert_close(parameter, before_parameters[name], rtol=0, atol=0)


@pytest.mark.skipif(os.environ.get('NFL_DYNAMIC_RELATIONS_OPTIMIZER_ACCEPTANCE') != '1',
                    reason='Synthetic optimizer update requires explicit authorization')
def test_one_tiny_optimizer_step(batch):
    model = small_model().train()
    labeled = supervision(batch)
    dynamic_relations_objective(model(batch), labeled)['loss'].backward()
    # Exactly one CPU optimizer step on two synthetic plays, five frame capacity.
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
    before = model.motion_head[-1].weight.detach().clone()
    optimizer.step()
    assert not torch.equal(before, model.motion_head[-1].weight)
    assert all(torch.isfinite(value).all() for value in model.parameters())
    with torch.no_grad():
        post_loss = dynamic_relations_objective(model(batch), labeled)['loss']
    assert torch.isfinite(post_loss)


def test_analytic_physical_mse_and_request_mask_validation(batch):
    labeled = supervision(batch)
    output = {
        'mean': torch.zeros(2, 4, 5, 2, requires_grad=True),
        # The point objective must never read untrained compatibility heads.
        **{name: torch.full((2, 4, 5, 4 if name.startswith('auxiliary') else 2),
                            float('nan'), requires_grad=True)
           for name in COMMON_OUTPUTS[1:]},
    }
    result = dynamic_relations_objective(output, labeled, kind='physical_mse')
    # Unequal scales of two/five yards, eight requested frames, two coordinates.
    expected = torch.tensor(((0.25 * 2.)**2 + (-0.75 * 5.)**2) / 2.)
    torch.testing.assert_close(result['loss'], expected)
    torch.testing.assert_close(result['position_loss'], expected)
    result['loss'].backward()
    assert torch.count_nonzero(output['mean'].grad[~labeled['target_mask']]) == 0
    assert torch.isfinite(output['mean'].grad).all()
    assert all(output[name].grad is None for name in COMMON_OUTPUTS[1:])
    inconsistent = clone(labeled)
    inconsistent['forecast_horizon'][0] -= 1
    with pytest.raises(ValueError, match='exactly match'):
        dynamic_relations_objective(output, inconsistent, kind='physical_mse')


@pytest.mark.parametrize('pool', ['softmax', 'entmax'])
def test_poisoned_missing_observations_have_zero_finite_backward_gradient(batch, pool):
    poisoned = clone(batch)
    valid = batch['player_mask'][..., None] & batch['history_mask'][:, None]
    for name in ('dynamic', 'positions', 'velocities', 'orientation'):
        poisoned[name] = poisoned[name].masked_fill(~valid[..., None], float('nan')).requires_grad_()
    poisoned['static'] = poisoned['static'].masked_fill(
        ~batch['player_mask'][..., None], float('nan')).requires_grad_()
    model = small_model(pool=pool)
    result = dynamic_relations_objective(model(PoisonLabels(poisoned)),
                                        supervision(batch), kind='physical_mse')
    result['loss'].backward()
    for name in ('dynamic', 'positions', 'velocities', 'orientation', 'static'):
        gradient = poisoned[name].grad
        mask = batch['player_mask'] if name == 'static' else valid
        assert torch.isfinite(gradient).all(), name
        assert torch.count_nonzero(gradient[~mask]) == 0, name
        assert gradient[mask].abs().sum() > 0, name
    assert all(parameter.grad is None or torch.isfinite(parameter.grad).all()
               for parameter in model.parameters())


@pytest.fixture(scope='module')
def existing_cache():
    """Load only the existing checksum-pinned cache, never rebuild or download."""
    if os.environ.get('NFL_DYNAMIC_RELATIONS_CACHE_ACCEPTANCE') != '1':
        pytest.skip('Existing-cache acceptance is explicitly opt-in')
    from nfl_leading_dataset import LeadingPlayDataset, leading_collate
    from nfl_reference_predict import SOURCE, _load_reference

    root = Path(__file__).resolve().parents[1]
    cache_path = root / 'data/cache/leading_reference/data.pkl'
    manifest = json.loads(cache_path.with_name('manifest.json').read_text())
    with cache_path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    assert digest == manifest['cache_sha256']
    assert cache_path.stat().st_size == manifest['cache_bytes']
    with cache_path.open('rb') as stream:
        cache = pickle.load(stream)  # Local cache only, after checksum validation.
    reference, configuration = _load_reference(SOURCE)
    assert cache['source_sha256'] == manifest['source_sha256']
    assert json.loads(json.dumps(dict(configuration))) == cache['source_configuration']
    assert cache['source_configuration'] == manifest['source_configuration']
    batches, identities = {}, {}
    for split, augmented in (('validation', False), ('training', True)):
        frame = cache[split].head(2)
        dataset = LeadingPlayDataset(reference, configuration, frame, cache['data'],
                                     train=augmented, seed=3107)
        dataset.epoch = 1
        samples = [dataset[index] for index in range(2)]
        for index, sample in enumerate(samples):
            compare({name: sample[name] for name in sample}, dataset[index], rtol=0, atol=0)
        batches[split] = leading_collate(samples)
        identities[split] = frame.game_play_id.astype(str).tolist()
    return batches, identities, digest, manifest['source_sha256']


@pytest.mark.parametrize('split', ['validation', 'training'])
@pytest.mark.parametrize('mode', ['dynamic', 'frozen', 'none'])
@pytest.mark.parametrize('decoder', ['increments', 'direct'])
def test_existing_cache_forward_backward_and_request_layout(existing_cache, split, mode,
                                                           decoder, record_property):
    batches, identities, digest, source_digest = existing_cache
    batch = clone(batches[split])
    expected = request_mask(batch, 48)
    assert torch.equal(expected, batch['target_mask'])
    batch['target'][~expected] = float('nan')
    batch['auxiliary_target'][~expected] = float('nan')
    model = DynamicRelationsModel(relation_mode=mode, decoder=decoder,
                                  return_relations=True).cpu().train()
    before_parameters = {name: value.detach().clone() for name, value in model.named_parameters()}
    before_rng = torch.random.get_rng_state().clone()
    output = model(PoisonLabels({name: value for name, value in batch.items()
                               if name in OBSERVATION_FIELDS}))
    for name in COMMON_OUTPUTS:
        assert torch.isfinite(output[name]).all()
        assert output[name].device.type == 'cpu'
        assert torch.count_nonzero(output[name][~batch['player_mask']]) == 0
        output[name].retain_grad()
    # Gaussian exercises every head; the analytic fixture covers point losses.
    result = dynamic_relations_objective(output, batch)
    assert torch.isfinite(result['loss'])
    result['loss'].backward()
    for name in COMMON_OUTPUTS:
        assert torch.isfinite(output[name].grad).all()
        assert torch.count_nonzero(output[name].grad[~expected]) == 0
        assert output[name].grad[expected].abs().sum() > 0
    assert all(value.grad is None or torch.isfinite(value.grad).all()
               for value in model.parameters())
    if mode != 'none':
        assert model.relations.cell.weight_ih.grad.abs().sum() > 0
    else:
        assert all(value.grad is None for value in model.relations.parameters())
    for name, value in model.named_parameters():
        torch.testing.assert_close(value, before_parameters[name], rtol=0, atol=0)
    torch.testing.assert_close(torch.random.get_rng_state(), before_rng, rtol=0, atol=0)
    inconsistent = clone(batch)
    inconsistent['target_mask'][0, 0, 0] = ~expected[0, 0, 0]
    with pytest.raises(ValueError, match='exactly match'):
        dynamic_relations_objective(output, inconsistent)
    record_property('cache_sha256', digest)
    record_property('source_sha256', source_digest)
    record_property('split', split)
    record_property('game_play_ids', json.dumps(identities[split]))
    record_property('forecast_horizons', json.dumps(batch['forecast_horizon'].tolist()))
    record_property('requested_players', json.dumps(batch['requested_player_mask'].sum(1).tolist()))
    record_property('observed_players', json.dumps(batch['player_mask'].sum(1).tolist()))
    record_property('valid_player_frames', int(expected.sum()))
    record_property('implementation_loss_only', float(result['loss'].detach()))
    record_property('optimizer_updates', 0)


def test_temporal_huber_is_physical_and_does_not_train_unused_heads(batch):
    labeled = supervision(batch)
    output = small_model()(batch)
    for name in COMMON_OUTPUTS:
        output[name].retain_grad()
    result = dynamic_relations_objective(output, labeled, kind='temporal_huber', time_decay=0.)
    mask = labeled['target_mask']
    physical_error = (output['mean'][mask] - labeled['target'][mask]) * batch['target_std']
    absolute = physical_error.abs()
    expected = torch.where(absolute <= 0.5, 0.5 * physical_error.square(),
                           0.5 * (absolute - 0.25)).mean()
    torch.testing.assert_close(result['loss'], expected)
    result['loss'].backward()
    assert torch.count_nonzero(output['mean'].grad[~mask]) == 0
    assert all(output[name].grad is None for name in COMMON_OUTPUTS[1:])


@pytest.mark.parametrize('override', [dict(relation_mode='wrong'), dict(decoder='wrong'),
                                     dict(pool='wrong'), dict(hidden_dim=True),
                                     dict(relation_dim=0), dict(frame_seconds=0.),
                                     dict(frame_seconds=float('nan')), dict(gate=1)])
def test_invalid_configuration_fails_early(override):
    with pytest.raises(ValueError):
        small_model(**override)


@pytest.mark.parametrize('fault', ['valid_nan', 'negative_scale', 'invalid_request',
                                  'invalid_horizon', 'requires_grad_scale'])
def test_invalid_inputs_fail_early(batch, fault):
    invalid = clone(batch)
    if fault == 'valid_nan':
        invalid['positions'][0, 0, 19, 0] = float('nan')
    elif fault == 'negative_scale':
        invalid['target_std'][0] = -1.
    elif fault == 'invalid_request':
        invalid['requested_player_mask'][0, 3] = True
    elif fault == 'requires_grad_scale':
        invalid['target_mean'].requires_grad_()
    else:
        invalid['forecast_horizon'][0] = 6
    with pytest.raises(ValueError):
        small_model()(invalid)
