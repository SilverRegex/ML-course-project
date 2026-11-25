"""Analytic/synthetic CPU acceptance, not NFL validation or performance evidence."""

import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import time

import pytest
import torch

from nfl_exploration_common import ObservedPlayEncoder
from nfl_geometric import (EquivariantInteraction, GeometricTrajectoryModel,
                           _observations, geometric_objective)


@pytest.fixture(autouse=True)
def cpu_rng_and_threads():
    state, threads = torch.random.get_rng_state(), torch.get_num_threads()
    torch.set_num_threads(1)
    # Seed the CPU generator directly: never query CUDA or seed a GPU generator.
    torch.random.default_generator.manual_seed(731)
    yield
    torch.random.set_rng_state(state)
    torch.set_num_threads(threads)


def fixture_batch(horizon=5, dtype=torch.float64):
    generator = torch.Generator(device='cpu').manual_seed(137)
    def rand(*shape):
        return torch.randn(*shape, generator=generator, dtype=dtype)
    b, p, t = 2, 4, 20
    speed = rand(b, p, t).abs() + .5
    direction, facing = rand(b, p, t) * 2, rand(b, p, t) * 2
    velocity = torch.stack((direction.cos(), direction.sin()), -1) * speed[..., None]
    orientation = torch.stack((facing.cos(), facing.sin()), -1)
    positions = rand(b, p, t, 2) * 3 + torch.tensor([43., 17.], dtype=dtype)
    static = rand(b, p, 12)
    static[..., :6] = 0.
    static[:, torch.arange(p), torch.arange(p)] = 1.
    return {'dynamic': rand(b, p, t, 10), 'static': static,
            'player_mask': torch.tensor([[True, True, False, True], [True, False, True, True]]),
            'history_mask': torch.tensor([[False] * 11 + [True, False, True, True, False, True, True, True, True],
                                          [False] * 15 + [True] * 5]),
            'positions': positions, 'velocities': velocity, 'orientation': orientation,
            'raw_motion': torch.cat((positions, speed[..., None], rand(b, p, t, 1),
                                     torch.rad2deg(direction)[..., None], torch.rad2deg(facing)[..., None]), -1),
            'ball': torch.tensor([[58., 30.], [48., 8.]], dtype=dtype),
            'forecast_horizon': torch.tensor([horizon, max(1, horizon - 2)]),
            'forecast_shift': torch.tensor([0, 2]),
            'requested_player_mask': torch.tensor([[True, False, False, True], [False, False, True, True]]),
            'target_mean': torch.tensor([.37, -.81], dtype=dtype),
            'target_std': torch.tensor([1.7, 4.3], dtype=dtype)}


def clone(batch):
    return {name: value.clone() for name, value in batch.items()}


def small_model(**kwargs):
    return GeometricTrajectoryModel(hidden_dim=12, horizon=5, **kwargs).double()


def orthogonal(reflection):
    generator = torch.Generator(device='cpu').manual_seed(311)
    angle = float(torch.rand((), generator=generator)) * 2 * math.pi
    q = torch.tensor([[math.cos(angle), -math.sin(angle)],
                      [math.sin(angle), math.cos(angle)]], dtype=torch.float64)
    if reflection:
        q = q @ torch.diag(torch.tensor([-1., 1.], dtype=torch.float64))
    return q


def transformed(batch, q, translation):
    out = clone(batch)
    for name in ('positions', 'velocities', 'orientation'):
        out[name] = batch[name] @ q.T
    out['positions'] += translation
    out['ball'] = batch['ball'] @ q.T + translation
    out['raw_motion'][..., :2] = batch['raw_motion'][..., :2] @ q.T + translation
    for channel in (4, 5):
        angle = torch.deg2rad(batch['raw_motion'][..., channel])
        vector = torch.stack((angle.cos(), angle.sin()), -1) @ q.T
        out['raw_motion'][..., channel] = torch.rad2deg(torch.atan2(vector[..., 1], vector[..., 0]))
    # Coherently alter the source channels too; their exact undocumented scale
    # is irrelevant because the geometric model demonstrably never consumes it.
    out['dynamic'][..., :2] = batch['dynamic'][..., :2] @ q.T + translation
    out['static'][..., 6:8] = batch['static'][..., 6:8] @ q.T + translation
    if 'target' in batch:
        displacement = batch['target'] * batch['target_std'] + batch['target_mean']
        out['target'] = (displacement @ q.T - batch['target_mean']) / batch['target_std']
    return out


def assert_outputs_equal(actual, expected, atol=2e-10):
    assert actual.keys() == expected.keys()
    for name in actual:
        if actual[name].dtype == torch.bool:
            assert torch.equal(actual[name], expected[name]), name
        else:
            torch.testing.assert_close(actual[name], expected[name], atol=atol, rtol=2e-10, msg=name)


@pytest.mark.parametrize('decoder', ['increments', 'direct'])
@pytest.mark.parametrize('interaction', [True, False])
@pytest.mark.parametrize('reflection', [False, True])
def test_physical_equivariance_scalar_weights_and_reconstructed_labels(decoder, interaction, reflection):
    batch, model = fixture_batch(), small_model(decoder=decoder, interaction=interaction)
    base = model(batch)
    mask = base['request_mask']
    displacement_target = torch.randn_like(base['mean'])
    batch['target'] = (displacement_target - batch['target_mean']) / batch['target_std']
    batch['target_mask'] = mask
    q, shift = orthogonal(reflection), torch.tensor([713., -409.], dtype=torch.float64)
    changed = transformed(batch, q, shift)
    output = model(changed)
    expected = (base['physical_displacement'] @ q.T - batch['target_mean']) / batch['target_std']
    expected = expected.masked_fill(~mask[..., None], 0.)
    torch.testing.assert_close(output['mean'], expected, atol=2e-10, rtol=2e-10)
    decoded = output['mean'] * changed['target_std'] + changed['target_mean']
    torch.testing.assert_close(decoded[mask], (base['physical_displacement'] @ q.T)[mask], atol=2e-10, rtol=2e-10)
    for name in ('scalar_weights', 'self_coefficients', 'gate'):
        torch.testing.assert_close(output[name], base[name], atol=2e-10, rtol=2e-10)
    original_loss = geometric_objective(base, batch)['loss']
    changed_loss = geometric_objective(output, changed)['loss']
    torch.testing.assert_close(changed_loss, original_loss, atol=2e-10, rtol=2e-10)
    assert q.det().item() == pytest.approx(-1. if reflection else 1.)


@pytest.mark.parametrize('reflection', [False, True])
@pytest.mark.parametrize('decoder', ['increments', 'direct'])
def test_input_and_parameter_gradients_transform(decoder, reflection):
    model, batch = small_model(decoder=decoder), fixture_batch()
    q = orthogonal(reflection)
    changed = transformed(batch, q, torch.tensor([29., -57.], dtype=torch.float64))
    fields = ('positions', 'velocities', 'orientation', 'ball', 'raw_motion', 'static')
    for data in (batch, changed):
        for name in fields:
            data[name].requires_grad_()
    params = tuple(model.parameters())
    output, actual = model(batch), model(changed)
    loss = output['physical_displacement'].square().sum()
    changed_loss = actual['physical_displacement'].square().sum()
    grads = torch.autograd.grad(loss, tuple(batch[name] for name in fields) + params)
    actual_grads = torch.autograd.grad(changed_loss, tuple(changed[name] for name in fields) + params)
    for index, name in enumerate(fields):
        expected = grads[index] @ q.T if name in fields[:4] else grads[index]
        torch.testing.assert_close(actual_grads[index], expected, atol=3e-9, rtol=3e-9, msg=name)
    for actual_grad, expected in zip(actual_grads[len(fields):], grads[len(fields):]):
        torch.testing.assert_close(actual_grad, expected, atol=3e-9, rtol=3e-9)
    assert grads[0].abs().sum() > 0


def test_no_absolute_or_source_encoder_leak_and_raw_scalar_acceleration():
    model, batch = small_model(), fixture_batch()
    assert not any(isinstance(module, ObservedPlayEncoder) for module in model.modules())
    expected = model(batch)
    poisoned = clone(batch)
    poisoned['dynamic'].fill_(torch.nan)
    poisoned['static'][..., 6:].fill_(torch.nan)
    poisoned['raw_motion'][..., :2].fill_(torch.nan)
    poisoned['raw_motion'][..., 4:].fill_(torch.nan)
    assert_outputs_equal(model(poisoned), expected)
    clean = _observations(batch, model.horizon)
    invariants = model._history_invariants(clean)
    valid = clean['observed']
    torch.testing.assert_close(invariants[..., 0][valid], batch['raw_motion'][..., 2][valid] / model.velocity_scale)
    torch.testing.assert_close(invariants[..., 1][valid], batch['raw_motion'][..., 3][valid] / model.acceleration_scale)
    altered = clone(batch)
    altered['raw_motion'][..., 3] += 5.
    assert (model(altered)['physical_displacement'] - expected['physical_displacement']).abs().max() > 1e-8
    # Counterexample to speed differentiation: constant raw speed, independently
    # supplied nonzero acceleration, retained exactly rather than reconstructed.
    altered['raw_motion'][..., 2] = 2.
    altered['raw_motion'][..., 3] = -3.
    scalar = model._history_invariants(_observations(altered, model.horizon))
    torch.testing.assert_close(scalar[..., 1][valid], torch.full_like(scalar[..., 1][valid], -.3))


def test_direction_and_facing_are_distinct_physical_vectors():
    model = small_model(temporal=False)
    batch = fixture_batch()
    batch['velocities'][...] = torch.tensor([2., 0.])
    batch['orientation'][...] = torch.tensor([0., 1.])
    batch['raw_motion'][..., 2:4] = torch.tensor([2., 3.])
    batch['raw_motion'][..., 4:6] = torch.tensor([0., 90.])
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.interaction.self_net[-1].bias[0] = math.atanh(.4)
    out = model(batch)
    time = torch.arange(1, 6, dtype=torch.float64)[None].expand(2, -1) * .1
    correction_time = torch.arange(1, 6, dtype=torch.float64)[None] * .1
    expected_x = time * 2. + correction_time * .4  # gate .5 * coefficient .4 * vx 2
    mask = out['request_mask']
    torch.testing.assert_close(out['physical_displacement'][..., 0][mask], expected_x[:, None].expand(2, 4, 5)[mask])
    assert torch.count_nonzero(out['physical_displacement'][..., 1]) == 0


@pytest.mark.parametrize('decoder', ['increments', 'direct'])
def test_exact_constant_velocity_and_normalize_once(decoder):
    batch, model = fixture_batch(), small_model(decoder=decoder)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    out = model(batch)
    latest = batch['velocities'][:, :, -1]
    time = torch.arange(1, 6, dtype=torch.float64)[None].expand(2, -1) * .1
    physical = latest[:, :, None] * time[:, None, :, None]
    mask = out['request_mask']
    expected = ((physical - batch['target_mean']) / batch['target_std']).masked_fill(~mask[..., None], 0.)
    torch.testing.assert_close(out['mean'], expected, atol=1e-13, rtol=1e-13)
    for name in ('raw_variance', 'auxiliary_mean', 'auxiliary_raw_variance'):
        assert torch.count_nonzero(out[name]) == 0
    changed = clone(batch)
    changed['forecast_shift'] += 7
    assert_outputs_equal(model(changed), out, atol=0.)


@pytest.mark.parametrize('decoder', ['increments', 'direct'])
def test_source_shift_targets_use_new_origin_without_extra_displacement_time(decoder, monkeypatch):
    """Execute pinned source augmentation and its actual target subtraction."""
    import numpy as np
    import pandas as pd
    import random
    from nfl_reference_predict import SOURCE, _load_reference

    reference, config = _load_reference(SOURCE)
    config = reference['DictDotNotation'](**config)
    config.frame_shift_rate = 1.
    config.angle_uni_rate = config.angle_std_rate = config.flipud_rate = 0.
    config.x_bias_std = config.y_bias_std = 0.
    monkeypatch.setattr(random, 'random', lambda: 0.)
    monkeypatch.setattr(np.random, 'normal', lambda *args, **kwargs: 3.)
    history = np.zeros((2, 10, 6), dtype=np.float32)
    velocity = np.array([2., -1.], dtype=np.float32)
    origin = np.array([[30., 20.], [40., 25.]], dtype=np.float32)
    history[..., :2] = origin[:, None] + np.arange(10)[None, :, None] * .1 * velocity
    history[..., 2] = np.linalg.norm(velocity)
    history[..., 4] = np.rad2deg(np.arctan2(velocity[1], velocity[0]))
    history[..., 5] = 90.
    future = history[:, -1:, :2] + np.arange(1, 4)[None, :, None] * .1 * velocity
    info = pd.DataFrame({'player_role': ['Targeted Receiver', 'Passer']})
    item = {'i_data': history, 'o_data': future, 'i_info_df': info,
            'ball_land_xy': np.array([50., 30.]), 'o_df': pd.DataFrame({'frame_id': [1]})}

    class RecordingSource(reference['TrainDataset']):
        def __frame_shift__(self, i_data, o_data):
            result = super().__frame_shift__(i_data, o_data)
            self.shifted_history, self.actual_shift = result[0].copy(), result[2]
            return result

    source = RecordingSource(pd.DataFrame({'game_play_id': ['analytic']}), {'analytic': item},
                             config, is_train=True)
    sample = source[0]
    assert source.actual_shift == 3 and source.shifted_history.shape[1] == 7
    np.testing.assert_array_equal(source.shifted_history, history[:, :-3])
    torch.testing.assert_close(sample['static_feat'][:2, 5], torch.zeros(2))
    model = GeometricTrajectoryModel(hidden_dim=12, horizon=6, decoder=decoder).double()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    batch = {'dynamic': sample['dynamic_feat'][:, :2].permute(1, 2, 0)[None].double(),
             'static': sample['static_feat'][:2][None].double(),
             'player_mask': torch.ones(1, 2, dtype=torch.bool),
             'history_mask': torch.arange(20)[None] >= 13,
             'positions': torch.zeros(1, 2, 20, 2, dtype=torch.float64),
             'velocities': torch.zeros(1, 2, 20, 2, dtype=torch.float64),
             'orientation': torch.zeros(1, 2, 20, 2, dtype=torch.float64),
             'raw_motion': torch.zeros(1, 2, 20, 6, dtype=torch.float64),
             'ball': torch.tensor([[50., 30.]], dtype=torch.float64),
             'forecast_horizon': sample['num_frame_output'][None],
             'forecast_shift': torch.tensor([source.actual_shift]),
             'requested_player_mask': torch.ones(1, 2, dtype=torch.bool),
             'target_mean': torch.tensor([reference['target_mean'][key] for key in ('dx', 'dy')]),
             'target_std': torch.tensor([reference['target_std'][key] for key in ('dx', 'dy')])}
    batch['positions'][:, :, -7:] = torch.from_numpy(source.shifted_history[..., :2]).double()
    batch['velocities'][:, :, -7:] = torch.from_numpy(velocity).double()
    batch['orientation'][:, :, -7:, 1] = 1.
    batch['raw_motion'][:, :, -7:] = torch.from_numpy(source.shifted_history).double()
    out = model(batch)
    source_target = sample['target_xy'][:, :2, :6].permute(1, 2, 0)[None].double()
    physical_target = source_target * batch['target_std'] + batch['target_mean']
    expected = torch.from_numpy(velocity).double() * torch.arange(1, 7, dtype=torch.float64)[:, None] * .1
    torch.testing.assert_close(out['physical_displacement'][0], expected[None].expand(2, -1, -1), atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(physical_target[0], expected[None].expand(2, -1, -1), atol=3e-6, rtol=3e-6)
    # Source step 3 reaches the original last input/pass boundary; step 4 is
    # the first original output. All six steps start at the new last input.
    clean = _observations(batch, 6)
    for step in range(6):
        torch.testing.assert_close(model._clock(clean, step)[0, :, 0],
                                   torch.full((2,), (step+1-3)*.1/10., dtype=torch.float64))


@pytest.mark.parametrize('decoder', ['increments', 'direct'])
def test_shift_is_scalar_context_and_residual_uses_elapsed_forecast_time(decoder):
    batch, model = fixture_batch(), small_model(decoder=decoder)
    shifted = clone(batch)
    shifted['forecast_shift'] += 3
    before, after = _observations(batch, 5), _observations(shifted, 5)
    features, shifted_features = model._history_invariants(before), model._history_invariants(after)
    assert (features - shifted_features).abs().max() > 0
    for step in range(5):
        clock = model._clock(before, step)
        pass_time = (step+1-batch['forecast_shift']).to(torch.float64)*model.dt/10.
        torch.testing.assert_close(clock[..., 0], pass_time[:, None].expand(2, 4))
        torch.testing.assert_close(model._clock(after, step)[..., 0]-clock[..., 0], torch.full((2, 4), -.03, dtype=torch.float64))
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.interaction.self_net[-1].bias[1] = math.atanh(.4)
    paths = torch.zeros(2, 4, 5, 2, dtype=torch.float64)
    residual = model.geometric_residual(batch, paths)
    # Constant correction: gate .5 * orientation coefficient .4 * scale 10.
    expected = before['latest']['orientation'][:, :, None] * 2. * torch.arange(1, 6, dtype=torch.float64)[None, None, :, None]*.1
    mask = before['request_mask']
    torch.testing.assert_close(residual[mask], expected[mask], atol=1e-13, rtol=1e-13)
    torch.testing.assert_close(model.geometric_residual(shifted, paths), residual, atol=0, rtol=0)


@pytest.mark.parametrize('decoder', ['increments', 'direct'])
def test_nonzero_ball_correction_has_exact_decoder_feedback(decoder):
    batch, model = fixture_batch(), small_model(decoder=decoder)
    # Only self ball-relative correction remains: gate .5, coefficient .4,
    # velocity_scale / geometry_scale .5, hence c(q)=.1*(ball-q).
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.interaction.self_net[-1].bias[2] = math.atanh(.4)
    out = model(batch)
    x, v, ball = batch['positions'][:, :, -1], batch['velocities'][:, :, -1], batch['ball'][:, None]
    # Increment recurrence has a closed-form geometric series. The direct
    # control repeatedly scales c(q_previous) by total elapsed physical time.
    if decoder == 'increments':
        k = torch.arange(1, 6, dtype=x.dtype)[None, None, :, None]
        equilibrium = ball + v / .1
        expected = equilibrium[:, :, None] + .99**k * (x-equilibrium)[:, :, None] - x[:, :, None]
    else:
        previous = x
        frames = []
        for k in range(1, 6):
            elapsed = k * .1
            previous = x + elapsed * (v + .1 * (ball - previous))
            frames.append(previous - x)
        expected = torch.stack(frames, 2)
    mask = out['request_mask']
    torch.testing.assert_close(out['physical_displacement'][mask], expected[mask], atol=2e-12, rtol=2e-12)
    other = small_model(decoder='direct' if decoder == 'increments' else 'increments')
    other.load_state_dict(model.state_dict())
    assert (out['physical_displacement'] - other(batch)['physical_displacement']).abs().max() > 1e-5


def test_short_request_stops_unstable_unused_geometry_and_gradients():
    batch = fixture_batch(horizon=2, dtype=torch.float32)
    # Deliberately unstable ball pull would overflow during 48 recursive steps.
    # Only two steps are requested: unused frames must neither execute that
    # physical recurrence nor introduce NaN gradients into valid supervision.
    model = GeometricTrajectoryModel(hidden_dim=12, horizon=48,
                                     geometry_scale=.001, velocity_scale=1.)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.interaction.self_net[-1].bias[2] = math.atanh(.5)
    out = model(batch)
    batch['target'] = torch.zeros_like(out['mean'])
    batch['target_mask'] = out['request_mask']
    loss = geometric_objective(out, batch)['loss']
    assert torch.isfinite(loss)
    loss.backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
               for parameter in model.parameters())
    short = GeometricTrajectoryModel(hidden_dim=12, horizon=2,
                                     geometry_scale=.001, velocity_scale=1.)
    short.load_state_dict(model.state_dict())
    torch.testing.assert_close(out['physical_displacement'][:, :, :2], short(batch)['physical_displacement'], atol=0, rtol=0)
    assert torch.count_nonzero(out['physical_displacement'][:, :, 2:]) == 0


def test_poisoned_padding_zero_input_gradients_and_rng_isolation():
    batch, model = fixture_batch(), small_model()
    expected = model(batch)
    observed = batch['player_mask'][..., None] & batch['history_mask'][:, None]
    poisoned = clone(batch)
    for name in ('dynamic', 'positions', 'velocities', 'orientation', 'raw_motion'):
        poisoned[name].masked_fill_(~observed[..., None], torch.nan)
        poisoned[name].requires_grad_()
    poisoned['static'].masked_fill_(~batch['player_mask'][..., None], torch.nan)
    poisoned['static'].requires_grad_()
    state = torch.random.get_rng_state().clone()
    out = model(poisoned)
    assert torch.equal(state, torch.random.get_rng_state())
    assert_outputs_equal(out, expected)
    out['physical_displacement'].square().sum().backward()
    for name in ('positions', 'velocities', 'orientation', 'raw_motion'):
        assert torch.isfinite(poisoned[name].grad).all()
        assert torch.count_nonzero(poisoned[name].grad[~observed]) == 0
    assert poisoned['dynamic'].grad is None
    assert torch.count_nonzero(poisoned['static'].grad[~batch['player_mask']]) == 0
    assert torch.count_nonzero(poisoned['static'].grad[..., 6:]) == 0


@pytest.mark.parametrize('decoder', ['increments', 'direct'])
def test_player_permutation_with_permuted_edge_weights(decoder):
    batch, model = fixture_batch(), small_model(decoder=decoder)
    permutation = torch.tensor([3, 2, 0, 1])
    changed = clone(batch)
    fields = ('dynamic', 'static', 'positions', 'velocities', 'orientation',
              'raw_motion', 'player_mask', 'requested_player_mask')
    for name in fields:
        changed[name] = batch[name][:, permutation]
    expected, out = model(batch), model(changed)
    for name in expected:
        correct = expected[name][:, permutation]
        if name == 'scalar_weights':
            node_order = torch.cat((permutation, torch.tensor([4, 5])))
            correct = correct[..., node_order]
        torch.testing.assert_close(out[name], correct, atol=2e-10, rtol=2e-10, msg=name)


@pytest.mark.parametrize('empty', ['players', 'history'])
def test_empty_plays_and_empty_loss(empty):
    batch, model = fixture_batch(), small_model()
    batch[f'{"player" if empty == "players" else "history"}_mask'][0] = False
    batch['requested_player_mask'][0] = False
    for name in ('positions', 'velocities', 'orientation', 'raw_motion', 'dynamic', 'static', 'ball'):
        batch[name][0] = torch.nan
    out = model(batch)
    for value in out.values():
        assert torch.count_nonzero(value[0]) == 0
        assert torch.isfinite(value).all()
    batch['requested_player_mask'][1] = False
    batch['player_mask'][1] = False
    out = model(batch)
    batch['target'] = torch.full_like(out['mean'], torch.nan)
    batch['target_mask'] = out['request_mask']
    loss = geometric_objective(out, batch)['loss']
    assert loss.item() == 0
    loss.backward()
    assert all(parameter.grad is not None and torch.count_nonzero(parameter.grad) == 0 for parameter in model.parameters())


def test_standalone_null_is_zero_and_player_edges_can_be_disabled():
    batch = fixture_batch()
    clean = _observations(batch, 5)
    geometry = clean['latest']
    active = clean['active'].clone()
    active[:, 1:] = False
    module = EquivariantInteraction(12, interaction=False).double()
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.zero_()
        module.null_net.bias.fill_(1000.)
        module.relation_net[-1].bias[1:].fill_(10.)
    out = module(torch.zeros(2, 4, 12, dtype=torch.float64), geometry['positions'],
                 geometry['velocities'], geometry['orientation'], clean['ball'], active)
    assert torch.count_nonzero(out['correction']) == 0  # Only null has mass; its basis is exactly zero.
    torch.testing.assert_close(out['scalar_weights'][:, 0, -1], torch.ones(2, dtype=torch.float64))
    assert torch.count_nonzero(out['scalar_weights'][..., :4]) == 0


def test_interaction_control_keeps_self_ball_and_unrequested_context():
    batch = fixture_batch()
    full, disabled = small_model(), small_model(interaction=False)
    disabled.load_state_dict(full.state_dict())
    out = disabled(batch)
    assert torch.count_nonzero(out['scalar_weights'][..., :4]) == 0
    assert out['scalar_weights'][..., 4].sum() > 0  # Ball retained.
    assert out['gate'].sum() > 0 and out['self_coefficients'].abs().sum() > 0
    changed = clone(batch)
    # Slot 1 is observed context but never requested in play 0.
    changed['positions'][0, 1] += torch.tensor([27., -11.])
    torch.testing.assert_close(disabled(changed)['mean'][0, 0], out['mean'][0, 0], atol=0, rtol=0)
    assert (full(changed)['mean'][0, 0] - full(batch)['mean'][0, 0]).abs().max() > 1e-6


@pytest.mark.parametrize('decoder', ['increments', 'direct'])
def test_residual_equivariance_path_gradients_masks_and_dynamic_geometry(decoder):
    batch, model = fixture_batch(), small_model(decoder=decoder)
    generator = torch.Generator(device='cpu').manual_seed(87)
    paths = torch.randn(2, 4, 5, 2, generator=generator, dtype=torch.float64, requires_grad=True)
    valid = batch['player_mask'][..., None] & (torch.arange(5)[None, None] < batch['forecast_horizon'][:, None, None])
    poisoned = paths.masked_fill(~valid[..., None], torch.nan)
    out = model.geometric_residual(batch, poisoned, return_diagnostics=True)
    q = orthogonal(True)
    changed = transformed(batch, q, torch.tensor([-43., 117.], dtype=torch.float64))
    actual = model.geometric_residual(changed, poisoned @ q.T, return_diagnostics=True)
    torch.testing.assert_close(actual['physical_residual'], out['physical_residual'] @ q.T, atol=2e-10, rtol=2e-10)
    torch.testing.assert_close(actual['scalar_weights'], out['scalar_weights'], atol=2e-10, rtol=2e-10)
    grad, = torch.autograd.grad(out['physical_residual'].square().sum(), paths)
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    assert torch.count_nonzero(grad[~valid]) == 0
    moved = paths.detach().clone()
    moved[:, 1] += 20.
    new = model.geometric_residual(batch, moved, return_diagnostics=True)
    assert (new['scalar_weights'] - out['scalar_weights']).abs().max() > 1e-7


def test_forward_never_reads_future_labels_or_target_mask():
    class LabelTrap(dict):
        def __getitem__(self, key):
            if key in ('target', 'target_mask', 'auxiliary_target'):
                raise AssertionError(f'Forbidden forward label access: {key}')
            return super().__getitem__(key)
        def get(self, key, default=None):
            if key in ('target', 'target_mask', 'auxiliary_target'):
                raise AssertionError(f'Forbidden forward label access: {key}')
            return super().get(key, default)
    model, batch = small_model(), fixture_batch()
    expected = model(batch)
    trapped = LabelTrap(batch, target=object(), target_mask=object(), auxiliary_target=object())
    assert_outputs_equal(model(trapped), expected)
    residual = model.geometric_residual(trapped, torch.zeros_like(expected['mean']))
    assert torch.isfinite(residual).all()


def test_analytic_physical_loss_masked_target_and_prediction_gradients():
    batch = fixture_batch()
    out = small_model()(batch)
    mean = torch.zeros_like(out['mean'], requires_grad=True)
    mask = out['request_mask']
    error = torch.tensor([2., -3.], dtype=torch.float64)
    target = (-error / batch['target_std']).expand_as(mean).clone()
    target.masked_fill_(~mask[..., None], torch.nan)
    target.requires_grad_()
    batch.update(target=target, target_mask=mask)
    out['mean'] = mean
    loss = geometric_objective(out, batch)['loss']
    assert loss.item() == pytest.approx(6.5)
    loss.backward()
    expected_grad = (error * batch['target_std'] / mask.sum()).expand_as(mean)
    torch.testing.assert_close(mean.grad[mask], expected_grad[mask])
    torch.testing.assert_close(target.grad[mask], -expected_grad[mask])
    assert torch.count_nonzero(mean.grad[~mask]) == 0
    assert torch.count_nonzero(target.grad[~mask]) == 0
    bad_mask = mask.clone()
    bad_mask[0, 0, 0] = False
    batch['target_mask'] = bad_mask
    with pytest.raises(ValueError, match='target_mask'):
        geometric_objective(out, batch)


def test_tiny_cpu_optimizer_step_and_default_parameter_bound():
    default = GeometricTrajectoryModel()
    assert sum(parameter.numel() for parameter in default.parameters()) <= 1_000_000
    assert all(parameter.device.type == 'cpu' for parameter in default.parameters())
    # Exactly one synthetic optimizer step, small float32 model and five frames.
    model, batch = small_model().float(), fixture_batch(dtype=torch.float32)
    before = [parameter.detach().clone() for parameter in model.parameters()]
    out = model(batch)
    batch['target'] = torch.zeros_like(out['mean'])
    batch['target_mask'] = out['request_mask']
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
    loss = geometric_objective(out, batch)['loss']
    assert torch.isfinite(loss)
    optimizer.zero_grad()
    loss.backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in model.parameters())
    assert sum(parameter.grad.abs().sum() for parameter in model.parameters()) > 0
    optimizer.step()
    assert any(not torch.equal(old, new) for old, new in zip(before, model.parameters()))


def test_default_capacity_forward_and_float32_reflection():
    model, batch = GeometricTrajectoryModel(), fixture_batch(horizon=48, dtype=torch.float32)
    with torch.no_grad():
        out = model(batch)
        changed = transformed(batch, orthogonal(True).float(), torch.tensor([11., -23.]))
        reflected = model(changed)
    assert out['mean'].shape == (2, 4, 48, 2)
    assert out['auxiliary_mean'].shape == (2, 4, 48, 4)
    assert out['scalar_weights'].shape == (2, 4, 48, 6)
    for value in out.values():
        assert torch.isfinite(value).all()
    torch.testing.assert_close(reflected['physical_displacement'],
                               out['physical_displacement'] @ orthogonal(True).float().T,
                               atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize('temporal', [True, False])
def test_translation_only_and_scalar_encoder_without_temporal_gru(temporal):
    model, batch = small_model(temporal=temporal), fixture_batch()
    original = model(batch)
    moved = transformed(batch, torch.eye(2, dtype=torch.float64), torch.tensor([-593., 1047.]))
    assert_outputs_equal(model(moved), original)
    assert (model.temporal_gru is None) == (not temporal)
    # Relation probabilities sum to one only for explicitly requested outputs;
    # self edges and all padded source nodes have precisely zero mass.
    weights = original['scalar_weights']
    torch.testing.assert_close(weights.sum(-1), original['request_mask'].to(weights.dtype))
    for player in range(4):
        assert torch.count_nonzero(weights[:, player, :, player]) == 0
    node_mask = torch.cat((batch['player_mask'], torch.ones(2, 2, dtype=torch.bool)), -1)
    assert torch.count_nonzero(weights.masked_select(~node_mask[:, None, None].expand_as(weights))) == 0


def test_missing_optional_shift_single_player_and_latest_masked_frame():
    batch, model = fixture_batch(), small_model()
    for name in ('dynamic', 'static', 'positions', 'velocities', 'orientation',
                 'raw_motion', 'player_mask', 'requested_player_mask'):
        batch[name] = batch[name][:, :1].clone()
    batch['player_mask'][:] = True
    batch['requested_player_mask'][:] = True
    batch['history_mask'][:, -2:] = False
    explicit = clone(batch)
    explicit['forecast_shift'].zero_()
    del batch['forecast_shift']
    assert_outputs_equal(model(batch), model(explicit), atol=0.)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    out = model(batch)
    expected = batch['velocities'][:, :, -3:-2] * torch.arange(1, 6, dtype=torch.float64)[None, None, :, None] * .1
    torch.testing.assert_close(out['physical_displacement'][out['request_mask']], expected[out['request_mask']])
    assert torch.count_nonzero(out['scalar_weights'][..., 0]) == 0


def test_observation_and_path_inputs_are_not_mutated():
    batch, model = fixture_batch(), small_model()
    before = clone(batch)
    model(batch)
    paths = torch.randn(2, 4, 5, 2, dtype=torch.float64)
    before_paths = paths.clone()
    model.geometric_residual(batch, paths)
    for name in batch:
        torch.testing.assert_close(batch[name], before[name], atol=0, rtol=0)
    torch.testing.assert_close(paths, before_paths, atol=0, rtol=0)


@pytest.mark.parametrize('field', ['positions', 'raw_motion', 'static', 'ball'])
def test_nonfinite_consumed_observations_fail_fast(field):
    batch = fixture_batch()
    if field == 'ball':
        batch[field][0, 0] = torch.nan
    elif field == 'static':
        batch[field][0, 0, 0] = torch.nan
    else:
        batch[field][0, 0, -1, 0 if field == 'positions' else 3] = torch.nan
    with pytest.raises(ValueError, match='Nonfinite'):
        small_model()(batch)


@pytest.mark.parametrize('field,value', [('target_std', torch.tensor([0., 3.])),
                                       ('forecast_horizon', torch.tensor([0, 3])),
                                       ('forecast_shift', torch.tensor([-1, 0]))])
def test_invalid_scale_or_request_fails_fast(field, value):
    batch = fixture_batch()
    batch[field] = value
    with pytest.raises(ValueError, match=field):
        small_model()(batch)


@pytest.mark.parametrize('config', [{'hidden_dim': 0}, {'horizon': 0}, {'decoder': 'unknown'},
                                   {'interaction': 'yes'}, {'temporal': 1}, {'dt': 0.}])
def test_invalid_model_configuration(config):
    with pytest.raises(ValueError):
        GeometricTrajectoryModel(**config)


@pytest.fixture(scope='module')
def existing_cache_batch():
    """Opt-in bounded evidence from checksum-verified existing training plays."""
    from nfl_leading_dataset import LeadingPlayDataset, leading_collate
    from nfl_reference_predict import SOURCE, SOURCE_SHA256, _load_reference
    from nfl_sequence import sha256

    root = Path(__file__).resolve().parents[1]
    folder = root / 'data/cache/leading_reference'
    manifest = json.loads((folder / 'manifest.json').read_text())
    digest = sha256(folder / 'data.pkl')
    assert digest == manifest['cache_sha256']
    with (folder / 'data.pkl').open('rb') as stream:
        cache = pickle.load(stream)  # Existing local checksum-verified cache only.
    reference, config = _load_reference(SOURCE)
    assert cache['source_sha256'] == SOURCE_SHA256
    assert json.loads(json.dumps(dict(config))) == cache['source_configuration']
    frame = cache['training'].head(2)
    dataset = LeadingPlayDataset(reference, config, frame, cache['data'], train=True, seed=731)
    batch = leading_collate([dataset[index] for index in range(2)])
    assert 'forecast_shift' in batch
    assert (batch['forecast_shift'] > 0).any(), 'Cached controls must exercise source boundary shift'
    for index in range(2):
        active = batch['player_mask'][index]
        torch.testing.assert_close(batch['static'][index, active, 5],
                                   ((batch['forecast_shift'][index].float()-3.)/3.).expand(int(active.sum())))
    metadata = {
        'cache_path': str((folder / 'data.pkl').relative_to(root)),
        'cache_sha256': digest, 'cache_bytes': (folder / 'data.pkl').stat().st_size,
        'reference_source_sha256': SOURCE_SHA256,
        'adapter_sha256': hashlib.sha256((root / 'src/nfl_leading_dataset.py').read_bytes()).hexdigest(),
        'training_play_selection': 'First two rows of existing cache training split',
        'game_play_ids': frame.game_play_id.tolist(),
        'validation_plays_used': 0, 'augmentation': 'Original source; train=True, seed=731, epoch=0',
        'batch_size': 2, 'player_slots': 22, 'history_frames': 20,
        'forecast_capacity': 48, 'forecast_horizons': batch['forecast_horizon'].tolist(),
        'forecast_shifts': batch['forecast_shift'].tolist(),
        'clock_semantics': 'Physical elapsed=frame*dt; pass-relative=(frame-S)*dt; S does not extend displacement time',
        'observed_player_counts': batch['player_mask'].sum(1).tolist(),
        'requested_player_counts': batch['requested_player_mask'].sum(1).tolist(),
        'target_mean': batch['target_mean'].tolist(), 'target_std': batch['target_std'].tolist(),
        'device': 'cpu', 'dtype': 'float32', 'torch_threads': torch.get_num_threads(),
    }
    return batch, metadata


@pytest.mark.skipif(os.environ.get('NFL_GEOMETRIC_EXISTING_CACHE') != '1',
                    reason='Existing-cache optimizer checks require explicit opt-in')
@pytest.mark.parametrize('decoder', ['increments', 'direct'])
@pytest.mark.parametrize('interaction', [True, False])
def test_existing_cache_bounded_optimizer_controls(existing_cache_batch, decoder, interaction):
    batch, metadata = existing_cache_batch
    model = GeometricTrajectoryModel(hidden_dim=12, horizon=48,
                                     decoder=decoder, interaction=interaction)
    started = time.perf_counter()
    out = model(batch)
    assert torch.equal(out['request_mask'], batch['target_mask'])
    loss = geometric_objective(out, batch)['loss']
    assert torch.isfinite(loss)
    before = [parameter.detach().clone() for parameter in model.parameters()]
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-4)
    optimizer.zero_grad()
    loss.backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
               for parameter in model.parameters())
    grad_norm = torch.sqrt(sum(parameter.grad.square().sum() for parameter in model.parameters()))
    assert grad_norm > 0 and torch.isfinite(grad_norm)
    optimizer.step()
    assert any(not torch.equal(previous, parameter) for previous, parameter in zip(before, model.parameters()))
    with torch.no_grad():
        updated = model(batch)
        loss_after = geometric_objective(updated, batch)['loss']
        assert torch.isfinite(loss_after)
        q = orthogonal(True).float()
        reflected = model(transformed(batch, q, torch.tensor([11., -23.])))
        torch.testing.assert_close(reflected['physical_displacement'],
                                   updated['physical_displacement'] @ q.T, atol=2e-4, rtol=2e-4)
        torch.testing.assert_close(reflected['scalar_weights'], updated['scalar_weights'], atol=2e-5, rtol=2e-5)
    if not interaction:
        assert torch.count_nonzero(updated['scalar_weights'][..., :22]) == 0
    assert torch.count_nonzero(updated['physical_displacement'][~out['request_mask']]) == 0
    report = dict(metadata, decoder=decoder, interaction=interaction, hidden_dim=12,
                  torch_threads=torch.get_num_threads(),
                  optimizer='SGD', learning_rate=1e-4, optimizer_steps=1,
                  physical_mse_before=float(loss.detach()), physical_mse_after=float(loss_after),
                  gradient_l2_norm=float(grad_norm), elapsed_seconds=time.perf_counter()-started,
                  scope='Finite CPU optimizer/mask/reflection acceptance; no validation score')
    destination = Path(__file__).resolve().parents[1] / 'tests/.tmp/implementation_geometric'
    destination.mkdir(parents=True, exist_ok=True)
    (destination / f'cache_optimizer_{decoder}_{interaction}.json').write_text(json.dumps(report, indent=2)+'\n')
