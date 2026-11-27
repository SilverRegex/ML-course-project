"""Bounded CPU mechanism/interface checks; no forecasting accuracy claims."""

import copy
from collections.abc import Mapping

import pytest
import torch

from nfl_discovery_geometry import (
    DIRECTIONS, DiscoveryGeometryModel, _field_features, _field_metadata,
)
from nfl_exploration_common import OBSERVATION_FIELDS, latest_geometry, request_mask
from test_engineered import synthetic_batch


SMALL = dict(hidden_dim=16, horizon=5, heads=4, feature_multiplier=2,
             decoder_dim=4, layers=1, dropout=0., geometry_dim=16)


@pytest.fixture(scope='module', autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def isolated_cpu_rng():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20261127)
        yield


@pytest.fixture
def batch():
    data = synthetic_batch(horizon=5)
    data['field_corners'] = torch.tensor([[0., 0.], [120., 0.], [120., 53.3], [0., 53.3]])[None].repeat(2, 1, 1)
    data['field_axes'] = torch.eye(2)[None].repeat(2, 1, 1)
    data['forecast_shift'] = torch.tensor([2, 0])
    return data


def model(direction='field_residual', activated=False, **kwargs):
    result = DiscoveryGeometryModel(direction=direction, **{**SMALL, **kwargs}).eval()
    if activated:
        with torch.no_grad():
            if direction == 'field_residual':
                result.vector_residual.local[-1].weight.normal_(0., 0.1)
                result.vector_residual.pair[-1].weight.normal_(0., 0.1)
            else:
                result.control[-1].weight.normal_(0., 0.05)
    return result


def supervised(data, prediction):
    data = copy.deepcopy(data)
    mask = request_mask(data, 5)
    target = torch.full_like(prediction, float('nan'))
    target[mask] = prediction.detach()[mask] + torch.tensor([0.4, -0.2])
    data.update(target=target, target_mask=mask)
    return data


class NoLabels(Mapping):
    """Fails even on membership/access attempts for future-label names."""
    def __init__(self, data):
        self.data = data

    def __iter__(self):
        return iter((*self.data, 'target', 'target_mask', 'auxiliary_target'))

    def __len__(self):
        return len(self.data) + 3

    def __getitem__(self, name):
        if name not in OBSERVATION_FIELDS:
            raise AssertionError(f'Future label read: {name}')
        return self.data[name]


@pytest.mark.parametrize('direction', DIRECTIONS)
def test_initial_prediction_equals_full_champion_and_dummy_heads(batch, direction):
    network = model(direction)
    with torch.no_grad():
        reference = network.backbone(batch)['mean']
        actual = network(NoLabels(batch))
    active = batch['player_mask']
    torch.testing.assert_close(actual['mean'][active], reference[active], atol=2e-7, rtol=1e-6)
    assert actual['mean'].shape == (2, 4, 5, 2)
    assert actual['auxiliary_mean'].shape == (2, 4, 5, 4)
    assert not actual['mean'][~active].any()
    for name, value in actual.items():
        assert torch.isfinite(value).all()
        if name != 'mean':
            assert not value.any()


@pytest.mark.parametrize('direction', DIRECTIONS)
def test_forward_has_no_label_access_request_independent_nodes_and_rng(batch, direction):
    network = model(direction, activated=True)
    rng = torch.random.get_rng_state().clone()
    changed = copy.deepcopy(batch)
    changed['requested_player_mask'] = changed['player_mask'].clone()
    with torch.no_grad():
        expected = network(NoLabels(batch))['mean']
        actual = network(changed)['mean']
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.equal(rng, torch.random.get_rng_state())
    changed.update(target=object(), target_mask=object(), auxiliary_target=object())
    with torch.no_grad():
        torch.testing.assert_close(network(changed)['mean'], expected, rtol=0, atol=0)
    # Attention may choose a different kernel with autograd enabled; compare
    # that execution path numerically rather than requiring bitwise identity.
    torch.testing.assert_close(network(changed)['mean'], expected, rtol=1e-5, atol=2e-7)


@pytest.mark.parametrize('direction', DIRECTIONS)
def test_finite_backward_real_update_and_physical_objective(batch, direction):
    network = model(direction, activated=True).train()
    # Source training BatchNorm is deliberately retained. All following calls
    # use the same batch, so per-batch normalization gives identical predictions.
    prediction = network(batch)['mean']
    labeled = supervised(batch, prediction)
    labeled['target'].requires_grad_()
    generator = torch.Generator().manual_seed(30)
    rng_before = generator.get_state().clone()
    parts = network.training_objective(labeled, generator=generator)
    # Anisotropic std=[2,5], normalized delta=[.4,-.2]: (.8^2+1^2)/2=.82 yd^2.
    torch.testing.assert_close(parts['physical_mse'], torch.tensor(0.82), atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(parts['weighted_proposal_mse'], 0.1 * parts['proposal_mse'])
    torch.testing.assert_close(parts['loss'], parts['physical_mse'] + 0.1 * parts['proposal_mse'])
    assert all(value.ndim == 0 and torch.isfinite(value) for value in parts.values())
    assert torch.equal(rng_before, generator.get_state())
    parts['loss'].backward()
    assert not labeled['target'].grad[~labeled['target_mask']].any()
    assert torch.isfinite(labeled['target'].grad).all()
    assert network.backbone.sequence_stem.stem.weight.grad.abs().sum() > 0
    last = network.vector_residual.local[-1] if direction == 'field_residual' else network.control[-1]
    assert last.weight.grad.abs().sum() > 0
    first = network.vector_residual.local[0] if direction == 'field_residual' else network.control[0]
    assert first.weight.grad.abs().sum() > 0
    if direction == 'field_residual':
        assert network.vector_residual.pair[0].weight.grad.abs().sum() > 0
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in network.parameters())
    before = last.weight.detach().clone()
    torch.optim.SGD(network.parameters(), lr=1e-3).step()
    assert not torch.equal(before, last.weight)


@pytest.mark.parametrize('direction', DIRECTIONS)
@pytest.mark.parametrize('fault', ['missing_label', 'extra_label', 'nan_requested'])
def test_request_mask_equality_and_finite_supervision(batch, direction, fault):
    network = model(direction)
    labeled = supervised(batch, network(batch)['mean'])
    if fault == 'missing_label':
        labeled['target_mask'][0, 0, 0] = False
    elif fault == 'extra_label':
        labeled['target_mask'][0, 1, 0] = True
    else:
        labeled['target'][0, 0, 0, 0] = float('nan')
    with pytest.raises(ValueError):
        network.training_objective(labeled)


@pytest.mark.parametrize('direction', DIRECTIONS)
def test_masked_nan_observations_have_zero_gradients_and_permutation(batch, direction):
    network = model(direction, activated=True)
    observed = batch['player_mask'][..., None] & batch['history_mask'][:, None]
    poisoned = copy.deepcopy(batch)
    for name in ('dynamic', 'positions', 'velocities', 'orientation'):
        poisoned[name] = poisoned[name].masked_fill(~observed[..., None], float('nan')).requires_grad_()
    poisoned['static'] = poisoned['static'].masked_fill(~batch['player_mask'][..., None], float('nan')).requires_grad_()
    output = network(poisoned)['mean']
    output[request_mask(batch, 5)].square().mean().backward()
    for name in ('dynamic', 'positions', 'velocities', 'orientation', 'static'):
        gradient = poisoned[name].grad
        if gradient is None:
            # Inertial without field does not need absolute positions; field
            # mode uses proposal differences rather than observed velocities.
            assert (direction == 'field_residual' and name == 'velocities')
            continue
        valid = batch['player_mask'] if name == 'static' else observed
        assert torch.isfinite(gradient).all(), name
        assert not gradient[~valid].any(), name
    permutation = torch.tensor([3, 0, 2, 1])
    permuted = copy.deepcopy(batch)
    for name in ('dynamic', 'static', 'positions', 'velocities', 'orientation',
                 'raw_motion', 'player_mask', 'requested_player_mask'):
        permuted[name] = permuted[name][:, permutation]
    with torch.no_grad():
        result = network(permuted)['mean']
        expected = network(batch)['mean'][:, permutation]
    torch.testing.assert_close(result, expected, rtol=2e-5, atol=3e-6)


def test_real_field_signed_distances_rotation_translation_and_axes(batch):
    metadata = _field_metadata(batch, required=True)
    position = torch.tensor([10., 20.]).expand(2, 1, 1, 2).clone()
    velocity = torch.tensor([3., 4.]).expand_as(position).clone()
    features, normals = _field_features(position, velocity, metadata)
    torch.testing.assert_close(features[0, 0, 0, :4] * 25., torch.tensor([20., 110., 33.3, 10.]))
    torch.testing.assert_close(features[0, 0, 0, 4:8] * 10., torch.tensor([4., -3., -4., 3.]))
    torch.testing.assert_close(features[0, 0, 0, 8:10] * 10., torch.tensor([3., 4.]))
    angle = torch.tensor(0.7)
    rotation = torch.stack((torch.stack((angle.cos(), -angle.sin())),
                            torch.stack((angle.sin(), angle.cos()))))
    shift = torch.tensor([19., -8.])
    changed = copy.deepcopy(batch)
    changed['field_corners'] = batch['field_corners'] @ rotation.T + shift
    changed['field_axes'] = batch['field_axes'] @ rotation.T
    actual, rotated_normals = _field_features(position @ rotation.T + shift, velocity @ rotation.T,
                                              _field_metadata(changed, required=True))
    torch.testing.assert_close(actual, features, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(rotated_normals, normals @ rotation.T)
    # Outside-field points stay outside; distances become negative, no clamp.
    outside, _ = _field_features(position - torch.tensor([11., 0.]), velocity, metadata)
    assert outside[0, 0, 0, 3] < 0


def test_field_corners_required_axes_optional_and_winding_supported(batch):
    network = model()
    no_axes = {k: v for k, v in batch.items() if k != 'field_axes'}
    assert torch.isfinite(network(no_axes)['mean']).all()
    missing = {k: v for k, v in no_axes.items() if k != 'field_corners'}
    with pytest.raises(ValueError, match='requires observed transformed'):
        network(missing)
    assert torch.isfinite(model('inertial_control')(missing)['mean']).all()
    reversed_batch = copy.deepcopy(batch)
    reversed_batch['field_corners'] = reversed_batch['field_corners'].flip(1)
    assert _field_metadata(reversed_batch, True) is not None


@pytest.mark.parametrize('fault', ['degenerate', 'bow_tie', 'nonfinite', 'bad_axis', 'bad_shape'])
def test_invalid_field_metadata_fails_early(batch, fault):
    if fault == 'degenerate':
        batch['field_corners'][0, 1] = batch['field_corners'][0, 0]
    elif fault == 'bow_tie':
        batch['field_corners'] = batch['field_corners'][:, [0, 2, 1, 3]]
    elif fault == 'nonfinite':
        batch['field_corners'][0, 0, 0] = float('nan')
    elif fault == 'bad_axis':
        batch['field_axes'][0] *= 2.
    else:
        batch['field_corners'] = batch['field_corners'][:, :3]
    with pytest.raises(ValueError):
        model()(batch)


def test_field_and_context_players_nontrivially_change_correction(batch):
    network = model(activated=True)
    field = copy.deepcopy(batch)
    field['field_corners'] += torch.tensor([13., -7.])
    neighbor = copy.deepcopy(batch)
    # Player one is real but unrequested in play zero. Changing it must be able
    # to influence a requested player's vector interaction without future labels.
    neighbor['positions'][0, 1, -1] += torch.tensor([9., -5.])
    with torch.no_grad():
        original = network(batch)['mean'][0, 0]
        assert not torch.allclose(original, network(field)['mean'][0, 0])
        assert not torch.allclose(original, network(neighbor)['mean'][0, 0])
    # Direct residual test isolates geometry from the absolute-coordinate stem.
    data = _field_metadata(batch, True)
    geometry, ball, active = latest_geometry(batch)
    context = torch.zeros(2, 4, 16)
    position = geometry['positions'][:, :, None].expand(-1, -1, 5, -1)
    velocity = geometry['velocities'][:, :, None].expand_as(position)
    vector = network.vector_residual(context, position, velocity, geometry['orientation'],
                                      ball, active, network._clock(batch), data)
    assert torch.linalg.vector_norm(vector, dim=-1).max() < 1.


def test_inertial_acceleration_and_turning_analytic_evolving_state(batch):
    network = model('inertial_control')
    context = torch.zeros(2, 4, 16)
    geometry, _, active = latest_geometry(batch)
    geometry['velocities'] = torch.tensor([2., 0.]).expand(2, 4, 2).clone()
    geometry['orientation'] = torch.tensor([1., 0.]).expand(2, 4, 2).clone()
    proposal = torch.zeros(2, 4, 5, 2)
    with torch.no_grad():
        network.control[-1].bias[0] = torch.atanh(torch.tensor(2. / network.max_acceleration))
    residual, velocities, controls = network._rollout(context, proposal, geometry, active, network._clock(batch), None)
    n = torch.arange(1, 6).float()
    torch.testing.assert_close(velocities[0, 0, :, 0], 2. + 0.2 * n)
    torch.testing.assert_close(residual[0, 0, :, 0], 0.01 * n * (n + 1), atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(controls[0, 0, :, 0], torch.full((5,), 2.))
    with torch.no_grad():
        network.control[-1].bias.zero_()
        network.control[-1].bias[1] = torch.atanh(torch.tensor(1. / network.max_turn_rate))
    residual, velocities, controls = network._rollout(context, proposal, geometry, active, network._clock(batch), None)
    torch.testing.assert_close(velocities[0, 0], 2. * torch.stack(((0.1 * n).cos(), (0.1 * n).sin()), -1))
    torch.testing.assert_close(controls[0, 0, :, 1], torch.ones(5))
    assert residual[0, 0, -1, 1] > residual[0, 0, 0, 1] > 0
    # Check the actual next-step network input consumes evolving velocity and
    # heading, rather than repeatedly using the origin observation.
    seen = []
    hook = network.control[0].register_forward_pre_hook(lambda module, args: seen.append(args[0].detach().clone()))
    try:
        network._rollout(context, proposal, geometry, active, network._clock(batch), None)
    finally:
        hook.remove()
    assert len(seen) == 5
    torch.testing.assert_close(seen[1][0, 0, 16:18] * 10., velocities[0, 0, 0])
    assert not torch.equal(seen[0][0, 0, 18:20], seen[1][0, 0, 18:20])


def test_inertial_field_state_follows_corrected_proposal_not_auxiliary_path(batch):
    network = model('inertial_control')
    batch['velocities'].zero_()
    batch['velocities'][..., 0] = 0.1
    batch['orientation'].zero_()
    batch['orientation'][..., 0] = 1.
    # Ten-yard, accelerating proposal differs strongly from .1 yd/s inertial
    # motion. Include nonzero corrections and field-dependent feedback, so the
    # test checks the actual returned path rather than only the base proposal.
    physical = torch.stack((torch.tensor([0., 1., 3., 6., 10.]), torch.zeros(5)), -1)
    physical = physical.expand(2, 4, 5, 2).clone().requires_grad_()
    normalized = (physical - batch['target_mean']) / batch['target_std']
    network._proposal = lambda *args: (normalized, torch.zeros(2, 4, 16))
    class FieldControl(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.seen = []
        def forward(self, state):
            self.seen.append(state)
            # Only field distance and field normal velocity affect control;
            # no alternative direct proposal-input path can pass the test.
            acceleration = 0.1 + state[..., 30:31] * 0.2 + state[..., 34:35] * 0.01
            return torch.cat((acceleration, torch.full_like(acceleration, 0.07)), -1)
    controller = FieldControl()
    network.control = controller
    output = network(batch)['mean']
    displacement = output * batch['target_std'] + batch['target_mean']
    geometry, _, active = latest_geometry(batch)
    origin = geometry['positions']
    metadata = _field_metadata(batch, True)
    for step, state in enumerate(controller.seen):
        position = origin if step == 0 else origin + displacement[:, :, step - 1]
        if step == 0:
            velocity = geometry['velocities']
        else:
            previous = displacement[:, :, step - 2] if step > 1 else torch.zeros_like(origin)
            velocity = (displacement[:, :, step - 1] - previous) / 0.1
        expected = _field_features(position[:, :, None], velocity[:, :, None], metadata)[0][:, :, 0]
        torch.testing.assert_close(state[..., 27:38][active], expected[active], atol=2e-6, rtol=1e-5)
    assert (displacement - physical)[active].abs().sum() > 0
    # Field feedback stays differentiable through previous corrected positions.
    correction = displacement - physical
    correction[0, 0, -1].square().sum().backward()
    assert torch.isfinite(physical.grad).all()
    assert physical.grad[0, 0, 0].abs().sum() > 0


@pytest.mark.parametrize('initial_speed', [0.1, 0.2])
def test_braking_reversal_and_exact_stop_keep_motion_heading_coherent(batch, initial_speed):
    network = model('inertial_control')
    geometry, _, active = latest_geometry(batch)
    geometry['velocities'] = torch.tensor([initial_speed, 0.]).expand(2, 4, 2).clone()
    geometry['orientation'] = torch.tensor([1., 0.]).expand(2, 4, 2).clone()
    class BrakeThenAccelerate(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.seen = []
            self.raw = torch.nn.Parameter(torch.atanh(torch.tensor(2. / network.max_acceleration)))
        def forward(self, state):
            self.seen.append(state)
            # Brake only on step one; then accelerate along the newly recorded
            # motion direction. Old code incorrectly keeps +x after reversing.
            sign = -1 if len(self.seen) == 1 else 1
            return torch.stack((sign * self.raw.expand_as(state[..., 0]), torch.zeros_like(state[..., 0])), -1)
    controller = BrakeThenAccelerate()
    network.control = controller
    residual, velocities, _ = network._rollout(torch.zeros(2, 4, 16), torch.zeros(2, 4, 5, 2),
                                              geometry, active, network._clock(batch), None)
    if initial_speed == 0.1:
        torch.testing.assert_close(velocities[0, 0, :, 0], torch.tensor([-0.1, -0.3, -0.5, -0.7, -0.9]))
        torch.testing.assert_close(controller.seen[1][0, 0, 18:20], torch.tensor([-1., 0.]))
    else:
        assert velocities[0, 0, 0].count_nonzero() == 0
        torch.testing.assert_close(controller.seen[1][0, 0, 18:20], torch.tensor([1., 0.]))
        torch.testing.assert_close(velocities[0, 0, :, 0], torch.tensor([0., 0.2, 0.4, 0.6, 0.8]))
    for step in range(1, 5):
        velocity = velocities[:, :, step - 1]
        speed = torch.linalg.vector_norm(velocity, dim=-1, keepdim=True)
        moving = active & (speed[..., 0] > 0)
        torch.testing.assert_close(controller.seen[step][..., 18:20][moving],
                                   (velocity / speed.clamp_min(1e-6))[moving])
    residual[active].square().mean().backward()
    assert torch.isfinite(controller.raw.grad) and controller.raw.grad.abs() > 0


def test_clock_shift_is_not_extra_displacement_time_and_zero_motion_is_safe(batch):
    network = model('inertial_control')
    shifted = copy.deepcopy(batch)
    shifted['forecast_shift'] += 8
    clock = network._clock(batch) * 5.
    torch.testing.assert_close(clock[0, 0], torch.tensor([0.1, -0.1, 0.4]))
    torch.testing.assert_close(network._clock(batch)[..., 0], network._clock(shifted)[..., 0])
    # Constant controls ignore clock: shifted pass metadata must not integrate
    # additional motion. At rest, observed facing supplies initial acceleration.
    with torch.no_grad():
        network.control[-1].bias[0] = 0.2
    batch['velocities'].zero_()
    batch['orientation'].zero_()
    shifted['velocities'].zero_()
    shifted['orientation'].zero_()
    a = network(batch)['mean']
    b = network(shifted)['mean']
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    a.square().mean().backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in network.parameters())


def test_final_step_gradient_traverses_earlier_controls(batch):
    network = model('inertial_control', activated=True)
    context = torch.zeros(2, 4, 16, requires_grad=True)
    geometry, _, active = latest_geometry(batch)
    proposal = torch.zeros(2, 4, 5, 2, requires_grad=True)
    seen = []
    def retain(module, args, output):
        output.retain_grad()
        seen.append(output)
    hook = network.control.register_forward_hook(retain)
    try:
        residual, _, _ = network._rollout(context, proposal, geometry, active,
                                          network._clock(batch), _field_metadata(batch, True))
        residual[0, 0, -1].square().sum().backward()
    finally:
        hook.remove()
    assert len(seen) == 5
    assert seen[0].grad[0, 0].abs().sum() > 0
    assert seen[-1].grad[0, 0].abs().sum() > 0
    assert torch.isfinite(context.grad).all()
    assert torch.isfinite(proposal.grad).all()
    assert proposal.grad[0, 0, 0].abs().sum() > 0


@pytest.mark.parametrize('direction', DIRECTIONS)
def test_state_dict_roundtrip_and_inference_mode(batch, direction):
    network = model(direction, activated=True)
    restored = model(direction)
    restored.load_state_dict(copy.deepcopy(network.state_dict()), strict=True)
    with torch.inference_mode():
        expected = network(batch)
        actual = restored(batch)
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)


@pytest.mark.parametrize('direction', DIRECTIONS)
def test_singleton_scene_and_valid_nonfinite_fail_fast(batch, direction):
    batch['player_mask'].zero_()
    batch['player_mask'][:, 0] = True
    batch['requested_player_mask'] = batch['player_mask'].clone()
    network = model(direction, activated=True)
    output = network(batch)['mean']
    assert torch.isfinite(output).all()
    output[:, 0].square().mean().backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in network.parameters())
    batch['positions'][0, 0, -1, 0] = float('nan')
    with pytest.raises(ValueError, match='Nonfinite valid observation'):
        network(batch)


@pytest.mark.parametrize('direction', DIRECTIONS)
def test_displacement_normalization_exact_once(batch, direction):
    network = model(direction)
    # A known constant-velocity physical proposal and zero controls make mean
    # independent of normalization center, scale, pass shift and origin position.
    physical = torch.arange(1, 6)[None, None, :, None] * torch.tensor([0.2, -0.3])
    physical = physical.expand(2, 4, -1, -1)
    normalized = (physical - batch['target_mean']) / batch['target_std']
    network._proposal = lambda data, active, observed: (normalized, torch.zeros(2, 4, 16))
    actual = network(batch)['mean']
    torch.testing.assert_close(actual[batch['player_mask']], normalized[batch['player_mask']], atol=1e-7, rtol=1e-6)
    torch.testing.assert_close((actual * batch['target_std'] + batch['target_mean'])[batch['player_mask']],
                               physical[batch['player_mask']], atol=3e-7, rtol=1e-6)


@pytest.mark.parametrize('direction', DIRECTIONS)
def test_nonzero_physical_correction_scaled_once(batch, direction):
    network = model(direction)
    context = torch.zeros(2, 4, 16)
    normalized = torch.zeros(2, 4, 5, 2)
    network._proposal = lambda *args: (normalized, context)
    if direction == 'field_residual':
        class FixedVector(torch.nn.Module):
            def forward(self, context, position, *args):
                return torch.tensor([0.2, -0.3]).expand_as(position)
        network.vector_residual = FixedVector()
        elapsed = torch.arange(1, 6).float() * 0.1
        correction = network.residual_limit * (elapsed / 2.).tanh()[:, None] * torch.tensor([0.2, -0.3])
    else:
        batch['velocities'].zero_()
        batch['orientation'].zero_()
        batch['orientation'][..., 0] = 1.
        with torch.no_grad():
            network.control[-1].bias[0] = torch.atanh(torch.tensor(2. / network.max_acceleration))
        n = torch.arange(1, 6).float()
        correction = torch.stack((0.01 * n * (n + 1), torch.zeros_like(n)), -1)
    actual = network(batch)['mean']
    expected = (correction / batch['target_std']).expand(2, 4, 5, 2)
    torch.testing.assert_close(actual[batch['player_mask']], expected[batch['player_mask']], atol=2e-7, rtol=1e-5)


def test_rotated_metadata_validation_under_autocast(batch):
    angle = torch.tensor(0.42)
    rotation = torch.stack((torch.stack((angle.cos(), -angle.sin())),
                            torch.stack((angle.sin(), angle.cos()))))
    batch['field_corners'] = batch['field_corners'] @ rotation.T
    batch['field_axes'] = batch['field_axes'] @ rotation.T
    with torch.autocast('cpu', dtype=torch.bfloat16):
        assert _field_metadata(batch, True) is not None


@pytest.mark.parametrize('kwargs', [{'direction': 'energy_refinement'}, {'horizon': 0}, {'horizon': 129},
                                   {'geometry_dim': 0}, {'proposal_weight': -1}, {'max_turn_rate': float('nan')}])
def test_bad_configuration(kwargs):
    with pytest.raises(ValueError):
        model(**kwargs)
