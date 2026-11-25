"""Behavioral checks for the writeup-inspired masked hierarchical GRU."""

from copy import deepcopy
import math

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from nfl_coarse_to_fine import CoarseToFineModel, _LinearInterpolation
from nfl_losses import trajectory_loss


@pytest.fixture(scope='module', autouse=True)
def threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(4)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def seed():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2026)
        yield


@pytest.fixture
def batch():
    history = torch.zeros(2, 20, dtype=torch.bool)
    history[0, -7:] = True
    history[1, [2, 4, 7]] = True
    return {'dynamic': torch.randn(2, 4, 20, 10),
            'static': torch.randn(2, 4, 12),
            'player_mask': torch.tensor([[True, True, False, True], [False, True, False, False]]),
            'history_mask': history,
            'positions': torch.randn(2, 4, 20, 2) * 5 + 30,
            'velocities': torch.randn(2, 4, 20, 2) * 3,
            'orientation': torch.nn.functional.normalize(torch.randn(2, 4, 20, 2), dim=-1),
            'ball': torch.tensor([[45., 25.], [50., 30.]]),
            'target_mean': torch.tensor([2.486389, -0.000334]),
            'target_std': torch.tensor([3.991773, 3.728389])}


def small(**kwargs):
    config = dict(hidden_dim=16, layers=2, heads=4, horizon=16, dropout=0.0)
    config.update(kwargs)
    return CoarseToFineModel(**config)


def clone(batch):
    return {name: value.clone() for name, value in batch.items()}


@pytest.mark.parametrize('neighbor_gate', [True, False])
@pytest.mark.parametrize('hierarchical', [True, False])
def test_contract_and_toggles(batch, neighbor_gate, hierarchical):
    model = small(neighbor_gate=neighbor_gate, hierarchical=hierarchical).eval()
    output = model(batch)
    assert set(output) == {'mean', 'raw_variance', 'auxiliary_mean', 'auxiliary_raw_variance'}
    for name, value in output.items():
        assert value.shape == (2, 4, 16, 4 if name.startswith('auxiliary') else 2)
        assert torch.isfinite(value).all()
        assert torch.count_nonzero(value[~batch['player_mask']]) == 0
    assert model.level_sizes == ((2, 4, 8, 16) if hierarchical else (16,))


def zero_levels(model):
    with torch.no_grad():
        for level in model.trajectory_levels:
            for parameter in level.parameters():
                parameter.zero_()


@pytest.mark.parametrize('horizon', [1, 15, 48])
@pytest.mark.parametrize('hierarchical', [True, False])
def test_interpolation_anchor_and_single_normalization(batch, horizon, hierarchical):
    model = small(horizon=horizon, hierarchical=hierarchical).eval()
    zero_levels(model)
    first = model.trajectory_levels[0]
    # Constant speed in physical yards. All subsequent residuals are zero.
    time = torch.linspace(0, horizon, first.points + 1)[1:]
    controls = torch.stack((time * 2, -time), dim=-1)
    with torch.no_grad():
        first.network[-1].bias.copy_(controls.flatten())
        path = model.decode_displacement(torch.randn(3, 16))
        output = model(batch)
    time = torch.arange(horizon + 1)
    expected = torch.stack((time * 2, -time), dim=-1).float()
    torch.testing.assert_close(path, expected.expand_as(path), atol=1e-5, rtol=1e-6)
    assert torch.equal(path[:, 0], torch.zeros(3, 2))
    restored = output['mean'][batch['player_mask']] * batch['target_std'] + batch['target_mean']
    torch.testing.assert_close(restored, expected[1:].expand_as(restored), atol=1e-5, rtol=1e-6)
    assert restored[0, 0, 0] == pytest.approx(2.0)  # Future frame 1, not the zero anchor.


def test_intermediate_residual_is_interpolated_and_preserves_anchor():
    model = small().eval()
    zero_levels(model)
    with torch.no_grad():
        # At quarter resolution, t=4 receives an eight-yard residual.
        model.trajectory_levels[1].network[-1].bias[0] = 8
        path = model.decode_displacement(torch.zeros(1, 16))[0]
    torch.testing.assert_close(path[:5, 0], torch.tensor([0., 2., 4., 6., 8.]))
    assert torch.equal(path[0], torch.zeros(2))
    assert torch.equal(path[-1], torch.zeros(2))


def perturb_neighbor(batch):
    changed = clone(batch)
    changed['dynamic'][0, 1] += 7
    changed['positions'][0, 1] += torch.tensor([10., -5.])
    changed['velocities'][0, 1] += 3
    return changed


def test_gate_intervention_and_neighbor_influence(batch):
    model = small().eval()
    changed = perturb_neighbor(batch)
    with torch.no_grad():
        model.gate.weight.zero_()
        model.gate.bias.fill_(-100)
        closed = model(batch)
        closed_changed = model(changed)
        model.gate.bias.fill_(100)
        opened = model(batch)
        opened_changed = model(changed)
    for name in closed:
        torch.testing.assert_close(closed[name][0, 0], closed_changed[name][0, 0], atol=0, rtol=0)
        torch.testing.assert_close(opened[name][1], opened_changed[name][1], atol=0, rtol=0)
    assert not torch.allclose(opened['mean'][0, 0], opened_changed['mean'][0, 0])
    assert not torch.allclose(closed['mean'][0, 1], closed_changed['mean'][0, 1])
    ungated = small(neighbor_gate=False).eval()
    ungated.load_state_dict({name: value for name, value in model.state_dict().items()
                            if not name.startswith('gate.')})
    with torch.no_grad():
        ungated_output = ungated(batch)
    for name in opened:
        torch.testing.assert_close(ungated_output[name], opened[name])


def poison(batch):
    result = clone(batch)
    valid = batch['player_mask'][:, :, None] & batch['history_mask'][:, None]
    for name in ('dynamic', 'positions', 'velocities', 'orientation'):
        result[name] = result[name].masked_fill(~valid[..., None], float('nan'))
    result['static'] = result['static'].masked_fill(~batch['player_mask'][..., None], float('inf'))
    return result


def test_poisoned_player_and_frame_padding_are_inert(batch):
    model = small().eval()
    poisoned = poison(batch)
    extended = clone(poisoned)
    for name in ('dynamic', 'static', 'positions', 'velocities', 'orientation'):
        padding = torch.full_like(extended[name][:, :2], float('nan'))
        extended[name] = torch.cat((extended[name], padding), dim=1)
    extended['player_mask'] = torch.cat((extended['player_mask'], torch.zeros(2, 2, dtype=torch.bool)), dim=1)
    with torch.no_grad():
        expected, actual, larger = model(batch), model(poisoned), model(extended)
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name], atol=0, rtol=0)
        torch.testing.assert_close(larger[name][:, :4], expected[name])
        assert torch.isfinite(larger[name]).all()
        assert torch.count_nonzero(larger[name][:, 4:]) == 0


def test_short_history_is_chronological_and_padding_location_independent(batch):
    model = small().eval()
    compact = clone(batch)
    for index in range(2):
        valid = batch['history_mask'][index]
        count = int(valid.sum())
        compact['history_mask'][index] = False
        compact['history_mask'][index, :count] = True
        for name in ('dynamic', 'positions', 'velocities', 'orientation'):
            compact[name][index] = float('nan')
            compact[name][index, :, :count] = batch[name][index, :, valid]
    with torch.no_grad():
        expected, actual = model(batch), model(compact)
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name], atol=2e-6, rtol=2e-5)
    changed = clone(batch)
    changed['dynamic'][0, 0, -7:-1] += 4
    with torch.no_grad():
        historical_change = model(changed)
    assert not torch.allclose(historical_change['mean'][0, 0], expected['mean'][0, 0])


@pytest.mark.parametrize('neighbor_gate,hierarchical', [(True, True), (False, False)])
def test_finite_backward_through_external_gaussian_loss(batch, neighbor_gate, hierarchical):
    model = small(neighbor_gate=neighbor_gate, hierarchical=hierarchical).train()
    inputs = poison(batch)
    for name in ('dynamic', 'static', 'positions', 'velocities', 'orientation', 'ball'):
        inputs[name].requires_grad_()
    output = model(inputs)
    mask = batch['player_mask'][:, :, None].expand(-1, -1, 16).clone()
    mask[:, :, -3:] = False
    labels = {'target_mask': mask,
              'target': torch.randn(2, 4, 16, 2).masked_fill(~mask[..., None], float('nan')),
              'auxiliary_target': torch.randn(2, 4, 16, 4).masked_fill(~mask[..., None], float('nan'))}
    loss = trajectory_loss(output, labels, kind='gnll')
    assert torch.isfinite(loss)
    loss.backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
    observed = batch['player_mask'][:, :, None] & batch['history_mask'][:, None]
    for name in ('dynamic', 'positions', 'velocities', 'orientation'):
        gradient = inputs[name].grad
        assert torch.isfinite(gradient).all(), name
        assert torch.count_nonzero(gradient[~observed]) == 0, name
        assert torch.count_nonzero(gradient[observed]) > 0, name
    assert torch.count_nonzero(inputs['static'].grad[~batch['player_mask']]) == 0


@pytest.mark.parametrize('hierarchical', [True, False])
def test_player_permutation_equivariance(batch, hierarchical):
    model = small(hierarchical=hierarchical).eval()
    permutation = torch.tensor([2, 3, 0, 1])
    permuted = clone(batch)
    for name in ('dynamic', 'static', 'player_mask', 'positions', 'velocities', 'orientation'):
        permuted[name] = permuted[name][:, permutation]
    with torch.no_grad():
        expected, actual = model(batch), model(permuted)
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name][:, permutation], atol=2e-6, rtol=2e-5)


def test_empty_play_singleton_and_no_label_use(batch):
    model = small().eval()
    empty = poison(batch)
    empty['player_mask'][0] = False
    empty['history_mask'][0] = False
    empty['ball'][0] = float('nan')
    with torch.no_grad():
        actual = model(empty)
    assert all(torch.isfinite(value).all() and torch.count_nonzero(value[0]) == 0
               for value in actual.values())
    singleton = {name: value[1:2].clone() if value.ndim > 1 else value.clone()
                 for name, value in batch.items()}
    for name in ('dynamic', 'static', 'player_mask', 'positions', 'velocities', 'orientation'):
        singleton[name] = singleton[name][:, 1:2]
    with torch.no_grad():
        single = model(singleton)
        plain = model(batch)
        labels = dict(batch, target=torch.full((2, 4, 16, 2), float('nan')),
                      auxiliary_target=torch.full((2, 4, 16, 4), float('inf')),
                      target_mask=torch.zeros(2, 4, 16, dtype=torch.bool))
        with_labels = model(labels)
    for name in plain:
        torch.testing.assert_close(single[name][0, 0], plain[name][1, 1], atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(with_labels[name], plain[name], atol=0, rtol=0)


@pytest.mark.parametrize('field', ['dynamic', 'static', 'positions', 'velocities', 'orientation', 'ball'])
def test_nonfinite_observed_inputs_fail_early(batch, field):
    if field == 'ball':
        batch[field][0, 0] = float('nan')
    elif field == 'static':
        batch[field][0, 0, 0] = float('nan')
    else:
        batch[field][0, 0, -1, 0] = float('nan')
    with pytest.raises(ValueError, match=field):
        small()(batch)


def test_masks_statistics_and_missing_history_fail_early(batch):
    bad = clone(batch)
    bad['history_mask'] = bad['history_mask'].float()
    with pytest.raises(ValueError, match='history_mask'):
        small()(bad)
    bad = clone(batch)
    bad['target_std'][0] = 0
    with pytest.raises(ValueError, match='target_std'):
        small()(bad)
    bad = clone(batch)
    bad['history_mask'][0] = False
    with pytest.raises(ValueError, match='observed history'):
        small()(bad)


@pytest.mark.parametrize('options', [{'hidden_dim': 15}, {'layers': 0}, {'heads': 0},
                                    {'horizon': 0}, {'dropout': 1.0}, {'neighbor_gate': 1}])
def test_invalid_configuration(options):
    with pytest.raises(ValueError):
        small(**options)


def explicit_neighbor_context(model, temporal, clean, player, history):
    """Original expanded equations, kept only as an independent small oracle."""
    b, p, t, width = temporal.shape
    temporal = temporal.permute(0, 2, 1, 3)
    position = clean['positions'].permute(0, 2, 1, 3)
    velocity = clean['velocities'].permute(0, 2, 1, 3)
    orientation = clean['orientation'].permute(0, 2, 1, 3)
    geometry = torch.cat(((position[:, :, None] - position[:, :, :, None]) / 20,
                          (velocity[:, :, None] - velocity[:, :, :, None]) / 10,
                          orientation[:, :, None].expand(-1, -1, p, -1, -1)), dim=-1)
    features = torch.cat((temporal[:, :, None].expand(-1, -1, p, -1, -1), geometry), dim=-1)
    head_width = width // model.heads
    query = model.query(temporal).reshape(b, t, p, model.heads, head_width)
    key = model.key(features).reshape(b, t, p, p, model.heads, head_width)
    value = model.value(features).reshape(b, t, p, p, model.heads, head_width)
    scores = torch.einsum('btihd,btijhd->bthij', query, key) / math.sqrt(head_width)
    valid = (player[:, None, :, None] & player[:, None, None, :] &
             history[:, :, None, None] &
             ~torch.eye(p, device=temporal.device, dtype=torch.bool)[None, None])
    has_neighbor = valid.any(dim=-1)
    scores = scores.masked_fill(~valid[:, :, None], -torch.inf)
    scores = torch.where(has_neighbor[:, :, None, :, None], scores, 0)
    weights = scores.softmax(dim=-1).masked_fill(~valid[:, :, None], 0)
    context = torch.einsum('bthij,btijhd->btihd', model.attention_dropout(weights), value)
    context = model.attention_output(context.reshape(b, t, p, width))
    context = context.masked_fill(~has_neighbor[..., None], 0)
    if model.gate is not None:
        context = context * torch.sigmoid(model.gate(torch.cat((temporal, context), dim=-1)))
    return context.permute(0, 2, 1, 3)


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('neighbor_gate', [True, False])
@pytest.mark.parametrize('dropout', [0.0, 0.25])
def test_factorization_matches_expanded_outputs_and_gradients(batch, dtype, neighbor_gate, dropout):
    model = small(neighbor_gate=neighbor_gate, dropout=dropout).to(dtype).train()
    # Nonzero biases matter: dropout does not preserve the sum of weights.
    with torch.no_grad():
        model.key.bias.copy_(torch.linspace(-0.4, 0.7, 16, dtype=dtype))
        model.value.bias.copy_(torch.linspace(0.3, -0.8, 16, dtype=dtype))
    reference = deepcopy(model)
    observed = batch['player_mask'][:, :, None] & batch['history_mask'][:, None]
    temporal = torch.randn(2, 4, 20, 16, dtype=dtype).masked_fill(~observed[..., None], 0)
    geometry = {name: batch[name].to(dtype).masked_fill(~observed[..., None], 0)
                for name in ('positions', 'velocities', 'orientation')}
    inputs = [temporal.detach().requires_grad_(),
              *(value.detach().requires_grad_() for value in geometry.values())]
    reference_inputs = [value.detach().clone().requires_grad_() for value in inputs]
    actual_geometry = dict(zip(geometry, inputs[1:]))
    reference_geometry = dict(zip(geometry, reference_inputs[1:]))
    torch.manual_seed(123)
    actual = model._neighbor_context(inputs[0], actual_geometry,
                                     batch['player_mask'], batch['history_mask'])
    torch.manual_seed(123)
    expected = explicit_neighbor_context(reference, reference_inputs[0], reference_geometry,
                                         batch['player_mask'], batch['history_mask'])
    tolerance = dict(atol=3e-6, rtol=3e-5) if dtype == torch.float32 else dict(atol=2e-12, rtol=2e-11)
    torch.testing.assert_close(actual, expected, **tolerance)
    module_names = ['query', 'key', 'value', 'attention_output'] + (['gate'] if neighbor_gate else [])
    parameters = [parameter for name in module_names for parameter in getattr(model, name).parameters()]
    reference_parameters = [parameter for name in module_names
                            for parameter in getattr(reference, name).parameters()]
    upstream = torch.randn_like(actual)
    actual_gradients = torch.autograd.grad(actual, inputs + parameters, grad_outputs=upstream)
    expected_gradients = torch.autograd.grad(expected, reference_inputs + reference_parameters,
                                           grad_outputs=upstream)
    for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients, strict=True):
        assert torch.isfinite(actual_gradient).all()
        torch.testing.assert_close(actual_gradient, expected_gradient, **tolerance)


def test_neighbor_context_does_not_materialize_pairwise_hidden_width():
    # Use the full player count/width but a small CPU batch. Check dispatched
    # intermediates, including reshaped einsum temporaries, not just saved outputs.
    b, p, t, width = 2, 22, 20, 128
    model = small(hidden_dim=width).eval()
    temporal = torch.randn(b, p, t, width, requires_grad=True)
    geometry = {name: torch.randn(b, p, t, 2, requires_grad=True)
                for name in ('positions', 'velocities', 'orientation')}
    player, history = torch.ones(b, p, dtype=torch.bool), torch.ones(b, t, dtype=torch.bool)

    class TensorSizes(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.maximum_elements = 0

        def __torch_dispatch__(self, function, types, args=(), kwargs=None):
            output = function(*args, **(kwargs or {}))
            values = output if isinstance(output, (list, tuple)) else (output,)
            for value in values:
                if isinstance(value, torch.Tensor):
                    self.maximum_elements = max(self.maximum_elements, value.numel())
            return output

    with TensorSizes() as sizes:
        result = model._neighbor_context(temporal, geometry, player, history)
        result.square().mean().backward()
    pairwise_hidden_elements = b * t * p * p * width
    assert sizes.maximum_elements < pairwise_hidden_elements
    assert torch.isfinite(result).all() and torch.isfinite(temporal.grad).all()


@pytest.mark.parametrize('neighbor_gate,hierarchical', [(True, True), (False, False)])
def test_cpu_autocast_packed_history_and_finite_backward(batch, monkeypatch,
                                                        neighbor_gate, hierarchical):
    model = small(neighbor_gate=neighbor_gate, hierarchical=hierarchical).train()
    inputs = poison(batch)
    inputs['dynamic'].requires_grad_()
    encoded_dtypes, copied_dtypes = [], []
    original_index_copy = torch.Tensor.index_copy

    def strict_index_copy(destination, dimension, index, source):
        # CPU autocast may promote mixed operands implicitly; enforce CUDA's
        # dtype contract here so this regression also fails before the fix on CPU.
        assert destination.dtype == source.dtype
        copied_dtypes.append(source.dtype)
        return original_index_copy(destination, dimension, index, source)

    def record_gru_dtype(module, arguments, output):
        encoded_dtypes.append(output[0].data.dtype)

    monkeypatch.setattr(torch.Tensor, 'index_copy', strict_index_copy)
    handle = model.temporal_encoder.register_forward_hook(record_gru_dtype)
    mask = batch['player_mask'][:, :, None].expand(-1, -1, model.horizon)
    labels = {'target_mask': mask,
              'target': torch.randn(2, 4, model.horizon, 2),
              'auxiliary_target': torch.randn(2, 4, model.horizon, 4)}
    try:
        with torch.autocast('cpu', dtype=torch.bfloat16):
            output = model(inputs)
            loss = trajectory_loss(output, labels, kind='gnll')
        loss.backward()
    finally:
        handle.remove()
    assert encoded_dtypes == [torch.bfloat16]  # Exercise an actual low-precision GRU.
    assert copied_dtypes == [torch.float32]
    assert torch.isfinite(loss)
    for name, value in output.items():
        assert torch.isfinite(value).all(), name
        assert torch.count_nonzero(value[~batch['player_mask']]) == 0, name
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
    observed = batch['player_mask'][:, :, None] & batch['history_mask'][:, None]
    assert torch.isfinite(inputs['dynamic'].grad).all()
    assert torch.count_nonzero(inputs['dynamic'].grad[~observed]) == 0
    assert torch.count_nonzero(inputs['dynamic'].grad[observed]) > 0


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('source_knots,output_knots', [
    (2, 2), (2, 3), (3, 8), (3, 5), (7, 13), (13, 25), (25, 49), (1, 4), (5, 1),
])
def test_fixed_interpolation_matches_linear_outputs_and_gradients(dtype, source_knots, output_knots):
    interpolation = _LinearInterpolation(source_knots, output_knots).to(dtype=dtype)
    path = torch.randn(3, source_knots, 2, dtype=dtype, requires_grad=True)
    reference_path = path.detach().clone().requires_grad_()
    actual = interpolation(path)
    expected = torch.nn.functional.interpolate(
        reference_path.transpose(1, 2), size=output_knots,
        mode='linear', align_corners=True,
    ).transpose(1, 2)
    tolerance = dict(atol=3e-6, rtol=3e-5) if dtype == torch.float32 else dict(atol=3e-14, rtol=3e-13)
    torch.testing.assert_close(actual, expected, **tolerance)
    torch.testing.assert_close(actual[:, 0], path[:, 0], atol=0, rtol=0)
    if output_knots > 1:
        torch.testing.assert_close(actual[:, -1], path[:, -1], atol=0, rtol=0)
    upstream = torch.randn_like(actual)
    actual_gradient, = torch.autograd.grad(actual, path, grad_outputs=upstream)
    expected_gradient, = torch.autograd.grad(expected, reference_path, grad_outputs=upstream)
    torch.testing.assert_close(actual_gradient, expected_gradient, **tolerance)
    assert not interpolation.weight.requires_grad
    assert not interpolation.state_dict()  # No new checkpoint requirements.


@pytest.mark.parametrize('horizon', [1, 15, 48])
def test_decoder_matrix_backward_is_repeatable_under_strict_determinism(horizon, monkeypatch):
    model = small(horizon=horizon).eval()
    context = torch.randn(3, 16)
    previous = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()

    def forbidden_interpolate(*arguments, **keywords):
        raise AssertionError('Trajectory decoder must use fixed matrix interpolation')

    monkeypatch.setattr(torch.nn.functional, 'interpolate', forbidden_interpolate)
    results, gradients = [], []
    try:
        torch.use_deterministic_algorithms(True, warn_only=False)
        for _ in range(2):
            value = context.clone().requires_grad_()
            result = model.decode_displacement(value)
            gradient = torch.autograd.grad(result.square().sum(),
                                           [value, *model.trajectory_levels.parameters()])
            results.append(result.detach())
            gradients.append(gradient)
        assert torch.are_deterministic_algorithms_enabled()
        assert not torch.is_deterministic_algorithms_warn_only_enabled()
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=previous_warn_only)
    assert torch.equal(results[0][:, 0], torch.zeros(3, 2))
    torch.testing.assert_close(results[0], results[1], atol=0, rtol=0)
    for first, second in zip(gradients[0], gradients[1], strict=True):
        assert torch.isfinite(first).all()
        torch.testing.assert_close(first, second, atol=0, rtol=0)
