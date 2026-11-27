"""Bounded synthetic CPU mechanism checks; no forecast accuracy claims."""

import copy
import io

import pytest
import torch

from nfl_champion_context import ChampionObservationEncoder
from nfl_discovery_paths import (
    DiscoveryPathModel, decode_adaptive_segments, masked_temporal_average, training_objective,
)
from nfl_exploration_common import request_mask


DIRECTIONS = DiscoveryPathModel.directions


@pytest.fixture(autouse=True)
def cpu_state():
    threads, state = torch.get_num_threads(), torch.get_rng_state()
    torch.set_num_threads(1)
    torch.random.default_generator.manual_seed(419)
    yield
    torch.set_rng_state(state)
    torch.set_num_threads(threads)


def batch(horizon=8):
    generator = torch.Generator(device='cpu').manual_seed(273)
    normal = lambda *shape: torch.randn(*shape, generator=generator)
    players = torch.tensor([[True, True, True, False], [True, True, False, False]])
    history = torch.arange(20)[None] >= torch.tensor([[3], [8]])
    observed = players[..., None] & history[:, None]
    result = dict(dynamic=normal(2, 4, 20, 10), static=normal(2, 4, 12),
                  player_mask=players, history_mask=history,
                  positions=normal(2, 4, 20, 2), velocities=normal(2, 4, 20, 2),
                  orientation=normal(2, 4, 20, 2), ball=normal(2, 2),
                  target_mean=torch.tensor([3., -2.]), target_std=torch.tensor([4., 0.5]),
                  forecast_horizon=torch.tensor([horizon, max(1, horizon - 2)]),
                  forecast_shift=torch.tensor([7, 13]),
                  requested_player_mask=torch.tensor([[True, False, True, False], [False, True, False, False]]))
    for key in ('dynamic', 'positions', 'velocities', 'orientation'):
        result[key][~observed] = torch.nan
    result['static'][~players] = torch.inf
    mask = request_mask(result, horizon)
    truth = normal(2, 4, horizon, 2) * 2
    result.update(target=((truth - result['target_mean']) / result['target_std']).masked_fill(~mask[..., None], torch.nan),
                  target_mask=mask)
    return result


def model(direction, **kwargs):
    options = dict(hidden_dim=16, horizon=8, feature_multiplier=2, layers=1,
                   heads=4, dropout=0., num_segments=3, num_controls=4)
    options.update(kwargs)
    return DiscoveryPathModel(direction=direction, **options)


@pytest.mark.parametrize('direction', DIRECTIONS)
def test_training_step_has_finite_real_gradients_and_explicit_recipe(direction):
    data, net = batch(), model(direction)
    data['dynamic'].requires_grad_()
    data['static'].requires_grad_()
    data['target'].requires_grad_()
    generator = torch.Generator(device='cpu').manual_seed(183)
    state = generator.get_state().clone()
    optimizer = torch.optim.SGD(net.parameters(), lr=1e-3)
    before = {name: value.detach().clone() for name, value in net.named_parameters()}
    losses = training_objective(net, data, generator=generator)
    assert torch.equal(state, generator.get_state())
    assert all(value.ndim == 0 and torch.isfinite(value) for value in losses.values())
    torch.testing.assert_close(losses['loss'], losses['position_mse_yards2'] + .1 * losses['auxiliary_loss_yards2'])
    if direction == 'multiscale_path':
        torch.testing.assert_close(losses['auxiliary_loss_yards2'], .5 * (losses['coarse_mse_yards2'] + losses['fine_mse_yards2']))
    else:
        assert losses['increment_mse_yards2'] is losses['auxiliary_loss_yards2']
    losses['loss'].backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
               for parameter in net.parameters())
    assert net.encoder.sequence_stem.stem.weight.grad.abs().sum() > 0
    for name, parameter in net.named_parameters():
        if not name.startswith('encoder.'):
            assert parameter.grad.abs().sum() > 0, name
    observed = data['player_mask'][..., None] & data['history_mask'][:, None]
    for key, valid in [('dynamic', observed), ('static', data['player_mask']), ('target', data['target_mask'])]:
        assert torch.isfinite(data[key].grad).all()
        assert not data[key].grad[~valid].any()
    optimizer.step()
    assert any(not torch.equal(before[name], value) for name, value in net.named_parameters())
    assert all(torch.isfinite(value).all() for value in net.parameters())


@pytest.mark.parametrize('direction', DIRECTIONS)
def test_forward_never_reads_labels_normalizes_once_and_uses_frame_time(direction):
    data, net = batch(), model(direction).eval()
    observations = {name: value for name, value in data.items() if name not in ('target', 'target_mask')}
    with torch.no_grad():
        result = net(observations)
        trapped = net(dict(observations, target=object(), target_mask=object(), auxiliary_target=object()))
        shifted = net(dict(observations, forecast_shift=torch.tensor([0, 90])))
    mask = result['forecast_mask']
    assert isinstance(net.encoder, ChampionObservationEncoder)
    for other in (trapped, shifted):
        torch.testing.assert_close(other['mean'], result['mean'], atol=0, rtol=0)
    physical = result['mean'] * data['target_std'] + data['target_mean']
    torch.testing.assert_close(physical, result['physical_displacement'], atol=5e-7, rtol=1e-5)
    torch.testing.assert_close(result['mean'], (result['physical_displacement'] - data['target_mean']) / data['target_std'], atol=0, rtol=0)
    assert not result['physical_displacement'][~mask].any()
    assert not result['mean'][~mask].eq(0).all()
    torch.testing.assert_close(result['physical_time'], torch.arange(1, 9).float() * .1, atol=0, rtol=0)
    for key in net.dummy_compatibility_fields:
        assert not result[key].any()
    assert result['auxiliary_mean'].shape == (2, 4, 8, 4)


@pytest.mark.parametrize('direction', DIRECTIONS)
def test_physical_mse_matches_manual_with_nontrivial_source_mean_and_scale(direction):
    data, net = batch(), model(direction).eval()
    output = net(data)
    mask = output['forecast_mask']
    expected = ((output['mean'][mask] - data['target'][mask]) * data['target_std']).square().mean()
    losses = net.training_objective(data)
    torch.testing.assert_close(losses['position_mse_yards2'], expected)
    alternate = dict(data, target_mean=torch.tensor([-7., 8.]), target_std=torch.tensor([.2, 13.]))
    truth = data['target'] * data['target_std'] + data['target_mean']
    alternate['target'] = (truth - alternate['target_mean']) / alternate['target_std']
    second = net.training_objective(alternate)
    torch.testing.assert_close(second['loss'], losses['loss'], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize('direction', ['adaptive_segments', 'endpoint_shape'])
def test_increment_supervision_matches_manual_origin_and_excludes_padded_tail(direction):
    data, net = batch(), model(direction).eval()
    output = net(data)
    mask = output['forecast_mask']
    truth = (data['target'] * data['target_std'] + data['target_mean']).masked_fill(~mask[..., None], 0.)
    physical = output['physical_displacement']
    zero = physical.new_zeros(2, 4, 1, 2)
    predicted_steps = physical - torch.cat((zero, physical[..., :-1, :]), -2)
    true_steps = truth - torch.cat((zero, truth[..., :-1, :]), -2)
    expected = (predicted_steps[mask] - true_steps[mask]).square().mean()
    torch.testing.assert_close(net.training_objective(data)['increment_mse_yards2'], expected)


@pytest.mark.parametrize('direction', DIRECTIONS)
def test_masks_must_match_request_and_nonfinite_supervision_fails(direction):
    data, net = batch(), model(direction)
    missing = data['target_mask'].clone()
    missing[0, 0, 2] = False
    with pytest.raises(ValueError, match='exactly match'):
        net.training_objective(dict(data, target_mask=missing))
    outside = data['target_mask'].clone()
    outside[0, 1, 0] = True  # Real context player is not a requested label.
    with pytest.raises(ValueError, match='exactly match'):
        net.training_objective(dict(data, target_mask=outside))
    wrong_target = data['target'].clone()
    wrong_target[0, 0, 0, 0] = torch.inf
    with pytest.raises(ValueError, match='Nonfinite supervised'):
        net.training_objective(dict(data, target=wrong_target))


def test_learned_ordered_turns_change_path_and_receive_true_timing_gradient():
    time = torch.linspace(0., 2., 41, dtype=torch.float64)
    logits = torch.tensor([[[1.0, -.4, .2]]], dtype=torch.float64, requires_grad=True)
    velocities = torch.tensor([[[[3., 0.], [0., 4.], [-2., 0.]]]], dtype=torch.float64, requires_grad=True)
    result = decode_adaptive_segments(time, logits, velocities, 2., .04)
    turns = result['change_times_seconds']
    assert (turns[..., 0] > 0).all() and (turns[..., 1:] > turns[..., :-1]).all() and (turns < 2).all()
    assert not torch.allclose(turns, torch.tensor([[[2/3, 4/3]]], dtype=torch.float64))
    assert not result['physical_displacement'][..., 0, :].any()
    torch.testing.assert_close(result['segment_durations_seconds'].sum(-1), torch.tensor([[2.]], dtype=torch.float64))
    moved = decode_adaptive_segments(time, -logits, velocities, 2., .04)
    assert (moved['physical_displacement'] - result['physical_displacement']).abs().max() > .5
    weight = torch.arange(time.numel(), dtype=time.dtype)
    (result['physical_displacement'][..., 1] * weight).square().mean().backward()
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0
    assert torch.isfinite(velocities.grad).all() and velocities.grad.abs().sum() > 0
    assert torch.autograd.gradcheck(
        lambda value: decode_adaptive_segments(time, value, velocities.detach(), 2., .04)['physical_displacement'],
        (logits.detach().requires_grad_(),), eps=1e-6, atol=1e-5, rtol=1e-4)


def test_adaptive_constant_velocity_is_exact_and_sharp_turn_localizes_at_learned_time():
    time = torch.arange(21, dtype=torch.float64) * .1
    logits = torch.tensor([[[0., 0.]]], dtype=torch.float64)
    constant = torch.tensor([[[[3., -2.], [3., -2.]]]], dtype=torch.float64)
    result = decode_adaptive_segments(time, logits, constant, 2., .01)
    torch.testing.assert_close(result['physical_displacement'][0, 0], time[:, None] * torch.tensor([3., -2.]))
    corner = torch.tensor([[[[1., 0.], [0., 1.]]]], dtype=torch.float64)
    result = decode_adaptive_segments(time, logits, corner, 2., .01)
    expected = torch.stack((time.clamp_max(1.), (time - 1.).clamp_min(0)), -1)
    assert (result['physical_displacement'][0, 0] - expected).abs().max() < .007
    assert result['transition_probabilities'][0, 0, 10, 0] == .5


@pytest.mark.parametrize('length', [1, 3, 8])
@pytest.mark.parametrize('autocast', [False, True])
def test_endpoint_bridge_exact_anchors_and_full_turn_residual(length, autocast):
    data, net = batch(), model('endpoint_shape').eval()
    data['forecast_horizon'][:] = length
    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16, enabled=autocast):
        result = net(data)
    for row, player in [(0, 0), (0, 2), (1, 1)]:
        torch.testing.assert_close(result['physical_displacement'][row, player, length-1],
                                   result['endpoint_physical'][row, player], atol=0, rtol=0)
        assert not result['turn_residual_physical'][row, player, length-1].any()
    assert result['physical_time'].dtype == result['physical_displacement'].dtype == torch.float32
    if length > 1:
        assert result['turn_residual_physical'][0, 0, :length-1].abs().sum() > 0


def test_endpoint_residual_can_represent_a_corner_without_changing_endpoint_or_using_ball():
    data, net = batch(), model('endpoint_shape').eval()
    data['forecast_horizon'][:] = 8
    time = torch.arange(1, 9).float() * .1
    truth = torch.stack((time.clamp_max(.3), (time - .3).clamp_min(0)), -1)
    endpoint = truth[-1]
    u = time / time[-1]
    residual = truth - u[:, None] * endpoint
    raw = residual / (4 * u * (1 - u)).clamp_min(1e-6)[:, None]
    with torch.no_grad():
        net.endpoint_head.weight.zero_()
        net.endpoint_head.bias.copy_(endpoint)
        net.shape_head.weight.zero_()
        net.shape_head.bias.zero_()
        net.turn_residual_head.weight.zero_()
        net.turn_residual_head.bias.copy_(raw.flatten())
        output = net(data)
        changed_ball = net(dict(data, ball=torch.tensor([[500., 500.], [-100., -100.]])))
    torch.testing.assert_close(output['physical_displacement'][0, 0], truth)
    torch.testing.assert_close(changed_ball['mean'], output['mean'], atol=0, rtol=0)
    # The player endpoint is a displacement; it is never forced to the ball.
    torch.testing.assert_close(output['endpoint_physical'][0, 0], endpoint)


def test_multiscale_masked_labels_ignore_poison_and_decompose_exactly():
    physical = torch.tensor([[[[1., 2.], [3., 6.], [5., 10.], [float('nan'), float('inf')]]]])
    mask = torch.tensor([[[True, True, True, False]]])
    coarse = masked_temporal_average(physical, mask, window=3)
    torch.testing.assert_close(coarse[0, 0, :3], torch.tensor([[2., 4.], [3., 6.], [4., 8.]]))
    assert torch.isfinite(coarse).all() and not coarse[~mask].any()
    fine = physical.masked_fill(~mask[..., None], 0.) - coarse
    torch.testing.assert_close((coarse + fine)[mask], physical[mask])


def test_multiscale_output_is_sum_and_fine_head_is_differentiably_coupled_to_coarse():
    data, net = batch(), model('multiscale_path').eval()
    result = net(data)
    torch.testing.assert_close(result['physical_displacement'], result['coarse_displacement'] + result['fine_displacement'])
    # A fine-only loss must reach coarse controls through the actual fine input.
    result['fine_displacement'].square().sum().backward()
    assert net.coarse_head.weight.grad.abs().sum() > 0
    old = result['fine_displacement'].detach().clone()
    with torch.no_grad():
        net.coarse_head.bias.add_(2.)
        changed = net(data)['fine_displacement']
    assert not torch.allclose(old, changed)


@pytest.mark.parametrize('direction', ['adaptive_segments', 'multiscale_path'])
def test_shorter_requests_preserve_forecast_prefix(direction):
    data, net = batch(), model(direction).eval()
    with torch.no_grad():
        full = net(data)
        short = net(dict(data, forecast_horizon=torch.tensor([3, 2])))
    mask = short['forecast_mask']
    torch.testing.assert_close(short['physical_displacement'][mask], full['physical_displacement'][mask], atol=0, rtol=0)


@pytest.mark.parametrize('direction', DIRECTIONS)
def test_player_permutation_and_saved_state_exact_forward(direction):
    data, net = batch(), model(direction).eval()
    fields = ('dynamic', 'static', 'positions', 'velocities', 'orientation', 'player_mask', 'requested_player_mask')
    order = torch.tensor([2, 0, 3, 1])
    permuted = {name: value[:, order] if name in fields else value for name, value in data.items()}
    with torch.no_grad():
        output = net(data)
        changed = net(permuted)
    torch.testing.assert_close(changed['mean'], output['mean'][:, order], atol=3e-6, rtol=1e-5)
    stream = io.BytesIO()
    torch.save(copy.deepcopy(net.state_dict()), stream)
    stream.seek(0)
    restored = model(direction).eval()
    restored.load_state_dict(torch.load(stream, weights_only=True), strict=True)
    with torch.no_grad():
        torch.testing.assert_close(restored(data)['mean'], output['mean'], atol=0, rtol=0)


@pytest.mark.parametrize('direction', DIRECTIONS)
def test_auxiliary_coefficient_zero_is_mean_only(direction):
    data, net = batch(), model(direction, auxiliary_weight=0.)
    loss = net.training_objective(data)
    torch.testing.assert_close(loss['loss'], loss['position_mse_yards2'], atol=0, rtol=0)


@pytest.mark.parametrize('direction', DIRECTIONS)
def test_full_horizon_cpu_autocast_backward_and_finite_timing_diagnostics(direction):
    data, net = batch(horizon=48), model(direction, horizon=48)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        output = net(data)
        losses = net.training_objective(data)
    assert output['mean'].shape == (2, 4, 48, 2)
    assert output['physical_displacement'].dtype == torch.float32
    assert all(torch.isfinite(value).all() for value in output.values())
    losses['loss'].backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in net.parameters())
    if direction == 'adaptive_segments':
        assert net.duration_head.weight.grad.abs().sum() > 0
        assert (output['change_times_seconds'].diff(dim=-1) > 0).all()
        torch.testing.assert_close(output['segment_durations_seconds'].sum(-1), torch.full((2, 4), 4.8))


@pytest.mark.parametrize('options', [dict(direction='unknown'), dict(horizon=49), dict(horizon=0),
                                    dict(num_segments=17), dict(num_controls=3), dict(turn_width=0.),
                                    dict(averaging_window=4), dict(auxiliary_weight=-.1)])
def test_invalid_controls_fail_immediately(options):
    with pytest.raises(ValueError):
        DiscoveryPathModel(**options)
