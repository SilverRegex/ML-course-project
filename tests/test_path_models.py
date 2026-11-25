"""CPU implementation checks, analytic counterexamples; no accuracy evidence."""

import math

import numpy as np
import pytest
import torch

from nfl_path_models import (
    PathTrajectoryModel, cubic_bspline_basis, decode_bspline,
    decode_endpoint_bridge, integrate_accelerations, path_objective,
)


@pytest.fixture(autouse=True)
def cpu_environment():
    threads, state = torch.get_num_threads(), torch.get_rng_state()
    torch.set_num_threads(1)
    torch.random.default_generator.manual_seed(531)
    yield
    torch.set_rng_state(state)
    torch.set_num_threads(threads)


def batch(dtype=torch.float32):
    b, p = 2, 4
    history = torch.zeros(b, 20, dtype=torch.bool)
    history[0, [1, 4, 13, 19]] = True
    history[1, [0, 6, 10, 15]] = True
    players = torch.tensor([[True, True, True, False], [True, True, False, False]])
    result = dict(dynamic=torch.randn(b, p, 20, 10, dtype=dtype),
                  static=torch.randn(b, p, 12, dtype=dtype),
                  player_mask=players, history_mask=history,
                  positions=torch.randn(b, p, 20, 2, dtype=dtype),
                  velocities=torch.randn(b, p, 20, 2, dtype=dtype),
                  orientation=torch.randn(b, p, 20, 2, dtype=dtype),
                  raw_motion=torch.randn(b, p, 20, 6, dtype=dtype),
                  ball=torch.randn(b, 2, dtype=dtype),
                  target_mean=torch.tensor([3., -2.], dtype=dtype),
                  target_std=torch.tensor([4., 0.5], dtype=dtype),
                  forecast_horizon=torch.tensor([12, 8]),
                  requested_player_mask=torch.tensor([[True, False, True, False], [False, True, False, False]]))
    observed = players[..., None] & history[:, None]
    for key in ('dynamic', 'positions', 'velocities', 'orientation', 'raw_motion'):
        result[key][~observed] = float('nan')
    result['static'][~players] = float('inf')
    return result


def model(representation, **kwargs):
    return PathTrajectoryModel(hidden_dim=16, representation=representation, **kwargs)


@pytest.mark.parametrize('controls', [4, 6, 10, 16])
def test_basis_partition_exact_endpoints_and_linear_reproduction(controls):
    duration = 4.8
    time = torch.linspace(0, duration, 97, dtype=torch.float64)
    basis = cubic_bspline_basis(time, controls, duration)
    assert (basis >= 0).all()
    torch.testing.assert_close(basis.sum(-1), torch.ones_like(time), atol=1e-14, rtol=0)
    assert torch.equal(basis[0], torch.nn.functional.one_hot(torch.tensor(0), controls).double())
    assert torch.equal(basis[-1], torch.nn.functional.one_hot(torch.tensor(controls - 1), controls).double())
    knots = np.r_[np.zeros(4), np.arange(1, controls - 3) / (controls - 3), np.ones(4)]
    greville = torch.tensor([knots[i + 1:i + 4].mean() * duration for i in range(controls)])
    velocity = torch.tensor([3., -2.], dtype=torch.float64)
    path_controls = (greville[:, None] * velocity)[None, None]
    prediction = decode_bspline(path_controls, basis)
    torch.testing.assert_close(prediction[0, 0], time[:, None] * velocity, atol=2e-14, rtol=0)
    assert torch.equal(prediction[0, 0, 0], torch.zeros(2, dtype=torch.float64))
    # An unanchored constant is reproduced; anchored nonzero constants are not.
    constant = torch.tensor([7., -9.], dtype=torch.float64)
    torch.testing.assert_close(decode_bspline(constant.expand(1, 1, controls, 2), basis),
                               constant.expand(1, 1, len(time), 2))


def test_cubic_bernstein_values_derivatives_and_physical_units():
    duration = 2.4
    t = torch.tensor([0., 0.3, 1.2, 2.4], dtype=torch.float64)
    u = t / duration
    expected = torch.stack(((1 - u) ** 3, 3 * u * (1 - u) ** 2,
                            3 * u ** 2 * (1 - u), u ** 3), -1)
    torch.testing.assert_close(cubic_bspline_basis(t, 4, duration), expected, atol=1e-15, rtol=0)
    # Cubic controls at Greville points reproduce t**2, with derivative 2*t
    # and second derivative 2 in physical seconds, independent of duration.
    quadratic = torch.tensor([0., 0., duration ** 2 / 3, duration ** 2], dtype=torch.float64)
    torch.testing.assert_close(cubic_bspline_basis(t, 4, duration) @ quadratic, t ** 2)
    torch.testing.assert_close(cubic_bspline_basis(t, 4, duration, 1) @ quadratic, 2 * t)
    torch.testing.assert_close(cubic_bspline_basis(t, 4, duration, 2) @ quadratic, torch.full_like(t, 2.))
    outside = torch.tensor([duration + 0.1], dtype=torch.float64)
    assert cubic_bspline_basis(outside, 4, duration)[0, -1] == 1
    assert torch.count_nonzero(cubic_bspline_basis(outside, 4, duration, 1)) == 0


def test_sharp_turn_oracle_counterexample_and_direct_capacity():
    time = torch.arange(1, 49, dtype=torch.float64) * 0.1
    # A discontinuous velocity corner: not exactly in a smooth cubic space.
    truth = torch.stack((torch.minimum(time, time.new_tensor(1.7)),
                         (time - 1.7).clamp_min(0)), -1)
    errors = []
    for count in (6, 10, 16):
        basis = cubic_bspline_basis(time, count)[:, 1:]
        projection = basis @ (torch.linalg.pinv(basis, rtol=1e-12) @ truth)
        errors.append(float((projection - truth).square().mean().sqrt()))
    assert errors[0] > errors[-1] > 1e-4
    m, observations = model('direct'), batch()
    observations['forecast_horizon'][0] = 48
    with torch.no_grad():
        m.path_head.weight.zero_()
        m.path_head.bias.copy_(truth.float().reshape(-1))
    output = m(observations)
    torch.testing.assert_close(output['physical_displacement'][0, 0], truth.float())


def test_integrator_constant_velocity_acceleration_and_stability():
    v0 = torch.tensor([[[3., -2.]]], dtype=torch.float64)
    acc = torch.tensor([1.5, -0.75], dtype=torch.float64).expand(1, 1, 48, 2).clone().requires_grad_()
    t = torch.arange(1, 49, dtype=torch.float64)[None, None, :, None] * 0.1
    path, velocity = integrate_accelerations(v0, acc)
    torch.testing.assert_close(path, v0[..., None, :] * t + 0.5 * acc * t.square(), atol=1e-13, rtol=0)
    torch.testing.assert_close(velocity, v0[..., None, :] + acc * t, atol=1e-13, rtol=0)
    inertial, _ = integrate_accelerations(v0, torch.zeros_like(acc))
    torch.testing.assert_close(inertial, v0[..., None, :] * t)
    path.square().mean().backward()
    assert torch.isfinite(acc.grad).all()
    assert path.abs().max() < 40


def test_piecewise_acceleration_matches_independent_two_interval_solution():
    initial = torch.tensor([3., -2.], dtype=torch.float64)
    first = torch.tensor([2., 1.], dtype=torch.float64)
    second = torch.tensor([-1., -3.], dtype=torch.float64)
    accelerations = torch.stack([first] * 7 + [second] * 5)
    path, velocity = integrate_accelerations(initial, accelerations)
    t = torch.arange(1, 13, dtype=torch.float64) * 0.1
    early, late = t.clamp_max(0.7)[:, None], (t - 0.7).clamp_min(0)[:, None]
    expected = (initial * early + 0.5 * first * early.square() +
                (initial + first * 0.7) * late + 0.5 * second * late.square())
    torch.testing.assert_close(path, expected, atol=2e-15, rtol=0)
    torch.testing.assert_close(velocity, initial + first * early + second * late, atol=2e-15, rtol=0)


def test_switching_modes_allow_time_change_impossible_for_fixed_acceleration():
    m, observations = model('switching', num_modes=2, max_acceleration=2.), batch()
    with torch.no_grad():
        m.acceleration_head.weight.zero_()
        m.acceleration_head.bias.copy_(torch.tensor([math.atanh(0.5), 0., -math.atanh(0.5), 0.]))
        first, last = m.mode_head[0], m.mode_head[2]
        first.weight.zero_(); first.bias.zero_()
        first.weight[0, -1] = 5.; first.bias[0] = -2.
        last.weight.zero_(); last.bias.zero_()
        last.weight[0, 0] = -8.; last.weight[1, 0] = 8.
    output = m(observations)
    acc = output['accelerations'][0, 0, :12, 0]
    assert acc[0] > 0.8 and acc[-1] < -0.8
    probabilities = output['mode_probabilities']
    torch.testing.assert_close(probabilities.sum(-1), torch.ones_like(probabilities[..., 0]))
    t = output['physical_time'][0, :12].double()
    v0 = observations['velocities'][0, 0, 19, 0].double()
    residual = output['physical_displacement'][0, 0, :12, 0].double() - v0 * t
    fixed_design = 0.5 * t.square()
    best_fixed = fixed_design * ((fixed_design * residual).sum() / fixed_design.square().sum())
    assert (residual - best_fixed).square().mean().sqrt() > 0.02
    fixed = model('switching', num_modes=1)(observations)
    torch.testing.assert_close(fixed['accelerations'][0, 0, :12],
                               fixed['accelerations'][0, 0, 0].expand(12, 2))


def test_switching_uses_last_valid_velocity_and_physical_clock_for_known_arrival():
    observations = batch()
    m = model('switching', phase='arrival_progress', known_forecast_horizon=True)
    with torch.no_grad():
        m.acceleration_head.weight.zero_()
        m.acceleration_head.bias.zero_()
    output = m(observations)
    for index, latest, length, player in [(0, 19, 12, 0), (1, 15, 8, 1)]:
        time = torch.arange(1, length + 1).float() * 0.1
        expected = time[:, None] * observations['velocities'][index, player, latest]
        torch.testing.assert_close(output['physical_displacement'][index, player, :length], expected)


@pytest.mark.parametrize('representation', ['direct', 'bspline', 'switching'])
def test_labels_cannot_change_forward_and_once_anisotropic_normalization(representation):
    observations, m = batch(), model(representation)
    first = m(observations)
    observations.update(target=object(), target_mask=object(), auxiliary_target=object(), tactic_labels=object())
    second = m(observations)
    torch.testing.assert_close(first['mean'], second['mean'], atol=0, rtol=0)
    decoded = second['mean'] * observations['target_std'] + observations['target_mean']
    torch.testing.assert_close(decoded, second['physical_displacement'], atol=1e-6, rtol=1e-5)
    for key in m.dummy_compatibility_fields:
        assert torch.count_nonzero(second[key]) == 0
    assert torch.count_nonzero(second['physical_displacement'][~second['forecast_mask']]) == 0


@pytest.mark.parametrize('representation', ['direct', 'bspline', 'switching'])
def test_poisoned_missing_history_context_and_player_permutation(representation):
    observations, m = batch(), model(representation)
    expected = m(observations)
    clean = {key: value.clone() for key, value in observations.items()}
    observed = observations['player_mask'][..., None] & observations['history_mask'][:, None]
    for key in ('dynamic', 'positions', 'velocities', 'orientation', 'raw_motion'):
        clean[key][~observed] = 0.
    clean['static'][~observations['player_mask']] = 0.
    torch.testing.assert_close(m(clean)['mean'], expected['mean'], atol=0, rtol=0)
    order = torch.tensor([2, 0, 3, 1])
    permuted = {key: value[:, order] if key in ('dynamic', 'static', 'player_mask', 'positions',
                'velocities', 'orientation', 'raw_motion', 'requested_player_mask') else value
                for key, value in observations.items()}
    torch.testing.assert_close(m(permuted)['mean'], expected['mean'][:, order], atol=3e-6, rtol=2e-5)
    # All missing history is invalid, rather than silently forecasting context.
    missing = dict(observations, history_mask=torch.zeros_like(observations['history_mask']))
    with pytest.raises(ValueError, match='observed real players'):
        m(missing)


@pytest.mark.parametrize('representation', ['direct', 'bspline', 'switching'])
def test_request_horizon_only_changes_mask_unless_explicitly_conditioned(representation):
    observations, m = batch(), model(representation)
    long = m(observations)
    shorter = dict(observations, forecast_horizon=torch.tensor([6, 4]))
    short = m(shorter)
    torch.testing.assert_close(short['mean'][short['forecast_mask']], long['mean'][short['forecast_mask']], atol=0, rtol=0)
    with pytest.raises(ValueError, match='explicitly known'):
        model(representation, phase='arrival_progress')
    known = model(representation, phase='arrival_progress', known_forecast_horizon=True)
    known_long, known_short = known(observations), known(shorter)
    assert known_long['phase_values'][0, 11] == 1
    assert known_short['phase_values'][0, 5] == 1
    assert known_short['physical_time'][0, 5] == pytest.approx(0.6)
    if representation == 'bspline':
        assert known_short['basis'][0, 5, -1] == 1
        assert not torch.equal(known_short['basis'][0, :6], known_long['basis'][0, :6])
    absent = dict(observations)
    del absent['forecast_horizon']
    with pytest.raises(KeyError, match='forecast_horizon'):
        known(absent)


def test_physical_objective_analytic_mask_gaps_and_zero_gradients():
    mean = torch.tensor([[[[1., 2.], [float('nan'), float('nan')], [3., 4.]]]], requires_grad=True)
    target = torch.tensor([[[[0., 0.], [float('inf'), float('inf')], [2., 2.]]]], requires_grad=True)
    mask = torch.tensor([[[True, False, True]]])
    observations = dict(target=target, target_mask=mask, target_std=torch.tensor([4., 0.5]))
    output = dict(mean=mean, forecast_mask=torch.ones_like(mask))
    objective = path_objective(output, observations)
    assert objective['loss'].item() == pytest.approx((16 + 1 + 16 + 1) / 4)
    objective['loss'].backward()
    for tensor in (mean, target):
        assert torch.isfinite(tensor.grad).all()
        assert torch.count_nonzero(tensor.grad[~mask]) == 0
    output['forecast_mask'][0, 0, 2] = False
    with pytest.raises(ValueError, match='explicit inference request'):
        path_objective(output, observations)


@pytest.mark.parametrize('representation,options', [
    ('direct', {}), ('bspline', {}), ('switching', {}),
    ('bspline', dict(local_residual=0.2, phase='arrival_progress', known_forecast_horizon=True)),
    ('switching', dict(phase='arrival_progress', known_forecast_horizon=True)),
])
def test_one_tiny_cpu_optimizer_step_finite_and_no_masked_supervision(representation, options):
    observations, m = batch(), model(representation, **options)
    output = m(observations)
    mask = output['forecast_mask'].clone()
    mask[0, 0, 3] = False
    target = torch.randn_like(output['mean']).masked_fill(~mask[..., None], float('nan')).requires_grad_()
    observations.update(target=target, target_mask=mask)
    optimizer = torch.optim.SGD(m.parameters(), lr=1e-4)
    before = {name: param.detach().clone() for name, param in m.named_parameters()}
    objective = path_objective(output, observations)
    assert torch.isfinite(objective['loss']) and objective['loss'] > 0
    objective['loss'].backward()
    assert all(param.device.type == 'cpu' and param.grad is not None and torch.isfinite(param.grad).all()
               for param in m.parameters())
    assert torch.count_nonzero(target.grad[~mask]) == 0
    optimizer.step()
    assert any(not torch.equal(param, before[name]) for name, param in m.named_parameters())
    assert all(torch.isfinite(param).all() for param in m.parameters())
    if representation == 'bspline':
        assert torch.count_nonzero(output['controls_physical'][..., 0, :]) == 0


def test_basis_batched_duration_and_residual_capacity_control():
    time = torch.tensor([[0., 0.2, 0.4]], dtype=torch.float64)
    basis = cubic_bspline_basis(time, 6, torch.tensor([[0.4], [0.8]], dtype=torch.float64))
    assert basis[0, -1, -1] == 1 and basis[1, -1, -1] == 0
    default = model('bspline')
    enlarged = model('bspline', local_residual=0.2)
    assert default.residual_head is None
    assert sum(p.numel() for p in enlarged.parameters()) > sum(p.numel() for p in default.parameters())
    with pytest.raises(ValueError, match='only for bspline'):
        model('direct', local_residual=0.2)


@pytest.mark.parametrize('length', [1, 7, 12, 48])
def test_double_precision_arrival_clock_reaches_exact_endpoint(length):
    observations = batch(dtype=torch.float64)
    observations['forecast_horizon'] = torch.tensor([length, length])
    m = model('bspline', phase='arrival_progress', known_forecast_horizon=True).double()
    output = m(observations)
    expected = torch.arange(1, 49, dtype=torch.float64) * 0.1
    torch.testing.assert_close(output['physical_time'][0], expected, atol=0, rtol=0)
    assert output['phase_values'][0, length - 1].item() == 1.
    torch.testing.assert_close(output['basis'][0, length - 1],
                               torch.nn.functional.one_hot(torch.tensor(9), 10).double(), atol=0, rtol=0)
    torch.testing.assert_close(output['physical_displacement'][0, 0, length - 1],
                               output['controls_physical'][0, 0, -1], atol=0, rtol=0)


@pytest.mark.parametrize('representation', ['bspline', 'switching'])
def test_short_capacity_retains_fixed_physical_basis_and_switch_clock(representation):
    observations = batch()
    long = model(representation)
    short = model(representation, horizon=12)
    # These two heads have identical parameter shapes; only clock buffers differ.
    parameters = dict(long.named_parameters())
    with torch.no_grad():
        for name, parameter in short.named_parameters():
            parameter.copy_(parameters[name])
    a, b = long(observations), short(observations)
    torch.testing.assert_close(a['physical_displacement'][:, :, :12], b['physical_displacement'], atol=0, rtol=0)
    if representation == 'bspline':
        torch.testing.assert_close(a['basis'][:, :12], b['basis'], atol=0, rtol=0)
        assert b['basis'][0, -1, -1] == 0  # 1.2 s is a prefix of 4.8 s.


@pytest.mark.parametrize('malformation', ['broadcast', 'integer', 'coordinates', 'integer_scale'])
def test_objective_rejects_ambiguous_layouts_and_integer_scales(malformation):
    mask = torch.ones(1, 2, 3, dtype=torch.bool)
    mean = torch.zeros(1, 2, 3, 2)
    output = dict(mean=mean, forecast_mask=mask)
    observations = dict(target=mean.clone(), target_mask=mask, target_std=torch.tensor([4., 0.5]))
    if malformation == 'broadcast':
        output['forecast_mask'] = mask[:, :1]
    elif malformation == 'integer':
        output['forecast_mask'] = mask.long()
    elif malformation == 'coordinates':
        output['mean'] = observations['target'] = torch.zeros(1, 2, 3, 1)
    else:
        observations['target_std'] = torch.tensor([4, 1])
    with pytest.raises(ValueError):
        path_objective(output, observations)


def test_objective_half_precision_reduction_and_overflow_fail_fast():
    mean = torch.full((1, 1, 3, 2), 200., dtype=torch.float16, requires_grad=True)
    mask = torch.ones(1, 1, 3, dtype=torch.bool)
    observations = dict(target=torch.zeros_like(mean), target_mask=mask, target_std=torch.ones(2))
    output = dict(mean=mean, forecast_mask=mask)
    loss = path_objective(output, observations)['loss']
    assert loss.dtype == torch.float32 and loss.item() == 40000.
    loss.backward()
    assert torch.isfinite(mean.grad).all()
    output['mean'] = torch.full_like(mean, 1e20, dtype=torch.float32)
    observations['target'] = torch.zeros_like(output['mean'])
    with pytest.raises(FloatingPointError, match='overflow'):
        path_objective(output, observations)


@pytest.mark.parametrize('scale', [[0., 1.], [1., -1.], [float('nan'), 1.]])
def test_invalid_normalization_fails_early(scale):
    observations = batch()
    observations['target_std'] = torch.tensor(scale)
    with pytest.raises(ValueError, match='positive scale'):
        model('direct')(observations)


def test_observed_nonfinite_and_malformed_request_fail():
    observations, m = batch(), model('switching')
    observations['velocities'][0, 0, 19, 0] = float('nan')
    with pytest.raises(ValueError, match='Nonfinite valid observation'):
        m(observations)
    observations = batch()
    observations['forecast_horizon'] = torch.tensor([49, 8])
    with pytest.raises(ValueError, match='capacity'):
        m(observations)
    with pytest.raises(ValueError, match='finite and nonnegative'):
        cubic_bspline_basis(torch.tensor([-0.1]), 6)


def test_oracle_labels_rebase_raw_float64_not_float32_storage():
    import pandas as pd
    from audit_path_representation import physical_paths
    # Fine variation lost by float32 near x=114 must survive the diagnostic.
    rows = pd.DataFrame(dict(game_id=['1', '1'], play_id=['2', '2'], nfl_id=['3', '3'],
                             frame_id=[1, 2], week=[17, 17], play_direction=['left', 'left'],
                             x=[114.000001, 114.000002], y=[10.1, 10.2],
                             x_last=[114., 114.], y_last=[10., 10.],
                             original_x=[5.999999, 5.999998], original_y=[43.2, 43.1]))
    item = dict(o_df=rows, i_data=np.array([[[114., 10., 0., 0., 0., 0.]]], dtype=np.float32),
                o_data=np.array([[[114., 10.1], [114., 10.2]]], dtype=np.float32),
                i_info_df=pd.DataFrame(dict(nfl_id=['3'], player_to_predict=[True])))
    paths, keys, storage_delta = physical_paths(item, '1_2', 17)
    assert paths.dtype == np.float64
    assert paths[0, 0, 0] == pytest.approx(1e-6, abs=1e-13)
    assert storage_delta > 1e-6
    assert keys == [('1', '2', '3', 1), ('1', '2', '3', 2)]
    broken = dict(item, o_df=rows.assign(frame_id=[1, 1]))
    with pytest.raises(ValueError, match='clock'):
        physical_paths(broken, '1_2', 17)


@pytest.mark.parametrize('length', [1, 7, 12, 48])
def test_bridge_analytic_anchors_shape_and_held_endpoint(length):
    time = torch.arange(0, 50, dtype=torch.float64)[None] * .1
    endpoint = torch.tensor([[[5., -3.]]], dtype=torch.float64, requires_grad=True)
    shape = torch.randn(1, 1, 8, 2, dtype=torch.float64, requires_grad=True)
    result = decode_endpoint_bridge(endpoint, shape, time, torch.tensor([[length*.1]], dtype=torch.float64))
    assert torch.equal(result['physical_displacement'][0, 0, 0], torch.zeros(2, dtype=torch.float64))
    torch.testing.assert_close(result['physical_displacement'][0, 0, length:], endpoint[0, 0].expand(50-length, 2), atol=0, rtol=0)
    assert torch.count_nonzero(result['shape_displacement'][0, 0, [0, length]]) == 0
    assert torch.count_nonzero(result['shape_controls_physical'][..., [0, -1], :]) == 0
    result['physical_displacement'][..., length, :].sum().backward()
    torch.testing.assert_close(endpoint.grad, torch.ones_like(endpoint), atol=0, rtol=0)
    assert torch.count_nonzero(shape.grad) == 0


def test_bridge_linear_path_and_same_cubic_space_as_arrival_spline():
    k, duration = 10, 1.2
    time = torch.arange(0, 13, dtype=torch.float64)[None] * .1
    endpoint = torch.tensor([[[3., -2.]]], dtype=torch.float64)
    zero_shape = torch.zeros(1, 1, k-2, 2, dtype=torch.float64)
    ramp = decode_endpoint_bridge(endpoint, zero_shape, time, torch.tensor([[duration]], dtype=torch.float64))
    torch.testing.assert_close(ramp['physical_displacement'], endpoint[:, :, None] * (time / duration)[:, None, :, None])
    spline_controls = torch.randn(1, 1, k, 2, dtype=torch.float64)
    spline_controls[..., 0, :] = 0
    endpoint = spline_controls[..., -1, :]
    knots = np.r_[np.zeros(4), np.arange(1, k-3)/(k-3), np.ones(4)]
    greville = torch.tensor([knots[i+1:i+4].mean() for i in range(k)], dtype=torch.float64)
    shape = spline_controls[..., 1:-1, :] - greville[1:-1, None] * endpoint[..., None, :]
    bridge = decode_endpoint_bridge(endpoint, shape, time, torch.tensor([[duration]], dtype=torch.float64))
    expected = decode_bspline(spline_controls, cubic_bspline_basis(time, k, duration))
    torch.testing.assert_close(bridge['physical_displacement'], expected, atol=1e-14, rtol=0)


def test_bridge_requires_known_request_and_rejects_invalid_shift():
    with pytest.raises(ValueError, match='explicitly known'):
        model('endpoint_bridge')
    with pytest.raises(ValueError, match='encoder_kind'):
        model('direct', encoder_kind='unknown')
    m = model('endpoint_bridge', known_forecast_horizon=True)
    observations = batch()
    absent = dict(observations)
    del absent['forecast_horizon']
    with pytest.raises(KeyError, match='forecast_horizon'):
        m(absent)
    for shift in (torch.tensor([-1, 0]), torch.tensor([1., 0.]), torch.tensor([1])):
        with pytest.raises(ValueError, match='forecast_shift'):
            m(dict(observations, forecast_shift=shift))


@pytest.mark.parametrize('residual', [0., .2])
def test_bridge_forward_endpoint_masks_shift_and_label_independence(residual):
    observations = batch()
    m = model('endpoint_bridge', known_forecast_horizon=True, local_residual=residual)
    with torch.no_grad():
        m.path_head.weight.zero_()
        m.path_head.bias[:2].copy_(torch.tensor([5., -3.]))
        if residual:
            m.residual_head.weight.zero_()
            m.residual_head.bias.fill_(2.)
    output = m(observations)
    for i, player, length in [(0, 0, 12), (0, 2, 12), (1, 1, 8)]:
        torch.testing.assert_close(output['physical_displacement'][i, player, length-1], torch.tensor([5., -3.]), atol=0, rtol=0)
        assert torch.count_nonzero(output['shape_displacement'][i, player, length-1]) == 0
        if residual:
            assert torch.count_nonzero(output['direct_residual_physical'][i, player, length-1]) == 0
    assert torch.count_nonzero(output['physical_displacement'][~output['forecast_mask']]) == 0
    decoded = output['mean'] * observations['target_std'] + observations['target_mean']
    torch.testing.assert_close(decoded, output['physical_displacement'], atol=1e-6, rtol=1e-5)
    changed = dict(observations, target=object(), target_mask=object(), forecast_shift=torch.tensor([3, 2]),
                   ball=torch.full_like(observations['ball'], 200.))
    after = m(changed)
    # Ball is legitimate context, but the head fixture proves no forced ball endpoint.
    torch.testing.assert_close(after['physical_displacement'], output['physical_displacement'], atol=0, rtol=0)
    torch.testing.assert_close(after['physical_time'], output['physical_time'], atol=0, rtol=0)
    torch.testing.assert_close(after['time_relative_to_pass'], after['physical_time'] - torch.tensor([[.3], [.2]]))


@pytest.mark.parametrize('encoder_kind', ['gru', 'champion'])
def test_bridge_paired_encoder_state_and_matched_spline_head_capacity(encoder_kind):
    options = dict(known_forecast_horizon=True, phase='arrival_progress', encoder_kind=encoder_kind)
    direct, spline, bridge = [model(name, **options).eval() for name in ('direct', 'bspline', 'endpoint_bridge')]
    for m in (spline, bridge):
        m.encoder.load_state_dict(direct.encoder.state_dict(), strict=True)
        m.horizon_conditioner.load_state_dict(direct.horizon_conditioner.state_dict(), strict=True)
    assert sum(p.numel() for p in spline.parameters()) == sum(p.numel() for p in bridge.parameters())
    observations = batch()
    expected = direct.encoder(observations)
    for m in (spline, bridge):
        actual = m.encoder(observations)
        for name in ('context', 'active', 'history', 'observed'):
            if name == 'history' and encoder_kind == 'champion':
                assert actual[name] is expected[name] is None
            else:
                torch.testing.assert_close(actual[name], expected[name], atol=0, rtol=0)
    assert direct.path_head.out_features == 96
    assert spline.path_head.out_features == bridge.path_head.out_features == 18
    assert spline.parameter_counts() == bridge.parameter_counts()
    cloned = model('endpoint_bridge', **options).eval()
    cloned.load_state_dict(bridge.state_dict(), strict=True)
    torch.testing.assert_close(cloned(observations)['mean'], bridge(observations)['mean'], atol=0, rtol=0)


def test_champion_live_source_state_copy_context_and_no_second_spatial_layer():
    from nfl_champion import ChampionModel
    from nfl_champion_context import ChampionObservationEncoder, copy_champion_encoder_state
    m = model('endpoint_bridge', encoder_kind='champion', known_forecast_horizon=True).eval()
    source = ChampionModel(hidden_dim=16, heads=4).eval()
    report = copy_champion_encoder_state(m.encoder, source)
    assert isinstance(m.encoder, ChampionObservationEncoder)
    assert report['checkpoint_loaded'] is False
    expected_keys = set(source.state_dict()) - {
        key for key in source.state_dict() if key.startswith(('pred_sequence_layer.', 'head.'))}
    assert set(m.encoder.state_dict()) == expected_keys
    assert not any(name.startswith(('attention', 'context_norm')) for name in m._modules)
    for name, value in m.encoder.state_dict().items():
        torch.testing.assert_close(value, source.state_dict()[name], atol=0, rtol=0)
    observations = batch()
    result = m.encoder(observations)
    assert result['history'] is None
    observed = observations['player_mask'][..., None] & observations['history_mask'][:, None]
    dynamic = m.encoder._source_padding(observations['dynamic'], observed)
    static = m.encoder._source_padding(observations['static'], observations['player_mask'])
    b, p = observations['player_mask'].shape
    temporal = source.sequence_stem(dynamic.permute(0, 1, 3, 2).reshape(b*p, 10, 20))
    feature = source.feature_stem(static.reshape(b*p, 12, 1))
    context = source.merge_layer(torch.cat((temporal[..., -1:], feature), 1)).reshape(b, p, 16)
    context = source.encoder(context, key_padding_mask=~observations['player_mask'])
    context = context.masked_fill(~observations['player_mask'][..., None], 0)
    torch.testing.assert_close(result['context'], context, atol=0, rtol=0)


@pytest.mark.parametrize('encoder_kind', ['gru', 'champion'])
@pytest.mark.parametrize('representation', ['direct', 'bspline', 'endpoint_bridge'])
def test_matched_control_head_gradients_with_shared_encoder_options(encoder_kind, representation):
    observations = batch()
    m = model(representation, encoder_kind=encoder_kind, known_forecast_horizon=True,
              phase='arrival_progress')
    output = m(observations)
    observations.update(target=torch.randn_like(output['mean']), target_mask=output['forecast_mask'])
    path_objective(output, observations)['loss'].backward()
    assert m.path_head.weight.grad.abs().sum() > 0
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    assert m.parameter_counts()['representation_head'] == (16+1) * (96 if representation == 'direct' else 18)


@pytest.mark.parametrize('length', [1, 7, 12, 48])
def test_bridge_cpu_autocast_keeps_physical_clock_and_anchors_float32(length):
    observations = batch()
    observations['forecast_horizon'] = torch.tensor([length, length])
    m = model('endpoint_bridge', known_forecast_horizon=True, phase='arrival_progress', local_residual=.2).eval()
    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
        output = m(observations)
    assert output['physical_time'].dtype == output['basis'].dtype == torch.float32
    assert output['physical_displacement'].dtype == torch.float32
    assert output['phase_values'][0, length-1].item() == 1.
    torch.testing.assert_close(output['physical_time'][0], torch.arange(1, 49).float()*.1, atol=0, rtol=0)
    torch.testing.assert_close(output['physical_displacement'][0, 0, length-1], output['endpoint_physical'][0, 0], atol=0, rtol=0)
    assert torch.count_nonzero(output['direct_residual_physical'][0, 0, length-1]) == 0


@pytest.mark.parametrize('encoder_kind', ['gru', 'champion'])
@pytest.mark.parametrize('residual', [0., .2])
def test_bridge_tiny_cpu_step_and_masked_input_gradients(encoder_kind, residual):
    observations = batch()
    observations['dynamic'].requires_grad_()
    observations['static'].requires_grad_()
    m = model('endpoint_bridge', encoder_kind=encoder_kind, known_forecast_horizon=True,
              local_residual=residual)
    output = m(observations)
    mask = output['forecast_mask'].clone()
    mask[0, 0, 3] = False
    target = torch.randn_like(output['mean']).masked_fill(~mask[..., None], float('nan')).requires_grad_()
    observations.update(target=target, target_mask=mask)
    optimizer = torch.optim.SGD(m.parameters(), lr=1e-4)
    before = m.path_head.weight.detach().clone()
    path_objective(output, observations)['loss'].backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters() if p.requires_grad)
    observed = observations['player_mask'][..., None] & observations['history_mask'][:, None]
    for name, valid in [('dynamic', observed), ('static', observations['player_mask']), ('target', mask)]:
        grad = observations[name].grad
        assert torch.isfinite(grad).all() and torch.count_nonzero(grad[~valid]) == 0
    assert m.path_head.weight.grad[:2].abs().sum() > 0
    assert m.path_head.weight.grad[2:].abs().sum() > 0
    optimizer.step()
    assert not torch.equal(before, m.path_head.weight)
    assert all(torch.isfinite(p).all() for p in m.parameters())


@pytest.mark.parametrize('encoder_kind', ['gru', 'champion'])
def test_bridge_poison_padding_permutation_and_conditioned_request(encoder_kind):
    observations = batch()
    m = model('endpoint_bridge', known_forecast_horizon=True, encoder_kind=encoder_kind).eval()
    result = m(observations)
    trapped = dict(observations, target=object(), target_mask=object(), auxiliary_target=object())
    torch.testing.assert_close(m(trapped)['mean'], result['mean'], atol=0, rtol=0)
    order = torch.tensor([2, 0, 3, 1])
    player_fields = ('dynamic', 'static', 'player_mask', 'positions', 'velocities', 'orientation', 'raw_motion', 'requested_player_mask')
    permuted = {key: value[:, order] if key in player_fields else value for key, value in observations.items()}
    torch.testing.assert_close(m(permuted)['mean'], result['mean'][:, order], atol=4e-6, rtol=2e-5)
    clean = {key: value.clone() for key, value in observations.items()}
    observed = observations['player_mask'][..., None] & observations['history_mask'][:, None]
    for key in ('dynamic', 'positions', 'velocities', 'orientation', 'raw_motion'):
        clean[key][~observed] = 0
    clean['static'][~observations['player_mask']] = 0
    torch.testing.assert_close(m(clean)['mean'], result['mean'], atol=0, rtol=0)
    short = m(dict(observations, forecast_horizon=torch.tensor([6, 4])))
    for i, player, length in [(0, 0, 6), (1, 1, 4)]:
        torch.testing.assert_close(short['physical_displacement'][i, player, length-1], short['endpoint_physical'][i, player], atol=0, rtol=0)


def test_default_remains_unconditioned_gru_direct_and_identical_explicit_state():
    torch.random.default_generator.manual_seed(531)
    default = model('direct')
    torch.random.default_generator.manual_seed(531)
    explicit = model('direct', encoder_kind='gru', known_forecast_horizon=False,
                     phase='physical_time', local_residual=0.)
    assert default.encoder_kind == 'gru' and default.horizon_conditioner is None
    assert default.representation == 'direct' and default.local_residual == 0
    for name, value in default.state_dict().items():
        torch.testing.assert_close(value, explicit.state_dict()[name], atol=0, rtol=0)
    observations = batch()
    torch.testing.assert_close(default(observations)['mean'], explicit(observations)['mean'], atol=0, rtol=0)
