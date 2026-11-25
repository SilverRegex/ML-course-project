"""Physical-unit, mask, clock and reproducibility checks for later loss controls."""

import math

import pytest
import torch

from nfl_robust_losses import (
    cauchy_position_velocity_loss, masked_motion_differences,
    positive_random_kernel, smooth_valid_motion, temporal_huber_loss,
)


@pytest.fixture(scope='module', autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(4)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def random_state():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(23)
        yield


def example(shape=(2, 3, 8), dtype=torch.float64):
    center = torch.tensor([2.5, -0.4], dtype=dtype)
    scale = torch.tensor([4., 2.], dtype=dtype)
    truth = torch.randn(*shape, 2, dtype=dtype)
    prediction = truth + torch.randn_like(truth) * 0.2
    mask = torch.ones(shape, dtype=torch.bool)
    return prediction, truth, mask, center, scale


def cauchy(*inputs, **kwargs):
    settings = dict(cauchy_scale_yards=1., velocity_weight=0.05,
                    velocity_scale_yards_per_second=5., kernel_size=3,
                    kernel_seed=23)
    settings.update(kwargs)
    return cauchy_position_velocity_loss(*inputs, **settings)


def evaluate(kind, inputs, **kwargs):
    return (cauchy(*inputs, **kwargs)['loss'] if kind == 'cauchy' else
            temporal_huber_loss(*inputs, delta_yards=0.5,
                                time_decay=kwargs.get('time_decay', 0.)))


@pytest.mark.parametrize('kind', ['cauchy', 'huber'])
def test_zero_error_has_zero_loss_and_gradient(kind):
    _, truth, mask, center, scale = example()
    mean = truth.clone().requires_grad_()
    result = evaluate(kind, (mean, truth, mask, center, scale))
    assert result.item() == 0
    result.backward()
    torch.testing.assert_close(mean.grad, torch.zeros_like(mean), atol=0, rtol=0)


def test_cauchy_analytic_physical_scales_per_coordinate_and_once_time_weights():
    center = torch.tensor([2., -3.], dtype=torch.float64)
    scale = torch.tensor([4., 2.], dtype=torch.float64)
    errors = torch.tensor([[[[0.5, -1.], [17., 29.], [2., -4.]]]], dtype=torch.float64)
    truth = (-center / scale).expand_as(errors).clone()  # Exact physical zero.
    mean = truth + errors / scale
    mask = torch.tensor([[[True, False, True]]])
    actual = cauchy(mean, truth, mask, center, scale, cauchy_scale_yards=2.,
                    velocity_weight=0, time_decay=math.log(2.))
    expected = sum((0.5 ** t) * math.log1p((value / 2.) ** 2)
                   for t in (0, 2) for value in errors[0, 0, t].tolist()) / 4
    assert actual['position_loss'].item() == pytest.approx(expected, rel=1e-13)
    assert actual['loss'].item() == actual['position_loss'].item()


def test_huber_analytic_once_weighted_with_unweighted_denominator():
    mean, target, mask, center, scale = example(shape=(1, 1, 3))
    errors = torch.tensor([[[[0.25, -0.75], [10., 10.], [1., -2.]]]], dtype=mean.dtype)
    mean = target + errors / scale
    mask[0, 0, 1] = False
    result = temporal_huber_loss(mean, target, mask, center, scale,
                                 delta_yards=0.5, time_decay=math.log(2.))
    terms = []
    for t in (0, 2):
        for value in errors[0, 0, t].tolist():
            magnitude = abs(value)
            huber = 0.5 * magnitude**2 if magnitude <= 0.5 else 0.5 * (magnitude - 0.25)
            terms.append((0.5**t) * huber)
    assert result.item() == pytest.approx(sum(terms) / 4, rel=1e-13)


@pytest.mark.parametrize('kind', ['cauchy', 'huber'])
def test_finite_large_errors_and_backward(kind):
    mean = torch.full((1, 1, 2, 2), 1e20, requires_grad=True)
    truth = torch.zeros_like(mean)
    mask = torch.ones(1, 1, 2, dtype=torch.bool)
    loss = evaluate(kind, (mean, truth, mask, torch.zeros(2), torch.ones(2)),
                    velocity_weight=0 if kind == 'cauchy' else 0.05)
    assert torch.isfinite(loss)
    if kind == 'cauchy':
        assert loss.item() == pytest.approx(2 * math.log(1e20), rel=1e-6)
    loss.backward()
    assert torch.isfinite(mean.grad).all()


@pytest.mark.parametrize('kind', ['cauchy', 'huber'])
def test_poisoned_padding_is_inert_and_has_zero_prediction_and_target_gradients(kind):
    inputs = list(example(shape=(1, 1, 5)))
    inputs[0].requires_grad_()
    inputs[1].requires_grad_()
    expected = evaluate(kind, inputs, time_decay=0.2)
    expected.backward()
    padded = list(example(shape=(2, 3, 8)))
    padded[2].zero_()
    padded[2][0, 0, :5] = True
    for index in (0, 1):
        padded[index].fill_(float('nan') if index == 0 else float('inf'))
        padded[index][0, 0, :5] = inputs[index].detach()[0, 0]
        padded[index].requires_grad_()
    actual = evaluate(kind, padded, time_decay=0.2)
    actual.backward()
    torch.testing.assert_close(actual, expected)
    for index in (0, 1):
        assert torch.isfinite(padded[index].grad).all()
        assert torch.count_nonzero(padded[index].grad[~padded[2]]) == 0
        torch.testing.assert_close(padded[index].grad[0:1, 0:1, :5], inputs[index].grad)


def test_physical_anchor_and_exact_gap_velocity_acceleration_masks():
    displacement = torch.tensor([[[[1., 2.], [3., 6.], [float('nan'), float('nan')],
                                   [10., 20.], [12., 24.]]]], requires_grad=True)
    mask = torch.tensor([[[True, True, False, True, True]]])
    result = masked_motion_differences(displacement, mask)
    assert result['velocity_mask'].tolist() == [[[True, True, False, False, True]]]
    assert result['acceleration_mask'].tolist() == [[[False, True, False, False, False]]]
    torch.testing.assert_close(result['velocity'][0, 0],
                               torch.tensor([[10., 20.], [20., 40.], [0., 0.], [0., 0.], [20., 40.]]))
    torch.testing.assert_close(result['acceleration'][0, 0, 1], torch.tensor([100., 200.]))
    (result['velocity'].square().sum() + result['acceleration'].square().sum()).backward()
    assert torch.isfinite(displacement.grad).all()
    assert torch.count_nonzero(displacement.grad[~mask]) == 0


def test_leading_missing_frames_never_anchor_to_first_available_target():
    displacement = torch.tensor([[[[float('nan'), float('nan')], [4., 8.], [5., 10.]]]])
    mask = torch.tensor([[[False, True, True]]])
    motion = masked_motion_differences(displacement, mask)
    assert motion['velocity_mask'].tolist() == [[[False, False, True]]]
    assert not motion['acceleration_mask'].any()
    torch.testing.assert_close(motion['velocity'][0, 0, 2], torch.tensor([10., 20.]))


def test_valid_window_smoothing_preserves_clock_normalizes_kernel_and_excludes_gaps():
    values = torch.tensor([[[[2., 4.], [4., 8.], [float('nan'), float('nan')],
                             [8., 16.], [10., 20.], [12., 24.]]]], requires_grad=True)
    mask = torch.tensor([[[True, True, False, True, True, True]]])
    result, valid = smooth_valid_motion(values, mask, torch.tensor([1., 3.]))
    assert valid.tolist() == [[[True, False, False, True, True]]]
    torch.testing.assert_close(result[0, 0],
                               torch.tensor([[3.5, 7.], [0., 0.], [0., 0.], [9.5, 19.], [11.5, 23.]]))
    result.sum().backward()
    assert torch.count_nonzero(values.grad[~mask]) == 0
    assert torch.isfinite(values.grad).all()


def test_one_seeded_positive_kernel_per_batch_without_global_rng_changes():
    before = torch.get_rng_state().clone()
    first = positive_random_kernel(5, 123, dtype=torch.float64)
    torch.testing.assert_close(torch.get_rng_state(), before, atol=0, rtol=0)
    second = positive_random_kernel(5, 123, dtype=torch.float64)
    assert torch.equal(first, second)
    assert not torch.equal(first, positive_random_kernel(5, 124, dtype=torch.float64))
    assert (first > 0).all() and first.sum().item() == pytest.approx(1.)
    generator = torch.Generator(device='cpu').manual_seed(123)
    independent = torch.rand(5, generator=generator, dtype=torch.float64) + 1e-6
    torch.testing.assert_close(first, independent / independent.sum(), atol=0, rtol=0)
    inputs = example()
    once, twice = cauchy(*inputs, kernel_seed=123), cauchy(*inputs, kernel_seed=123)
    assert torch.equal(once['kernel'], twice['kernel'])
    assert torch.equal(once['loss'], twice['loss'])


def test_velocity_loss_uses_anchored_differences_not_stretched_horizon():
    center = torch.tensor([3., -1.], dtype=torch.float64)
    scale = torch.tensor([4., 2.], dtype=torch.float64)
    physical = torch.tensor([[[[0.1, 0.2], [0.2, 0.4], [0.3, 0.6], [0.4, 0.8]]]], dtype=torch.float64)
    target = (-center / scale).expand_as(physical).clone()
    prediction = (physical - center) / scale
    mask = torch.ones(1, 1, 4, dtype=torch.bool)
    result = cauchy(prediction, target, mask, center, scale, kernel_size=2,
                    velocity_scale_yards_per_second=1., time_decay=math.log(2.))
    # Every velocity error is (1,2) yd/s, regardless of kernel or forecast length.
    expected = ((1 + 4) * (0.5 + 0.25 + 0.125)) / (3 * 2)
    assert result['velocity_loss'].item() == pytest.approx(expected, rel=1e-13)
    assert result['velocity_window_mask'].tolist() == [[[True, True, True]]]
    longer = torch.cat((physical, physical[..., -1:, :] + torch.tensor([0.1, 0.2])), dim=2)
    long_target = (-center / scale).expand_as(longer)
    long_result = cauchy((longer - center) / scale, long_target,
                         torch.ones(1, 1, 5, dtype=torch.bool), center, scale,
                         kernel_size=2, velocity_scale_yards_per_second=1.)
    assert long_result['velocity_loss'].item() == pytest.approx(2.5, rel=1e-7)


@pytest.mark.parametrize('kernel_size', [2, 7])
def test_no_valid_velocity_windows_yields_differentiable_zero(kernel_size):
    inputs = list(example(shape=(1, 1, 4)))
    inputs[2][0, 0] = torch.tensor([True, False, True, False])
    inputs[0] = inputs[0].masked_fill(~inputs[2][..., None], float('nan')).requires_grad_()
    inputs[1] = inputs[1].masked_fill(~inputs[2][..., None], float('inf'))
    result = cauchy(*inputs, kernel_size=kernel_size)
    assert result['velocity_loss'].item() == 0
    assert not result['velocity_window_mask'].any()
    result['loss'].backward()
    assert torch.isfinite(inputs[0].grad).all()
    assert torch.count_nonzero(inputs[0].grad[~inputs[2]]) == 0


def test_motion_loss_does_not_cross_gap_and_ignores_isolated_postgap_target():
    prediction = torch.tensor([[[[0., 0.], [0., 0.], [float('nan'), float('nan')], [1e5, -1e5]]]],
                              dtype=torch.float64, requires_grad=True)
    mask = torch.tensor([[[True, True, False, True]]])
    target = torch.zeros_like(prediction).masked_fill(~mask[..., None], float('nan'))
    result = cauchy(prediction, target, mask, torch.zeros(2), torch.ones(2), kernel_size=2)
    assert result['velocity_window_mask'].tolist() == [[[True, False, False]]]
    assert result['velocity_loss'].item() == 0
    result['velocity_loss'].backward()
    assert torch.count_nonzero(prediction.grad) == 0


@pytest.mark.parametrize('kind', ['cauchy', 'huber'])
def test_equivalent_normalizations_produce_same_physical_loss(kind):
    mean, target, mask, center, scale = example()
    physical_prediction, physical_target = mean * scale + center, target * scale + center
    other_center, other_scale = torch.tensor([-2., 7.]), torch.tensor([0.7, 9.])
    original = evaluate(kind, (mean, target, mask, center, scale))
    equivalent = evaluate(kind, ((physical_prediction - other_center) / other_scale,
                                (physical_target - other_center) / other_scale,
                                mask, other_center, other_scale))
    torch.testing.assert_close(original, equivalent, atol=2e-13, rtol=2e-12)


def test_float32_cpu_autocast_finite_gradients_and_deterministic_repeatability():
    inputs = list(example(dtype=torch.float32))
    inputs[0].requires_grad_()
    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True, warn_only=False)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            first = cauchy(*inputs)
            second = cauchy(*inputs)
        assert first['loss'].dtype == torch.float32
        assert torch.equal(first['loss'], second['loss'])
        first['loss'].backward()
        assert torch.isfinite(inputs[0].grad).all()
        assert torch.are_deterministic_algorithms_enabled()
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)


def test_double_precision_gradcheck_with_gap():
    inputs = list(example(shape=(1, 1, 5)))
    inputs[2][0, 0, 3] = False
    inputs[0].requires_grad_()
    assert torch.autograd.gradcheck(lambda value: cauchy(value, *inputs[1:], kernel_size=2)['loss'],
                                   (inputs[0],), atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize('kind', ['cauchy', 'huber'])
@pytest.mark.parametrize('which', [0, 1])
def test_nonfinite_valid_values_fail(kind, which):
    inputs = list(example())
    inputs[which][0, 0, 0, 0] = float('nan')
    with pytest.raises(ValueError, match='nonfinite valid'):
        evaluate(kind, inputs)


def test_invalid_masks_statistics_and_empty_support_fail():
    inputs = list(example())
    with pytest.raises(ValueError, match='target_mask'):
        cauchy(inputs[0], inputs[1], inputs[2].float(), *inputs[3:])
    with pytest.raises(ValueError, match='no valid'):
        cauchy(inputs[0], inputs[1], torch.zeros_like(inputs[2]), *inputs[3:])
    with pytest.raises(ValueError, match='target_std'):
        cauchy(*inputs[:4], torch.tensor([0., 1.]))
    with pytest.raises(ValueError, match='unbatched'):
        cauchy(*inputs[:3], inputs[3][None], inputs[4])
    with pytest.raises(ValueError, match='fixed normalization'):
        cauchy(*inputs[:3], inputs[3].requires_grad_(), inputs[4])


@pytest.mark.parametrize('setting', [dict(cauchy_scale_yards=0), dict(velocity_weight=-1),
                                    dict(velocity_scale_yards_per_second=0), dict(kernel_size=0),
                                    dict(kernel_seed=-1), dict(frame_seconds=0), dict(time_decay=-1)])
def test_invalid_loss_settings_fail(setting):
    with pytest.raises(ValueError):
        cauchy(*example(), **setting)
