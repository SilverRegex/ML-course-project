"""Analytic and masking checks for the shared neural trajectory losses."""

import math

import pytest
import torch

from nfl_losses import trajectory_loss


def _example(shape=(1, 1, 3), dtype=torch.float32):
    output = {
        'mean': torch.zeros((*shape, 2), dtype=dtype),
        'raw_variance': torch.zeros((*shape, 2), dtype=dtype),
        'auxiliary_mean': torch.zeros((*shape, 4), dtype=dtype),
        'auxiliary_raw_variance': torch.zeros((*shape, 4), dtype=dtype),
    }
    batch = {
        'target': torch.zeros((*shape, 2), dtype=dtype),
        'auxiliary_target': torch.zeros((*shape, 4), dtype=dtype),
        'target_mask': torch.ones(shape, dtype=torch.bool),
    }
    return output, batch


def _coordinate_loss(error, variance, kind):
    """Scalar reference independent of the tensor implementation."""
    if kind == 'gnll':
        return 0.5 * (math.log(variance) + error * error / variance)
    if kind == 'huber':
        magnitude = abs(error)
        return 0.5 * error * error if magnitude <= 0.5 else 0.5 * (magnitude - 0.25)
    return error * error


def test_gnll_matches_analytic_coordinate_average_and_auxiliary_weight():
    output, batch = _example(shape=(1, 1, 1))
    output['mean'][0, 0, 0] = torch.tensor([1.0, -2.0])
    batch['target'][0, 0, 0] = torch.tensor([0.5, 1.0])
    output['raw_variance'][0, 0, 0] = torch.tensor([-2.0, 0.7])
    output['auxiliary_mean'][0, 0, 0] = torch.tensor([0.25, 1.0, -0.75, 2.0])
    output['auxiliary_raw_variance'][0, 0, 0] = torch.tensor([-3.0, -0.5, 0.0, 1.5])
    floor = 0.03
    primary = sum(
        _coordinate_loss(error, math.log1p(math.exp(raw)) + floor, 'gnll')
        for error, raw in zip([0.5, -3.0], [-2.0, 0.7])
    ) / 2
    auxiliary = sum(
        _coordinate_loss(error, math.log1p(math.exp(raw)) + floor, 'gnll')
        for error, raw in zip([0.25, 1.0, -0.75, 2.0], [-3.0, -0.5, 0.0, 1.5])
    ) / 4

    loss = trajectory_loss(output, batch, min_variance=floor)

    assert loss.ndim == 0
    assert loss.dtype == torch.float32
    assert loss.item() == pytest.approx(primary + 0.8 * auxiliary, rel=1e-6)


@pytest.mark.parametrize('kind', ['gnll', 'huber', 'mse'])
@pytest.mark.parametrize('time_decay', [0.0, 0.4])
def test_nan_padding_preserves_loss_and_gradients(kind, time_decay):
    output, batch = _example(shape=(1, 1, 2))
    output['mean'].fill_(0.75)
    output['auxiliary_mean'].fill_(-0.25)
    for tensor in output.values():
        tensor.requires_grad_()
    expected = trajectory_loss(output, batch, kind=kind, time_decay=time_decay)
    expected.backward()

    padded_output, padded_batch = _example(shape=(2, 3, 5))
    for name, tensor in padded_output.items():
        tensor.fill_(float('nan'))
        tensor[:1, :1, :2] = output[name].detach()
        tensor.requires_grad_()
    padded_batch['target_mask'].fill_(False)
    padded_batch['target_mask'][:1, :1, :2] = True
    for name in ('target', 'auxiliary_target'):
        padded_batch[name].fill_(float('nan'))
        padded_batch[name][:1, :1, :2] = batch[name]

    actual = trajectory_loss(
        padded_output, padded_batch, kind=kind, time_decay=time_decay,
    )
    actual.backward()

    assert actual.item() == pytest.approx(expected.item(), rel=1e-6)
    for name, tensor in padded_output.items():
        if 'variance' in name and kind != 'gnll':
            assert tensor.grad is None
            continue
        assert torch.isfinite(tensor.grad).all()
        torch.testing.assert_close(tensor.grad[:1, :1, :2], output[name].grad)
        assert torch.count_nonzero(tensor.grad[~padded_batch['target_mask']]) == 0


@pytest.mark.parametrize('kind', ['gnll', 'huber', 'mse'])
def test_time_weights_are_applied_once_with_unweighted_coordinate_count(kind):
    output, batch = _example(shape=(1, 1, 3))
    output['mean'][0, 0] = torch.tensor([[0.25, -0.75], [9.0, 9.0], [1.0, -2.0]])
    output['auxiliary_mean'][0, 0] = torch.tensor([
        [8.0, 8.0, 8.0, 8.0], [0.25, -0.5, 1.5, -2.0], [0.75, 1.0, -0.25, -1.0],
    ])
    batch['target_mask'][0, 0] = torch.tensor([True, False, True])
    batch['auxiliary_mask'] = torch.tensor([[[False, True, True]]])
    decay = math.log(2.0)
    variance = math.log(2.0) + 1e-3
    primary = sum(
        (0.5 ** t) * _coordinate_loss(error, variance, kind)
        for t, errors in ((0, [0.25, -0.75]), (2, [1.0, -2.0]))
        for error in errors
    ) / 4
    auxiliary = sum(
        (0.5 ** t) * _coordinate_loss(error, variance, kind)
        for t, errors in ((1, [0.25, -0.5, 1.5, -2.0]), (2, [0.75, 1.0, -0.25, -1.0]))
        for error in errors
    ) / 8

    actual = trajectory_loss(output, batch, kind=kind, time_decay=decay)

    assert actual.item() == pytest.approx(primary + 0.8 * auxiliary, rel=1e-6)


@pytest.mark.parametrize('kind', ['gnll', 'huber', 'mse'])
def test_auxiliary_mask_is_independent_and_each_head_counts_its_coordinates(kind):
    output, batch = _example(shape=(1, 2, 2))
    batch['target_mask'] = torch.tensor([[[True, False], [False, False]]])
    batch['auxiliary_mask'] = torch.tensor([[[False, True], [True, True]]])
    batch['target'][~batch['target_mask']] = float('nan')
    batch['auxiliary_target'][~batch['auxiliary_mask']] = float('nan')
    output['mean'].fill_(1.0)
    output['auxiliary_mean'].fill_(2.0)
    for name, tensor in output.items():
        mask = batch['auxiliary_mask'] if name.startswith('auxiliary') else batch['target_mask']
        tensor[~mask] = float('nan')
    variance = math.log(2.0) + 1e-3
    expected = (_coordinate_loss(1.0, variance, kind)
                + 0.8 * _coordinate_loss(2.0, variance, kind))

    assert trajectory_loss(output, batch, kind=kind).item() == pytest.approx(expected)


@pytest.mark.parametrize('kind', ['gnll', 'huber', 'mse'])
def test_ragged_players_use_pooled_coordinate_count(kind):
    output, batch = _example(shape=(2, 2, 3))
    batch['target_mask'].fill_(False)
    batch['target_mask'][0, 0, 0] = True
    batch['target_mask'][1, 1, :] = True
    output['mean'][0, 0, 0] = torch.tensor([0.25, -0.5])
    output['mean'][1, 1, :] = torch.tensor([1.0, -2.0])
    variance = math.log(2.0) + 1e-3
    errors = [0.25, -0.5] + [1.0, -2.0] * 3
    expected = sum(_coordinate_loss(error, variance, kind) for error in errors) / len(errors)
    actual = trajectory_loss(output, batch, kind=kind, auxiliary_weight=0.0)
    assert actual.item() == pytest.approx(expected)


@pytest.mark.parametrize('kind', ['gnll', 'huber', 'mse'])
def test_missing_auxiliary_mask_defaults_to_target_mask(kind):
    output, batch = _example()
    batch['target_mask'][..., 1] = False
    batch['auxiliary_target'][..., 1, :] = float('nan')
    implicit = trajectory_loss(output, batch, kind=kind)
    batch['auxiliary_mask'] = batch['target_mask'].clone()
    explicit = trajectory_loss(output, batch, kind=kind)
    torch.testing.assert_close(implicit, explicit)


@pytest.mark.parametrize('kind', ['gnll', 'huber', 'mse'])
@pytest.mark.parametrize('head', ['primary', 'auxiliary'])
@pytest.mark.parametrize('empty_shape', [False, True])
def test_empty_active_masks_are_rejected(kind, head, empty_shape):
    output, batch = _example(shape=(1, 1, 0) if empty_shape else (1, 1, 3))
    if head == 'primary' or empty_shape:
        batch['target_mask'].fill_(False)
        expected_head = 'primary'
    else:
        batch['auxiliary_mask'] = torch.zeros_like(batch['target_mask'])
        expected_head = 'auxiliary'
    with pytest.raises(ValueError, match=f'{expected_head} mask has no valid frames'):
        trajectory_loss(output, batch, kind=kind)


@pytest.mark.parametrize('kind', ['gnll', 'huber', 'mse'])
@pytest.mark.parametrize('head', ['primary', 'auxiliary'])
@pytest.mark.parametrize('value', [float('nan'), float('inf'), -float('inf')])
def test_nonfinite_valid_targets_are_rejected(kind, head, value):
    output, batch = _example()
    name = 'target' if head == 'primary' else 'auxiliary_target'
    batch[name][0, 0, 0, 0] = value
    with pytest.raises(ValueError, match=f'{head} valid targets must be finite'):
        trajectory_loss(output, batch, kind=kind)


@pytest.mark.parametrize('kind', ['gnll', 'huber', 'mse'])
def test_zero_auxiliary_weight_allows_primary_only_inputs(kind):
    output, batch = _example()
    output['mean'].fill_(1.0)
    output = {key: value for key, value in output.items() if not key.startswith('auxiliary')}
    batch = {key: value for key, value in batch.items() if not key.startswith('auxiliary')}
    if kind != 'gnll':
        del output['raw_variance']
    variance = math.log(2.0) + 1e-3
    actual = trajectory_loss(output, batch, kind=kind, auxiliary_weight=0.0)
    assert actual.item() == pytest.approx(_coordinate_loss(1.0, variance, kind))


@pytest.mark.parametrize('kind', ['huber', 'mse'])
def test_controls_do_not_require_variance_outputs(kind):
    output, batch = _example(shape=(1, 1, 1))
    output['mean'][0, 0, 0] = torch.tensor([0.25, 1.0])
    output['auxiliary_mean'].fill_(-0.75)
    del output['raw_variance'], output['auxiliary_raw_variance']
    expected = sum(_coordinate_loss(error, 1.0, kind) for error in (0.25, 1.0)) / 2
    expected += 0.8 * _coordinate_loss(-0.75, 1.0, kind)
    assert trajectory_loss(output, batch, kind=kind).item() == pytest.approx(expected)


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16, torch.float32])
def test_gnll_float32_variance_floor_and_finite_gradients_for_negative_logits(dtype):
    output, batch = _example(shape=(1, 1, 2), dtype=dtype)
    output['mean'].fill_(0.125)
    output['auxiliary_mean'].fill_(-0.125)
    for name in ('raw_variance', 'auxiliary_raw_variance'):
        output[name][..., 0, :] = -20.0
        output[name][..., 1, :] = -1000.0
    for tensor in output.values():
        tensor.requires_grad_()

    loss = trajectory_loss(output, batch)
    loss.backward()

    expected = 1.8 * _coordinate_loss(0.125, 1e-3, 'gnll')
    assert loss.dtype == torch.float32
    assert loss.item() == pytest.approx(expected, rel=1e-5)
    for tensor in output.values():
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()
    assert torch.count_nonzero(output['mean'].grad) == output['mean'].numel()
    assert torch.count_nonzero(output['auxiliary_mean'].grad) == output['auxiliary_mean'].numel()


@pytest.mark.parametrize('kind', ['gnll', 'huber', 'mse'])
def test_invalid_mask_shape_and_dtype_are_rejected(kind):
    output, batch = _example()
    batch['target_mask'] = batch['target_mask'].float()
    with pytest.raises(ValueError, match='mask must be bool'):
        trajectory_loss(output, batch, kind=kind)
    batch['target_mask'] = torch.ones((1, 1, 3, 1), dtype=torch.bool)
    with pytest.raises(ValueError, match='mask must be bool'):
        trajectory_loss(output, batch, kind=kind)


@pytest.mark.parametrize('name, value', [
    ('kind', 'mae'),
    ('auxiliary_weight', -0.1), ('auxiliary_weight', float('nan')),
    ('time_decay', -0.1), ('time_decay', float('inf')),
    ('min_variance', 0.0), ('min_variance', -1e-3), ('min_variance', float('nan')),
])
def test_invalid_loss_configuration_is_rejected(name, value):
    output, batch = _example()
    with pytest.raises(ValueError):
        trajectory_loss(output, batch, **{name: value})
