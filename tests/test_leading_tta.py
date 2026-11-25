"""Synthetic reflection proofs with nonzero source/target centers and padding."""

import ast
from copy import deepcopy
from pathlib import Path

import pytest
import torch

from nfl_leading_tta import DYNAMIC_FEATURES, STATIC_COORDINATES, apply_reflection, invert_reflection_mean


@pytest.fixture
def metadata():
    # Read only literal source constants; no source imports/cells/data are executed.
    path = Path(__file__).resolve().parents[1] / 'research/public_solutions/code/chack3/nfl2026-1st-place-train/source.py'
    tree = ast.parse(path.read_text())
    values = {}
    feature_lists = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in ('feature_mean', 'feature_std', 'target_mean', 'target_std'):
                    values[target.id] = ast.literal_eval(node.value)
                if isinstance(target, ast.Attribute) and target.attr == 'ext_feat_names':
                    feature_lists.append(ast.literal_eval(node.value))
    assert list(DYNAMIC_FEATURES) in feature_lists
    values['ext_feat_names'] = list(DYNAMIC_FEATURES)
    return values


@pytest.fixture
def batch(metadata):
    dtype = torch.float64
    player = torch.tensor([[True, True, True, False]])
    history = torch.zeros(1, 20, dtype=torch.bool)
    history[0, [16, 18, 19]] = True
    valid = player[..., None] & history[:, None]
    time = torch.arange(20, dtype=dtype)
    positions = torch.empty(1, 4, 20, 2, dtype=dtype)
    positions[..., 0] = 20 + 0.3 * time + torch.arange(4, dtype=dtype)[None, :, None] * 5
    positions[..., 1] = 12 - 0.1 * time + torch.arange(4, dtype=dtype)[None, :, None] * 2
    direction = torch.tensor([30., 120., 275., 90.], dtype=dtype)[None, :, None].expand(1, 4, 20)
    facing = direction + 10
    speed = torch.ones(1, 4, 20, 1, dtype=dtype) * 4
    raw = torch.cat((positions, speed, torch.ones_like(speed) * 1.5,
                     direction[..., None], facing[..., None]), -1)
    velocity = speed * torch.stack((torch.deg2rad(direction).cos(), torch.deg2rad(direction).sin()), -1)
    orientation = torch.stack((torch.deg2rad(facing).cos(), torch.deg2rad(facing).sin()), -1)
    ball = torch.tensor([[65., 35.]], dtype=dtype)
    physical = torch.cat((positions, orientation[..., [1, 0]], ball[:, None, None] - positions,
                          positions[:, 1:2] - positions, velocity[..., [1, 0]]), -1)
    means = torch.tensor([metadata['feature_mean'][name] for name in DYNAMIC_FEATURES], dtype=dtype)
    std = torch.tensor([metadata['feature_std'][name] for name in DYNAMIC_FEATURES], dtype=dtype)
    dynamic = ((physical - means) / std).masked_fill(~valid[..., None], 0)
    static = torch.zeros(1, 4, 12, dtype=dtype)
    static[0, :3, :4] = torch.eye(4, dtype=dtype)[torch.tensor([0, 1, 2])]
    static[..., 4] = .75
    static[..., 5] = -1
    static_physical = torch.cat((positions[:, 2:3, -1].expand(1, 4, 2),
                                 ball[:, None].expand(1, 4, 2), positions[:, :, -1]), -1)
    static_mean = torch.tensor([metadata['feature_mean'][name] for name in STATIC_COORDINATES], dtype=dtype)
    static_std = torch.tensor([metadata['feature_std'][name] for name in STATIC_COORDINATES], dtype=dtype)
    static[..., 6:] = (static_physical - static_mean) / static_std
    static[~player] = 0
    return dict(dynamic=dynamic, static=static, raw_motion=raw, positions=positions,
                velocities=velocity, orientation=orientation, ball=ball,
                player_mask=player, history_mask=history, roles=torch.tensor([[0, 1, 2, 0]]),
                game_id=torch.tensor([123]), num_frames_output=torch.tensor([8]), shift=torch.tensor([0]))


@pytest.mark.parametrize('flip_x,flip_y', [(False, False), (True, False), (False, True), (True, True)])
def test_physical_and_normalized_source_features_reflect_consistently(batch, metadata, flip_x, flip_y):
    output = apply_reflection(batch, metadata, flip_x, flip_y)
    valid = batch['player_mask'][..., None] & batch['history_mask'][:, None]
    sign = torch.tensor([-1. if flip_x else 1., -1. if flip_y else 1.], dtype=torch.float64)
    offset = torch.tensor([120. if flip_x else 0., 53.3 if flip_y else 0.], dtype=torch.float64)
    torch.testing.assert_close(output['positions'][valid], (batch['positions'] * sign + offset)[valid])
    torch.testing.assert_close(output['ball'], batch['ball'] * sign + offset)
    torch.testing.assert_close(output['velocities'][valid], (batch['velocities'] * sign)[valid])
    torch.testing.assert_close(output['orientation'][valid], (batch['orientation'] * sign)[valid])
    torch.testing.assert_close(output['raw_motion'][valid][..., 2:4], batch['raw_motion'][valid][..., 2:4])
    for raw_col, vector_name in ((4, 'velocities'), (5, 'orientation')):
        radians = torch.deg2rad(output['raw_motion'][..., raw_col])
        unit = torch.stack((radians.cos(), radians.sin()), -1)
        if raw_col == 4:
            unit *= output['raw_motion'][..., 2:3]
        torch.testing.assert_close(unit[valid], output[vector_name][valid], rtol=1e-12, atol=1e-12)
    # Independently rebuild the pinned feature formulas from reflected geometry.
    expected_physical = torch.cat((output['positions'], output['orientation'][..., [1, 0]],
                                   output['ball'][:, None, None] - output['positions'],
                                   output['positions'][:, 1:2] - output['positions'],
                                   output['velocities'][..., [1, 0]]), -1)
    means = output['dynamic'].new_tensor([metadata['feature_mean'][name] for name in DYNAMIC_FEATURES])
    std = output['dynamic'].new_tensor([metadata['feature_std'][name] for name in DYNAMIC_FEATURES])
    torch.testing.assert_close(output['dynamic'][valid], ((expected_physical - means) / std)[valid])
    static_mean = means.new_tensor([metadata['feature_mean'][name] for name in STATIC_COORDINATES])
    static_std = means.new_tensor([metadata['feature_std'][name] for name in STATIC_COORDINATES])
    actual = output['static'][..., 6:] * static_std + static_mean
    original = batch['static'][..., 6:] * static_std + static_mean
    torch.testing.assert_close(actual[batch['player_mask']], (original * sign.repeat(3) + offset.repeat(3))[batch['player_mask']])
    torch.testing.assert_close(output['static'][..., :6], batch['static'][..., :6])


@pytest.mark.parametrize('flip_x,flip_y', [(True, False), (False, True), (True, True)])
def test_double_reflection_identity_and_no_mutation(batch, metadata, flip_x, flip_y):
    snapshot = deepcopy(batch)
    once = apply_reflection(batch, metadata, flip_x, flip_y)
    twice = apply_reflection(once, metadata, flip_x, flip_y)
    valid = batch['player_mask'][..., None] & batch['history_mask'][:, None]
    for name in ('dynamic', 'positions', 'velocities', 'orientation', 'raw_motion'):
        torch.testing.assert_close(twice[name][valid], batch[name][valid])
        torch.testing.assert_close(batch[name], snapshot[name])
    for name in ('static', 'ball', 'roles', 'history_mask', 'player_mask', 'game_id', 'num_frames_output', 'shift'):
        torch.testing.assert_close(twice[name], batch[name])
    once['positions'].zero_()
    torch.testing.assert_close(batch['positions'], snapshot['positions'])


def test_poisoned_padding_has_zero_outputs_and_finite_zero_gradients(batch, metadata):
    valid = batch['player_mask'][..., None] & batch['history_mask'][:, None]
    for name in ('dynamic', 'positions', 'velocities', 'orientation', 'raw_motion'):
        batch[name][~valid] = float('nan')
        batch[name].requires_grad_()
    batch['static'][~batch['player_mask']] = float('inf')
    batch['static'].requires_grad_()
    output = apply_reflection(batch, metadata, True, True)
    sum(output[name].square().sum() for name in ('dynamic', 'static', 'positions', 'velocities', 'orientation', 'raw_motion')).backward()
    for name in ('dynamic', 'positions', 'velocities', 'orientation', 'raw_motion'):
        assert torch.isfinite(output[name]).all()
        assert torch.count_nonzero(output[name][~valid]) == 0
        assert torch.isfinite(batch[name].grad).all()
        assert torch.count_nonzero(batch[name].grad[~valid]) == 0
    assert torch.isfinite(batch['static'].grad).all()
    assert torch.count_nonzero(batch['static'].grad[~batch['player_mask']]) == 0


def test_label_fields_are_ignored_and_excluded(batch, metadata):
    expected = apply_reflection(batch, metadata, True, False)
    batch.update(target=object(), target_mask=object(), auxiliary_target=object(), auxiliary_mask=object(), future=object())
    actual = apply_reflection(batch, metadata, True, False)
    assert not {'target', 'target_mask', 'auxiliary_target', 'auxiliary_mask', 'future'} & actual.keys()
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name])


@pytest.mark.parametrize('flip_x,flip_y', [(False, False), (True, False), (False, True), (True, True)])
def test_fp32_identity_untouched_channels_and_finite_source_padding_are_bitwise_preserved(batch, metadata, flip_x, flip_y):
    batch = {name: value.float() if value.is_floating_point() else value for name, value in batch.items()}
    valid = batch['player_mask'][..., None] & batch['history_mask'][:, None]
    # Source broadcasts horizon, shift, passer and ball into padded slots.
    batch['static'][0, 3, 4:10] = batch['static'][0, 0, 4:10]
    # A champion convolution can also consume leading history padding.
    batch['dynamic'][~valid] = .37123456
    snapshot = deepcopy(batch)
    output = apply_reflection(batch, metadata, flip_x, flip_y)
    for name in ('dynamic', 'positions', 'velocities', 'orientation', 'raw_motion'):
        assert torch.equal(output[name][~valid], batch[name][~valid])
    assert torch.equal(output['static'][~batch['player_mask']], batch['static'][~batch['player_mask']])
    assert torch.equal(output['static'][..., :6], batch['static'][..., :6])
    untouched = [i for i, axis in enumerate((0, 1, 1, 0, 0, 1, 0, 1, 1, 0)) if not (flip_x, flip_y)[axis]]
    assert torch.equal(output['dynamic'][..., untouched], batch['dynamic'][..., untouched])
    if not flip_x and not flip_y:
        for name in snapshot:
            assert torch.equal(output[name], snapshot[name])
        output['static'].zero_()
    for name in snapshot:
        assert torch.equal(batch[name], snapshot[name])


@pytest.mark.parametrize('flip_x,flip_y', [(False, False), (True, False), (False, True)])
def test_inverse_identity_and_unflipped_axis_are_bitwise_equal_in_fp32(flip_x, flip_y):
    generator = torch.Generator().manual_seed(5)
    prediction = torch.randn(2, 4, 48, 2, generator=generator)
    center, std = torch.tensor([2.472513, -.719843]), torch.tensor([3.918673, 1.710391])
    restored = invert_reflection_mean(prediction, center, std, flip_x, flip_y)
    for axis, flipped in enumerate((flip_x, flip_y)):
        if not flipped:
            assert torch.equal(restored[..., axis], prediction[..., axis])


@pytest.mark.parametrize('center', [torch.tensor([2.4, -.7]), torch.zeros(2)])
@pytest.mark.parametrize('flip_x,flip_y', [(False, False), (True, False), (False, True), (True, True)])
def test_inverse_displacement_matches_original_absolute_coordinates(center, flip_x, flip_y):
    center, std = center.double(), torch.tensor([3.9, 1.7], dtype=torch.float64)
    displacement = torch.tensor([[[[4., -2.], [8., 3.]]]], dtype=torch.float64)
    release = torch.tensor([[[[90., 12.]]]], dtype=torch.float64)
    sign = torch.tensor([-1. if flip_x else 1., -1. if flip_y else 1.], dtype=torch.float64)
    offset = torch.tensor([120. if flip_x else 0., 53.3 if flip_y else 0.], dtype=torch.float64)
    reflected_mean = (sign * displacement - center) / std
    actual = invert_reflection_mean(reflected_mean, center, std, flip_x, flip_y)
    torch.testing.assert_close(actual * std + center + release, displacement + release)
    reflected_absolute = release * sign + offset + reflected_mean * std + center
    torch.testing.assert_close((reflected_absolute - offset) * sign, displacement + release)
    # Applying the inverse twice is the identity for normalized displacements.
    twice = invert_reflection_mean(actual, center, std, flip_x, flip_y)
    torch.testing.assert_close(twice, reflected_mean)


def test_zero_physical_displacement_and_masked_prediction_padding():
    center, std = torch.tensor([2., -3.]), torch.tensor([4., 2.])
    pred = (-center / std).expand(1, 2, 3, 2).clone()
    pred[:, 1] = float('nan')
    pred.requires_grad_()
    player = torch.tensor([[True, False]])
    output = invert_reflection_mean(pred, center, std, True, True, player_mask=player)
    torch.testing.assert_close(output[:, 0], (-center / std).expand(1, 3, 2))
    assert torch.count_nonzero(output[:, 1]) == 0
    output.sum().backward()
    assert torch.isfinite(pred.grad).all()
    assert torch.count_nonzero(pred.grad[:, 1]) == 0


def test_fully_padded_play_returns_finite_zero_observation_tensors(batch, metadata):
    batch['player_mask'].zero_()
    batch['history_mask'].zero_()
    for name in ('dynamic', 'static', 'positions', 'velocities', 'orientation', 'raw_motion', 'ball'):
        batch[name].fill_(float('nan'))
    output = apply_reflection(batch, metadata, True, True)
    for name in ('dynamic', 'static', 'positions', 'velocities', 'orientation', 'raw_motion', 'ball'):
        assert torch.isfinite(output[name]).all()
        assert torch.count_nonzero(output[name]) == 0


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
def test_low_precision_prediction_inverse_uses_float32_and_finite_gradients(dtype):
    center, std = torch.tensor([2., -3.]), torch.tensor([4., 2.])
    value = torch.tensor([[[[1.25, -.5], [2., 1.]]]], dtype=dtype, requires_grad=True)
    output = invert_reflection_mean(value, center, std, True, False)
    expected = (value.detach().float() * std + center) * torch.tensor([-1., 1.])
    expected = (expected - center) / std
    assert output.dtype == torch.float32
    torch.testing.assert_close(output, expected)
    output.square().sum().backward()
    assert torch.isfinite(value.grad).all()


@pytest.mark.parametrize('problem', ['order', 'missing_scale', 'zero_std', 'valid_nan', 'mask_dtype', 'target_mismatch'])
def test_invalid_metadata_or_observations_fail_early(batch, metadata, problem):
    if problem == 'order':
        metadata['ext_feat_names'][2:4] = reversed(metadata['ext_feat_names'][2:4])
    elif problem == 'missing_scale':
        del metadata['feature_std']['ori_cos']
    elif problem == 'zero_std':
        metadata['target_std']['dx'] = 0
    elif problem == 'valid_nan':
        batch['dynamic'][0, 0, 19, 0] = float('nan')
    elif problem == 'mask_dtype':
        batch['history_mask'] = batch['history_mask'].float()
    else:
        batch['target_mean'] = torch.zeros(2)
    with pytest.raises(ValueError):
        apply_reflection(batch, metadata, True, False)
