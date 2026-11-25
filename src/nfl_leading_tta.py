"""Pure canonical-field reflections for the pinned champion feature layout.

No model, dataset construction, training augmentation, labels or statistics
fitting is invoked. Supply the pinned source's feature/target statistics.
"""

from collections.abc import Mapping

import torch
from torch import Tensor


DYNAMIC_FEATURES = (
    'x', 'y', 'ori_sin', 'ori_cos', 'ball_land_x_dx', 'ball_land_y_dy',
    'receiver_dx', 'receiver_dy', 'dir_sin_s', 'dir_cos_s',
)
STATIC_COORDINATES = (
    'passer_last_x', 'passer_last_y', 'ball_land_x', 'ball_land_y',
    'player_last_x', 'player_last_y',
)
FIELD_SIZE = (120.0, 53.3)
# Only documented observation/request metadata is propagated; future labels,
# masks, predictions and arbitrary extra fields are excluded by construction.
OPTIONAL_METADATA = (
    'game_id', 'play_id', 'nfl_id', 'index', 'week', 'play_direction',
    'roles', 'player_role', 'num_frame_output', 'num_frames_output',
    'num_player_input', 'num_player_output', 'frame_shift_size', 'shift',
)


def _floating_vector(value, device, dtype, name):
    if isinstance(value, Tensor):
        if not value.is_floating_point():
            raise ValueError(f'{name} must be floating point')
        vector = value.to(device=device, dtype=dtype)
    else:
        vector = torch.as_tensor(value, device=device, dtype=dtype)
    if vector.shape != (2,) or not torch.isfinite(vector).all():
        raise ValueError(f'{name} must be finite [2]')
    return vector


def _target_statistics(mean, std, device, dtype):
    if isinstance(mean, Mapping):
        mean = [mean[name] for name in ('dx', 'dy')]
    if isinstance(std, Mapping):
        std = [std[name] for name in ('dx', 'dy')]
    mean = _floating_vector(mean, device, dtype, 'target_mean')
    std = _floating_vector(std, device, dtype, 'target_std')
    if (std <= 0).any():
        raise ValueError('target_std must be positive')
    return mean, std


def _feature_statistics(metadata, names, device, dtype):
    try:
        means = [metadata['feature_mean'][name] for name in names]
        scales = [metadata['feature_std'][name] for name in names]
    except (KeyError, TypeError) as exc:
        raise ValueError('Metadata must contain all named pinned feature statistics') from exc
    means = torch.as_tensor(means, device=device, dtype=dtype)
    scales = torch.as_tensor(scales, device=device, dtype=dtype)
    if not torch.isfinite(means).all() or not torch.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError('Feature means/std must be finite with positive std')
    return means, scales


def _reflection_flags(flip_x, flip_y):
    if type(flip_x) is not bool or type(flip_y) is not bool:
        raise ValueError('flip_x and flip_y must be bool')


def apply_reflection(batch: Mapping[str, Tensor], metadata: Mapping,
                     flip_x=False, flip_y=False) -> dict:
    """Return an independent observation-only reflected batch, without labels.

    Required common tensors: dynamic[B,P,20,10], static[B,P,12],
    raw_motion[B,P,20,6] (canonical x,y,s,a,MATH dir/o degrees),
    positions/velocities/orientation[B,P,20,2], ball[B,2], boolean
    player_mask[B,P], history_mask[B,20]. Valid observations must be finite.
    Finite padding is preserved, including source static broadcasts. Nonfinite
    padding is erased before arithmetic. Identity copies inputs without any
    normalization round trip; reflected geometry uses observation masks.

    metadata requires ext_feat_names exactly DYNAMIC_FEATURES, feature_mean/std
    mappings for those names plus STATIC_COORDINATES, and target_mean/std as
    [2] vectors or source mappings containing dx/dy. No values are fitted.
    Fixed canonical field reflections are x'=120-x and y'=53.3-y.
    Dynamic/static geometry is denormalized, reflected and renormalized with
    the same source statistics; roles, horizon and shift remain unchanged for
    real players. Existing optional request/identity fields are copied. Future
    target/auxiliary tensors and all future masks are omitted, never inspected.
    """
    _reflection_flags(flip_x, flip_y)
    if tuple(metadata.get('ext_feat_names', ())) != DYNAMIC_FEATURES:
        raise ValueError('ext_feat_names must match the pinned ten-feature order')
    dynamic = batch['dynamic']
    if dynamic.ndim != 4 or dynamic.shape[2:] != (20, 10) or min(dynamic.shape[:2]) < 1:
        raise ValueError('dynamic must be [B,P,20,10] with B/P > 0')
    b, p = dynamic.shape[:2]
    shapes = dict(static=(b, p, 12), raw_motion=(b, p, 20, 6),
                  positions=(b, p, 20, 2), velocities=(b, p, 20, 2),
                  orientation=(b, p, 20, 2), ball=(b, 2),
                  player_mask=(b, p), history_mask=(b, 20))
    for name, shape in shapes.items():
        if batch[name].shape != shape or batch[name].device != dynamic.device:
            raise ValueError(f'{name} must be {shape} on the dynamic device')
    for name in ('player_mask', 'history_mask'):
        if batch[name].dtype != torch.bool:
            raise ValueError(f'{name} must be bool')
    dtype = torch.float64 if dynamic.dtype == torch.float64 else torch.float32
    valid = batch['player_mask'][..., None] & batch['history_mask'][:, None, :]
    player = batch['player_mask']
    masks = dict(dynamic=valid, raw_motion=valid, positions=valid,
                 velocities=valid, orientation=valid, static=player, ball=player.any(-1))
    result = {}
    for name, mask in masks.items():
        value = batch[name]
        if not value.is_floating_point():
            raise ValueError(f'{name} must be floating point')
        # Padding passes through the champion's convolution/BatchNorm stems.
        # Retain its finite source values, while excluding poisoned padding
        # from arithmetic and gradients. Never canonicalize identity padding.
        value = value.masked_fill(~mask[..., None] & ~torch.isfinite(value), 0.0).to(dtype=dtype)
        if not torch.isfinite(value).all():
            raise ValueError(f'{name} contains nonfinite valid observations')
        result[name] = value.clone()
    dynamic_mean, dynamic_std = _feature_statistics(metadata, DYNAMIC_FEATURES, dynamic.device, dtype)
    static_mean, static_std = _feature_statistics(metadata, STATIC_COORDINATES, dynamic.device, dtype)
    target_mean, target_std = _target_statistics(metadata['target_mean'], metadata['target_std'], dynamic.device, dtype)
    # Reject mismatched metadata if existing target scales are also supplied.
    for name, expected in (('target_mean', target_mean), ('target_std', target_std)):
        if name in batch:
            actual = _floating_vector(batch[name], dynamic.device, dtype, name)
            if not torch.allclose(actual, expected, rtol=1e-6, atol=1e-7):
                raise ValueError(f'{name} disagrees with reflection metadata')
        result[name] = expected.clone()

    sign = dynamic.new_tensor([-1.0 if flip_x else 1.0, -1.0 if flip_y else 1.0]).to(dtype)
    offset = sign.new_tensor([120.0 if flip_x else 0.0, 53.3 if flip_y else 0.0])
    # Math-angle vectors: sin is y; cos is x. Source velocity order is vy,vx.
    feature_sign = sign[[0, 1, 1, 0, 0, 1, 0, 1, 1, 0]]
    feature_offset = sign.new_zeros(10)
    feature_offset[:2] = offset
    if flip_x or flip_y:
        # Do not round-trip unchanged axes/channels: this matters in FP32,
        # especially for identity and for the untouched axis of a reflection.
        changed = feature_sign < 0
        physical = result['dynamic'][..., changed] * dynamic_std[changed] + dynamic_mean[changed]
        transformed = (physical * feature_sign[changed] + feature_offset[changed] - dynamic_mean[changed]) / dynamic_std[changed]
        result['dynamic'][..., changed] = torch.where(valid[..., None], transformed, result['dynamic'][..., changed])
        changed = sign.repeat(3) < 0
        coordinates = result['static'][..., 6:12].clone()
        physical = coordinates[..., changed] * static_std[changed] + static_mean[changed]
        transformed = (physical * sign.repeat(3)[changed] + offset.repeat(3)[changed] - static_mean[changed]) / static_std[changed]
        coordinates[..., changed] = torch.where(player[..., None], transformed, coordinates[..., changed])
        result['static'][..., 6:12] = coordinates
        for name in ('positions', 'ball'):
            result[name] = torch.where(masks[name][..., None], result[name] * sign + offset, result[name])
        for name in ('velocities', 'orientation'):
            result[name] = torch.where(valid[..., None], result[name] * sign, result[name])
        result['raw_motion'][..., :2] = torch.where(valid[..., None], result['raw_motion'][..., :2] * sign + offset,
                                                   result['raw_motion'][..., :2])
        angles = result['raw_motion'][..., 4:6]
        if flip_x:
            angles = 180.0 - angles
        if flip_y:
            angles = -angles
        result['raw_motion'][..., 4:6] = torch.where(valid[..., None], angles.remainder(360.0), result['raw_motion'][..., 4:6])
    result['player_mask'], result['history_mask'] = player.clone(), batch['history_mask'].clone()
    for name in OPTIONAL_METADATA:
        if name in batch:
            value = batch[name]
            result[name] = value.clone() if isinstance(value, Tensor) else value
    return result


def invert_reflection_mean(mean: Tensor, target_mean, target_std,
                           flip_x=False, flip_y=False, *, player_mask=None) -> Tensor:
    """Undo reflection of normalized displacement, not absolute coordinates.

    Compute sign*(mean*std+center), then renormalize once. No field translation
    remains in displacement because the reflected release position cancels it.
    Input ends in two coordinates; optional player_mask[B,P] excludes padded
    predictions without any future-label mask. Only means are inverted;
    extra heads/variance outputs are intentionally not transformed or averaged.
    """
    _reflection_flags(flip_x, flip_y)
    if mean.ndim < 2 or mean.shape[-1] != 2 or not mean.is_floating_point():
        raise ValueError('mean must be floating point with final coordinate dimension 2')
    dtype = torch.float64 if mean.dtype == torch.float64 else torch.float32
    value = mean.to(dtype=dtype)
    mask = None
    if player_mask is not None:
        if mean.ndim < 3 or player_mask.shape != mean.shape[:2] or player_mask.dtype != torch.bool or player_mask.device != mean.device:
            raise ValueError('player_mask must be bool [B,P] on the prediction device')
        mask = player_mask.reshape(*player_mask.shape, *([1] * (mean.ndim - 2)))
        value = value.masked_fill(~mask, 0.0)
    if not torch.isfinite(value).all():
        raise ValueError('Nonfinite valid reflected predictions')
    center, std = _target_statistics(target_mean, target_std, mean.device, dtype)
    sign = value.new_tensor([-1.0 if flip_x else 1.0, -1.0 if flip_y else 1.0])
    restored = value.clone()
    changed = sign < 0
    restored[..., changed] = (sign[changed] * (value[..., changed] * std[changed] + center[changed]) - center[changed]) / std[changed]
    return restored if mask is None else restored.masked_fill(~mask, 0.0)
