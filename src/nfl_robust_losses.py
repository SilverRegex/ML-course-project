"""Independent robust trajectory controls for later experiments, not active runs.

The 23rd-place writeup motivates Cauchy position loss and random-kernel velocity
matching; its numerical settings are unavailable. The choices here are explicit
reconstructions. All time weights enter once, with unweighted coordinate counts.
"""

import math

import torch
from torch import Tensor


def _positive(value, name, *, allow_zero=False):
    if (not isinstance(value, (int, float)) or isinstance(value, bool) or
            not math.isfinite(value) or value < 0 or (value == 0 and not allow_zero)):
        raise ValueError(f'{name} must be finite and {"nonnegative" if allow_zero else "positive"}')


def _masked_values(value: Tensor, mask: Tensor, name: str) -> Tensor:
    if (value.ndim != 4 or value.shape[-1] != 2 or min(value.shape[:3]) < 1 or
            not value.is_floating_point()):
        raise ValueError(f'{name} must be floating [B,P,H,2] with positive dimensions')
    if mask.shape != value.shape[:-1] or mask.dtype != torch.bool or mask.device != value.device:
        raise ValueError('target_mask must be bool [B,P,H] on the input device')
    if not torch.isfinite(value[mask]).all():
        raise ValueError(f'{name} has nonfinite valid values')
    dtype = torch.float64 if value.dtype == torch.float64 else torch.float32
    # Clear padding BEFORE subtraction, scaling or any other arithmetic.
    return value.masked_fill(~mask[..., None], 0).to(dtype)


def _physical_inputs(mean, target, target_mask, target_mean, target_std):
    if mean.shape != target.shape or mean.dtype != target.dtype or mean.device != target.device:
        raise ValueError('mean and target must have identical shapes, floating dtype and device')
    prediction = _masked_values(mean, target_mask, 'mean')
    truth = _masked_values(target, target_mask, 'target')
    if not target_mask.any():
        raise ValueError('target_mask has no valid frames')
    statistics = []
    for name, value in (('target_mean', target_mean), ('target_std', target_std)):
        if (value.shape != (2,) or not value.is_floating_point() or
                value.device != mean.device or not torch.isfinite(value).all()):
            raise ValueError(f'{name} must be finite, floating, unbatched [2] on the input device')
        if value.requires_grad:
            raise ValueError(f'{name} must be fixed normalization metadata')
        statistics.append(value.to(prediction.dtype))
    center, scale = statistics
    if not (scale > 0).all() or not torch.isfinite(scale).all() or not torch.isfinite(center).all():
        raise ValueError('target_std must be positive and statistics representable in the loss dtype')
    prediction = (prediction * scale + center).masked_fill(~target_mask[..., None], 0)
    truth = (truth * scale + center).masked_fill(~target_mask[..., None], 0)
    if not torch.isfinite(prediction).all() or not torch.isfinite(truth).all():
        raise ValueError('Physical displacement conversion overflowed')
    return prediction, truth


def masked_motion_differences(displacement: Tensor, target_mask: Tensor, *,
                              frame_seconds: float = 0.1) -> dict[str, Tensor]:
    """Physical velocity/acceleration with exact adjacent-frame support masks.

    displacement is [B,P,H,2] in yards, relative to the final observation.
    Prepend exact physical zero, not standardized zero or an inferred velocity.
    Velocity is yards/second; acceleration is yards/second squared. Time slots
    remain fixed across gaps; acceleration at future frame 1 is unsupported.
    """
    _positive(frame_seconds, 'frame_seconds')
    safe = _masked_values(displacement, target_mask, 'displacement')
    zero = safe.new_zeros((*safe.shape[:2], 1, 2))
    previous = torch.cat((zero, safe[:, :, :-1]), dim=2)
    anchor_valid = torch.ones_like(target_mask[:, :, :1])
    velocity_mask = target_mask & torch.cat((anchor_valid, target_mask[:, :, :-1]), dim=2)
    velocity = ((safe - previous) / frame_seconds).masked_fill(~velocity_mask[..., None], 0)
    acceleration_mask = velocity_mask & torch.cat(
        (torch.zeros_like(anchor_valid), velocity_mask[:, :, :-1]), dim=2)
    previous_velocity = torch.cat((zero, velocity[:, :, :-1]), dim=2)
    acceleration = ((velocity - previous_velocity) / frame_seconds).masked_fill(
        ~acceleration_mask[..., None], 0)
    return {'velocity': velocity, 'velocity_mask': velocity_mask,
            'acceleration': acceleration, 'acceleration_mask': acceleration_mask}


def positive_random_kernel(kernel_size: int, seed: int, *, device=None,
                           dtype=torch.float32) -> Tensor:
    """One positive unit-sum kernel, using an isolated seeded CPU generator.

    Sampling in CPU float64 gives the same base kernel for CPU/CUDA consumers
    without consuming global RNG state. Use a logged per-batch seed; reusing a
    seed intentionally reuses the kernel. This is not the author's known law.
    """
    if type(kernel_size) is not int or kernel_size < 1:
        raise ValueError('kernel_size must be a positive integer')
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError('seed must be an integer in [0, 2**63)')
    if dtype not in (torch.float32, torch.float64):
        raise ValueError('Kernel dtype must be float32 or float64')
    generator = torch.Generator(device='cpu').manual_seed(seed)
    # The positive floor is a declared reconstruction choice, not a fitted value.
    kernel = torch.rand(kernel_size, generator=generator, dtype=torch.float64) + 1e-6
    kernel = kernel / kernel.sum()
    return kernel.to(device=device, dtype=dtype)


def smooth_valid_motion(values: Tensor, mask: Tensor, kernel: Tensor) -> tuple[Tensor, Tensor]:
    """Stride-one trailing windows; omit any window touching an invalid slot.

    Fixed shifted weighted sums avoid convolution and overlapping-unfold backward.
    Outputs have max(H-K+1, 0) time slots, labeled by their window's final frame.
    No padding, gap filling, sequence compaction or kernel resizing occurs.
    """
    safe = _masked_values(values, mask, 'motion')
    if (kernel.ndim != 1 or kernel.numel() < 1 or kernel.device != values.device or
            not kernel.is_floating_point() or not torch.isfinite(kernel).all() or
            not (kernel > 0).all() or kernel.requires_grad):
        raise ValueError('kernel must be a fixed finite positive vector on the input device')
    kernel = kernel.to(safe.dtype)
    kernel = kernel / kernel.sum()
    count = max(0, values.shape[2] - kernel.numel() + 1)
    if not count:
        return safe[:, :, :0], mask[:, :, :0]
    result = torch.zeros_like(safe[:, :, :count])
    valid = torch.ones_like(mask[:, :, :count])
    for offset in range(kernel.numel()):
        result = result + safe[:, :, offset:offset + count] * kernel[offset]
        valid = valid & mask[:, :, offset:offset + count]
    return result.masked_fill(~valid[..., None], 0), valid


def _reduce(coordinate_loss, mask, time_decay, *, first_time_index=0):
    # Empty motion support yields a differentiable zero, not division by zero.
    selected = coordinate_loss[mask]
    if not selected.numel():
        return selected.sum()
    time = torch.arange(coordinate_loss.shape[2], device=mask.device,
                        dtype=coordinate_loss.dtype) + first_time_index
    weight = torch.exp(-time_decay * time)
    selected_weight = weight.view(1, 1, -1).expand(mask.shape)[mask]
    return (selected * selected_weight[:, None]).sum() / selected.numel()


def _cauchy(error, scale):
    """Stable log1p((error/scale)**2), without squaring a huge error."""
    scale = error.new_tensor(scale)
    if not torch.isfinite(scale) or scale <= 0:
        raise ValueError('cauchy_scale_yards is not representable in the loss dtype')
    magnitude = error.abs()
    small = torch.log1p((magnitude.clamp_max(scale) / scale).square())
    safe_large = magnitude.clamp_min(scale)
    large = 2 * (safe_large.log() - scale.log()) + torch.log1p((scale / safe_large).square())
    return torch.where(magnitude <= scale, small, large)


def cauchy_position_velocity_loss(
    mean: Tensor, target: Tensor, target_mask: Tensor, target_mean: Tensor, target_std: Tensor, *,
    cauchy_scale_yards: float, velocity_weight: float,
    velocity_scale_yards_per_second: float, kernel_size: int, kernel_seed: int,
    frame_seconds: float = 0.1, time_decay: float = 0.0,
) -> dict[str, Tensor]:
    """Return loss/components for later controls; all source-unknown scales explicit.

    mean/target are standardized [B,P,H,2]; metadata are archived [2] statistics
    of unknown original estimation provenance. Restore physical displacement
    once. Position is coordinate-mean dimensionless Cauchy; velocity is squared
    error of smoothed physical velocities divided by the explicit velocity scale.
    Total = position_loss + velocity_weight * velocity_loss. No auxiliary heads,
    inferred last history velocity, acceleration penalty or variance inputs.

    Returned kernel is shared across every player/coordinate in this batch.
    velocity_window_mask indexes the trailing window endpoints K..H. Each term
    uses once-applied exp(-time_decay*t), with t=0 at future frame 1, and an
    unweighted valid-coordinate denominator. A zero velocity weight skips motion
    arithmetic. No valid motion window yields zero velocity loss.
    """
    for value, name, allow_zero in ((cauchy_scale_yards, 'cauchy_scale_yards', False),
                                    (velocity_weight, 'velocity_weight', True),
                                    (velocity_scale_yards_per_second, 'velocity_scale_yards_per_second', False),
                                    (frame_seconds, 'frame_seconds', False),
                                    (time_decay, 'time_decay', True)):
        _positive(value, name, allow_zero=allow_zero)
    prediction, truth = _physical_inputs(mean, target, target_mask, target_mean, target_std)
    kernel = positive_random_kernel(kernel_size, kernel_seed, device=prediction.device,
                                    dtype=prediction.dtype)
    with torch.autocast(device_type=mean.device.type, enabled=False):
        position = _reduce(_cauchy(prediction - truth, cauchy_scale_yards), target_mask, time_decay)
        # Keep zero connected to valid predictions without summing large values.
        velocity = prediction[target_mask].reshape(-1)[0] * 0
        count = max(0, mean.shape[2] - kernel_size + 1)
        window_mask = torch.zeros((*target_mask.shape[:2], count), device=mean.device, dtype=torch.bool)
        if velocity_weight:
            predicted_motion = masked_motion_differences(prediction, target_mask, frame_seconds=frame_seconds)
            true_motion = masked_motion_differences(truth, target_mask, frame_seconds=frame_seconds)
            smooth_prediction, window_mask = smooth_valid_motion(
                predicted_motion['velocity'], predicted_motion['velocity_mask'], kernel)
            smooth_truth, _ = smooth_valid_motion(true_motion['velocity'], true_motion['velocity_mask'], kernel)
            error = (smooth_prediction - smooth_truth) / velocity_scale_yards_per_second
            velocity = _reduce(error.square(), window_mask, time_decay, first_time_index=kernel_size - 1)
        loss = position + velocity_weight * velocity
    if not torch.isfinite(loss):
        raise FloatingPointError('Robust loss overflowed; inspect physical scales and predictions')
    return {'loss': loss, 'position_loss': position, 'velocity_loss': velocity,
            'kernel': kernel, 'velocity_window_mask': window_mask}


def temporal_huber_loss(
    mean: Tensor, target: Tensor, target_mask: Tensor, target_mean: Tensor, target_std: Tensor, *,
    delta_yards: float, time_decay: float = 0.0,
) -> Tensor:
    """Once-weighted Huber in physical yards; no squared temporal weighting.

    Coordinate Huber = 0.5*error**2 inside delta, else delta*(abs(error)-0.5*delta).
    Reduced units are yards squared. Denominator is the unweighted valid
    coordinate count. This counterpart is not an exact second/fifth-place recipe.
    """
    _positive(delta_yards, 'delta_yards')
    _positive(time_decay, 'time_decay', allow_zero=True)
    prediction, truth = _physical_inputs(mean, target, target_mask, target_mean, target_std)
    with torch.autocast(device_type=mean.device.type, enabled=False):
        magnitude = (prediction - truth).abs()
        quadratic = magnitude.clamp_max(delta_yards)
        huber = 0.5 * quadratic.square() + delta_yards * (magnitude - quadratic)
        loss = _reduce(huber, target_mask, time_decay)
    if not torch.isfinite(loss):
        raise FloatingPointError('Temporal Huber overflowed; inspect physical scales and predictions')
    return loss
