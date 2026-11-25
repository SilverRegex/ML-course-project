"""Masked coordinate losses shared by the champion and GRU ablation models."""

import math
from collections.abc import Mapping

import torch
from torch import Tensor
from torch.nn import functional as F


def _masked_loss(mean, target, mask, raw_variance, kind, time_decay,
                 min_variance, coordinates, name):
    """Select valid frames before arithmetic so padded NaNs cannot enter autograd."""
    if target.ndim != 4 or target.shape[-1] != coordinates:
        raise ValueError(f'{name} target must have shape [B, P, H, {coordinates}]')
    if mean.shape != target.shape:
        raise ValueError(f'{name} mean and target must have identical shapes')
    if mask.dtype != torch.bool or mask.shape != target.shape[:-1]:
        raise ValueError(f'{name} mask must be bool with shape [B, P, H]')
    if mean.device != target.device or mask.device != target.device:
        raise ValueError(f'{name} mean, target and mask must be on the same device')
    if not mask.any().item():
        raise ValueError(f'{name} mask has no valid frames')

    valid_target = target[mask].float()
    valid_mean = mean[mask].float()
    if not torch.isfinite(valid_target).all().item():
        raise ValueError(f'{name} valid targets must be finite')
    if not torch.isfinite(valid_mean).all().item():
        raise ValueError(f'{name} valid means must be finite')

    if kind == 'gnll':
        if raw_variance.shape != target.shape:
            raise ValueError(f'{name} raw variance and target must have identical shapes')
        if raw_variance.device != target.device:
            raise ValueError(f'{name} raw variance and target must be on the same device')
        valid_raw_variance = raw_variance[mask].float()
        if not torch.isfinite(valid_raw_variance).all().item():
            raise ValueError(f'{name} valid raw variances must be finite')
        variance = F.softplus(valid_raw_variance) + min_variance
        coordinate_loss = 0.5 * (
            variance.log() + (valid_mean - valid_target).square() / variance
        )
    elif kind == 'huber':
        coordinate_loss = F.huber_loss(
            valid_mean, valid_target, reduction='none', delta=0.5,
        )
    else:
        coordinate_loss = (valid_mean - valid_target).square()

    if time_decay:
        horizon = torch.arange(target.shape[2], device=target.device, dtype=torch.float32)
        weights = torch.exp(-time_decay * horizon)
        frame_weights = weights.view(1, 1, -1).expand(mask.shape)[mask]
        coordinate_loss = coordinate_loss * frame_weights.unsqueeze(-1)
    return coordinate_loss.sum() / valid_target.numel()


def trajectory_loss(
    output: Mapping[str, Tensor],
    batch: Mapping[str, Tensor],
    kind: str = 'gnll',
    auxiliary_weight: float = 0.8,
    time_decay: float = 0.0,
    min_variance: float = 1e-3,
) -> Tensor:
    """Return primary loss plus ``auxiliary_weight`` times auxiliary loss.

    Primary means, raw variances and targets have shape ``[B, P, H, 2]``;
    auxiliary tensors have shape ``[B, P, H, 4]``. Boolean masks select whole
    frames. ``auxiliary_mask`` defaults to ``target_mask`` but otherwise acts
    independently. Each active head is normalized by its own valid coordinate
    count. Empty active masks and nonfinite valid targets/predictions raise
    ``ValueError``; masked padding may contain NaNs. An auxiliary weight of zero
    disables that head entirely, so its tensors need not be supplied.

    ``gnll`` is Gaussian negative log likelihood without the constant
    ``0.5 * log(2*pi)``: ``0.5 * (log(variance) + error**2 / variance)``.
    Variance is ``softplus(raw_variance.float()) + min_variance``; all loss
    arithmetic uses float32. ``huber`` uses delta 0.5; ``mse`` is squared error.
    Huber and MSE do not require variance outputs.

    Optional time weights are ``exp(-time_decay * t)``, starting at ``t=0``.
    They multiply coordinate losses exactly once in the numerator. The
    denominator remains the unweighted valid coordinate count, so positive
    decay deliberately biases the loss toward early frames and reduces its
    scale; this is not a mean normalized by the sum of weights.
    """
    if kind not in ('gnll', 'huber', 'mse'):
        raise ValueError(f'unknown trajectory loss kind: {kind!r}')
    if not math.isfinite(auxiliary_weight) or auxiliary_weight < 0:
        raise ValueError('auxiliary_weight must be finite and nonnegative')
    if not math.isfinite(time_decay) or time_decay < 0:
        raise ValueError('time_decay must be finite and nonnegative')
    if not math.isfinite(min_variance) or min_variance <= 0:
        raise ValueError('min_variance must be finite and positive')

    primary = _masked_loss(
        output['mean'], batch['target'], batch['target_mask'],
        output['raw_variance'] if kind == 'gnll' else None,
        kind, time_decay, min_variance, 2, 'primary',
    )
    if auxiliary_weight == 0:
        return primary

    if batch['auxiliary_target'].shape[:3] != batch['target'].shape[:3]:
        raise ValueError('primary and auxiliary targets must share [B, P, H]')
    auxiliary = _masked_loss(
        output['auxiliary_mean'], batch['auxiliary_target'],
        batch.get('auxiliary_mask', batch['target_mask']),
        output['auxiliary_raw_variance'] if kind == 'gnll' else None,
        kind, time_decay, min_variance, 4, 'auxiliary',
    )
    return primary + auxiliary_weight * auxiliary
