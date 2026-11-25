"""Standalone supervised mean-risk controls for champion-like output mappings.

No model forward, training loop, queue integration or performance claim lives
here. All active losses select valid frames before FP32 arithmetic. Beta-NLL
weights primary Gaussian NLL by detached variance**beta; auxiliary Gaussian
NLL is controlled separately and never receives that beta weight.
"""

import math
from collections.abc import Mapping

import torch
from torch import Tensor
from torch.nn import functional as F


def _number(value, name, *, positive=False, upper=None):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < 0
            or positive and value == 0 or upper is not None and value > upper):
        raise ValueError(f'{name} must be a finite {"positive" if positive else "nonnegative"} number'
                         + (f' <= {upper}' if upper is not None else ''))


def _selected(mean, target, mask, coordinates, name):
    for value in (mean, target, mask):
        if not isinstance(value, Tensor):
            raise ValueError(f'{name} requires tensor predictions, targets and masks')
    if (target.ndim != 4 or target.shape[-1] != coordinates or mean.shape != target.shape
            or not target.is_floating_point() or not mean.is_floating_point()
            or mask.dtype != torch.bool or mask.shape != target.shape[:-1]
            or mean.device != target.device or mask.device != target.device):
        raise ValueError(f'{name} requires floating [B,P,H,{coordinates}] predictions/targets'
                         ' and matching bool [B,P,H] mask on one device')
    if not mask.any().item():
        raise ValueError(f'{name} mask has no valid frames')
    prediction, labels = mean[mask].float(), target[mask].float()
    if not torch.isfinite(prediction).all() or not torch.isfinite(labels).all():
        raise ValueError(f'{name} valid predictions and targets must be finite in FP32')
    return prediction, labels


def _variance(raw, target, mask, floor, name):
    if (not isinstance(raw, Tensor) or raw.shape != target.shape
            or raw.device != target.device or not raw.is_floating_point()):
        raise ValueError(f'{name} raw_variance must match floating targets on their device')
    selected = raw[mask].float()
    if not torch.isfinite(selected).all():
        raise ValueError(f'{name} valid raw variances must be finite in FP32')
    variance = F.softplus(selected) + floor
    if not torch.isfinite(variance).all() or not (variance > 0).all():
        raise FloatingPointError(f'{name} variance overflow or nonpositive FP32 variance')
    return variance


def _reduce(coordinate_loss, mask, time_decay, name):
    if time_decay:
        clock = torch.arange(mask.shape[2], device=mask.device, dtype=torch.float32)
        weights = torch.exp(-time_decay * clock).view(1, 1, -1).expand(mask.shape)[mask]
        coordinate_loss = coordinate_loss * weights[:, None]
    if not torch.isfinite(coordinate_loss).all():
        raise FloatingPointError(f'{name} coordinate loss overflow')
    value = coordinate_loss.sum() / coordinate_loss.numel()
    if not torch.isfinite(value):
        raise FloatingPointError(f'{name} reduction overflow')
    return value


def _gaussian(mean, target, mask, raw, coordinates, *, beta, floor, time_decay, name):
    prediction, labels = _selected(mean, target, mask, coordinates, name)
    variance = _variance(raw, target, mask, floor, name)
    coordinate_loss = 0.5 * (variance.log() + (prediction - labels).square() / variance)
    if beta != 0:
        # Detach the complete weight: the derivative must not include d(v**beta).
        coordinate_loss = variance.detach().pow(beta) * coordinate_loss
    return _reduce(coordinate_loss, mask, time_decay, name)


def _options(primary_weight, auxiliary_weight, min_variance, time_decay):
    _number(primary_weight, 'primary_weight')
    _number(auxiliary_weight, 'auxiliary_weight')
    _number(min_variance, 'min_variance', positive=True)
    _number(time_decay, 'time_decay')
    if primary_weight == 0 and auxiliary_weight == 0:
        raise ValueError('At least one supervised objective weight must be positive')


def _auxiliary(output, batch, primary_shape, *, min_variance, time_decay):
    target = batch['auxiliary_target']
    if not isinstance(target, Tensor) or target.shape[:3] != primary_shape:
        raise ValueError('Primary and auxiliary targets must share [B,P,H]')
    return _gaussian(output['auxiliary_mean'], target,
                     batch.get('auxiliary_mask', batch['target_mask']),
                     output['auxiliary_raw_variance'], 4, beta=0,
                     floor=min_variance, time_decay=time_decay, name='auxiliary')


def _result(primary, auxiliary, primary_weight, auxiliary_weight, *, source_order=False):
    zero = primary.new_zeros(()) if primary is not None else auxiliary.new_zeros(())
    primary = zero if primary is None else primary
    auxiliary = zero if auxiliary is None else auxiliary
    if source_order and primary_weight == 0.2 and auxiliary_weight == 0.8:
        # Retain the actual existing leading Gaussian FP32 reduction order.
        total = 0.2 * (primary + 4.0 * auxiliary)
    else:
        total = primary_weight * primary + auxiliary_weight * auxiliary
    if not torch.isfinite(total):
        raise FloatingPointError('Weighted objective overflow')
    return {'loss': total, 'primary_loss': primary, 'auxiliary_loss': auxiliary}


def beta_nll_objective(output: Mapping[str, Tensor], batch: Mapping[str, Tensor], *,
                       beta=0.0, primary_weight=0.2, auxiliary_weight=0.8,
                       min_variance=0.001, time_decay=0.0) -> dict[str, Tensor]:
    """Detached-variance beta-NLL primary plus independent Gaussian auxiliary.

    Primary: mean( stop_gradient(v**beta) * .5*(log(v)+e**2/v) ),
    v=softplus(raw_variance.float())+min_variance, beta in [0,1].
    Auxiliary remains ordinary four-coordinate source-normalized Gaussian NLL.
    Each term has its own valid-coordinate denominator; auxiliary_mask defaults
    to target_mask. Optional exp(-time_decay*t) multiplies coordinates once,
    without reweighting denominators. Default zero decay targets pooled frames.

    Beta zero skips weight arithmetic: primary matches ordinary GNLL exactly.
    Defaults additionally retain 0.2*(primary+4*auxiliary), bitwise matching the
    existing leading Gaussian recipe. This weighted surrogate is not a new
    normalized likelihood. Beta one removes variance attenuation of the mean
    gradient in source units, not anisotropic physical-yard MSE weighting.
    Zero-weight terms are disabled and their predictions/labels are not read.
    All named components are unweighted; disabled components are scalar zeros.
    """
    _options(primary_weight, auxiliary_weight, min_variance, time_decay)
    _number(beta, 'beta', upper=1)
    primary = None
    if primary_weight:
        primary = _gaussian(output['mean'], batch['target'], batch['target_mask'],
                            output['raw_variance'], 2, beta=beta,
                            floor=min_variance, time_decay=time_decay, name='primary')
    auxiliary = (_auxiliary(output, batch, batch['target_mask'].shape,
                            min_variance=min_variance, time_decay=time_decay)
                 if auxiliary_weight else None)
    return _result(primary, auxiliary, primary_weight, auxiliary_weight, source_order=True)


def physical_mse_objective(output: Mapping[str, Tensor], batch: Mapping[str, Tensor], *,
                           primary_weight=1.0, auxiliary_weight=0.0,
                           min_variance=0.001, time_decay=0.0) -> dict[str, Tensor]:
    """Physical coordinate MSE plus separately weighted Gaussian auxiliary loss.

    Primary is mean(((mean-target)*target_std)**2) in yards squared, without a
    factor 1/2. Fixed positive finite target_std[2] preserves anisotropic source
    scales. The displacement center cancels in the difference; target_mean is
    unused. Primary raw_variance is unused and receives no gradient. Auxiliary
    predictions remain in their own source units and use ordinary Gaussian NLL.
    With zero auxiliary weight, variance and auxiliary outputs are unnecessary.
    Optional time decay and named components follow beta_nll_objective.
    """
    _options(primary_weight, auxiliary_weight, min_variance, time_decay)
    primary = None
    if primary_weight:
        prediction, labels = _selected(output['mean'], batch['target'], batch['target_mask'], 2, 'primary')
        scale = batch['target_std']
        if (not isinstance(scale, Tensor) or scale.shape != (2,)
                or scale.device != prediction.device or not scale.is_floating_point()
                or scale.requires_grad or not torch.isfinite(scale).all() or not (scale > 0).all()):
            raise ValueError('target_std must be fixed finite positive floating [2] on the target device')
        scale = scale.float()
        if not torch.isfinite(scale).all() or not (scale > 0).all():
            raise ValueError('target_std must remain finite and positive in FP32')
        error = (prediction - labels) * scale
        primary = _reduce(error.square(), batch['target_mask'], time_decay, 'physical primary')
    auxiliary = (_auxiliary(output, batch, batch['target_mask'].shape,
                            min_variance=min_variance, time_decay=time_decay)
                 if auxiliary_weight else None)
    return _result(primary, auxiliary, primary_weight, auxiliary_weight)
