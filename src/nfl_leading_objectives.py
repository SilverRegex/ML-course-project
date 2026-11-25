"""Explicit objectives for shared and source-inspired leading-method studies.

Gaussian retains the completed common architecture comparison unchanged.
Temporal Huber restores physical yard displacement before applying a single
time weight; the second-place pasted snippet weights time twice, so this is an
intentional corrected reconstruction, not its author's verified implementation.
"""

from collections.abc import Mapping
import math

import torch
from torch import Tensor

from nfl_losses import trajectory_loss
from nfl_robust_losses import temporal_huber_loss


def leading_objective(output: Mapping[str, Tensor], batch: Mapping[str, Tensor], *,
                      kind: str = 'gaussian', delta_yards: float = 0.5,
                      time_decay: float = 0.03) -> dict[str, Tensor]:
    """Return scalar loss and named components with explicit independent masks.

No future supervision enters model.forward. Gaussian uses standardized source
targets and a 0.2/0.8 position/motion ratio. Huber uses position only, physical
yards, and the unweighted valid-coordinate denominator. Dual supervision adds
third-place-inspired input pairs, endpoints and dense correspondences with
weights 1, 0.1, 0.1 to the physical position term. Its heads and mask contracts
are owned by nfl_dual_auxiliary; historical-data pretraining is not implied.
"""
    if kind not in ('gaussian', 'temporal_huber', 'physical_mse', 'dual_auxiliary'):
        raise ValueError(f'Unknown leading objective: {kind}')
    if not math.isfinite(delta_yards) or delta_yards <= 0:
        raise ValueError('delta_yards must be finite and positive')
    if not math.isfinite(time_decay) or time_decay < 0:
        raise ValueError('time_decay must be finite and nonnegative')
    if kind == 'gaussian':
        return {'loss': 0.2 * trajectory_loss(output, batch, auxiliary_weight=4.0)}
    if kind == 'physical_mse':
        mask = batch['target_mask']
        prediction, target = output['mean'], batch['target']
        if (target.ndim != 4 or target.shape[-1] != 2 or mask.dtype != torch.bool
                or mask.shape != target.shape[:-1] or prediction.shape != target.shape or not mask.any()
                or mask.device != target.device or prediction.device != target.device):
            raise ValueError('Physical MSE requires matching predictions/targets and nonempty valid masks')
        scale = batch['target_std']
        if (scale.shape != (2,) or scale.device != target.device or not scale.is_floating_point()
                or not torch.isfinite(scale).all() or (scale <= 0).any() or scale.requires_grad):
            raise ValueError('Physical MSE requires fixed positive coordinate scales')
        # Select before arithmetic, so padded NaNs never enter loss/autograd.
        error = (prediction[mask].float() - target[mask].float()) * batch['target_std'].float()
        if not torch.isfinite(error).all():
            raise FloatingPointError('Nonfinite valid physical error')
        position = error.square().mean()
        if not torch.isfinite(position):
            raise FloatingPointError('Physical MSE overflow')
        return {'loss': position, 'position_loss': position}
    # Autocast heads may be float16, while source targets remain float32.
    position = temporal_huber_loss(
        output['mean'].float(), batch['target'].float(), batch['target_mask'],
        batch['target_mean'], batch['target_std'], delta_yards=delta_yards,
        time_decay=time_decay,
    )
    if kind == 'temporal_huber':
        return {'loss': position, 'position_loss': position}
    from nfl_dual_auxiliary import extra_loss
    auxiliary = extra_loss(output, batch, delta_yards=delta_yards)
    if not isinstance(auxiliary, Mapping) or 'loss' not in auxiliary:
        raise ValueError('Dual auxiliary objective must return named scalar components')
    return {'loss': position + auxiliary['loss'], 'position_loss': position,
            **{key: value for key, value in auxiliary.items() if key != 'loss'}}
