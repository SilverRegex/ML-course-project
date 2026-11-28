"""Score Gaussian errors in the player's motion frame; keep point forecasts in field axes."""
import torch
from torch.nn import functional as F

from nfl_champion import ChampionModel
from nfl_losses import _masked_loss


def release_direction(velocity, active):
    """Motion direction at the actual augmented origin, with a slow-player field fallback."""
    if (velocity.shape != (*active.shape, 20, 2) or active.dtype != torch.bool
            or velocity.device != active.device or not velocity.is_floating_point()):
        raise ValueError('Expected aligned player mask and observed field velocities')
    v = velocity[:, :, -1].float().masked_fill(~active[..., None], 0.)
    if not torch.isfinite(v).all():
        raise ValueError('Nonfinite observed release velocity')
    speed = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    identity = v.new_tensor([1., 0.])
    return torch.where(speed >= 1., v / speed.clamp_min(1.), identity)


def directional_nll(mean, target, raw, mask, direction, scale):
    """Mean NLL per coordinate, excluding constants shared with field-axis training."""
    if (mean.ndim != 4 or mean.shape != raw.shape or mean.shape != target.shape
            or mean.shape[:-1] != mask.shape or mask.dtype != torch.bool
            or mean.shape[-1] not in (2, 4) or direction.shape != (*mask.shape[:2], 2)
            or not mask.any()):
        raise ValueError('Expected nonempty valid player-frames and aligned paired coordinates')
    if (scale.shape != (mean.shape[-1],) or scale.requires_grad or not scale.is_floating_point()
            or not torch.isfinite(scale).all() or (scale <= 0.).any()):
        raise ValueError('Expected positive fixed training scales for each output')
    # Index before any subtraction or rotation, so even NaN padding has zero gradient.
    error = ((mean[mask].float() - target[mask].float()) * scale).reshape(-1, mean.shape[-1] // 2, 2)
    c, s = direction.unsqueeze(2).expand(*mask.shape, 2)[mask].unbind(-1)
    x, y = error.unbind(-1)
    along = c[:, None] * x + s[:, None] * y
    across = -s[:, None] * x + c[:, None] * y
    residual = torch.stack((along, across), dim=-1).flatten(1) / scale
    var = F.softplus(raw[mask].float()) + .001
    loss = .5 * (var.log() + residual.square() / var).mean()
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite motion-frame Gaussian loss')
    return loss


class MotionFrameModel(ChampionModel):
    def __init__(self, *, axes, **kwargs):
        super().__init__(**kwargs)
        if axes not in ('motion', 'field'):
            raise ValueError('Expected motion or field axes')
        self.axes = axes

    def forward(self, batch):
        # No labels or future motion; variance logits describe the configured scoring
        # axes, not the marginal x/y variances of the rotated Gaussian.
        out = super().forward(batch)
        return dict(mean=out['mean'], auxiliary_mean=out['auxiliary_mean'],
                    axis_raw_variance=out['raw_variance'],
                    axis_auxiliary_raw_variance=out['auxiliary_raw_variance'])

    def training_objective(self, batch, generator=None):
        out = self(batch)
        mask = batch['target_mask']
        aux_mask = batch.get('auxiliary_mask', mask)
        if self.axes == 'field':
            def score(mu, y, var, valid, scale, name):
                return _masked_loss(mu, y, valid, var, 'gnll', 0., .001, mu.shape[-1], name)
        else:
            direction = release_direction(batch['velocities'], batch['player_mask'])

            def score(mu, y, var, valid, scale, name):
                return directional_nll(mu, y, var, valid, direction, scale)

        position = score(out['mean'], batch['target'], out['axis_raw_variance'], mask,
                         batch['target_std'], 'position')
        motion = score(out['auxiliary_mean'], batch['auxiliary_target'],
                       out['axis_auxiliary_raw_variance'], aux_mask, batch['auxiliary_std'], 'motion')
        return dict(loss=.2 * (position + 4. * motion), position_loss=position.detach(),
                    motion_loss=motion.detach())
