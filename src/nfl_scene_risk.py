"""Robustify coherent and player-relative errors independently, using one forecast."""
import torch

from nfl_exploration_common import request_mask
from nfl_role_decomposition import RoleDecompositionModel
from nfl_robust_losses import _physical_inputs, _reduce


def scene_huber(mean, target, valid, center, scale):
    """Compute temporal Huber on two orthogonal components of physical errors.

    The scene mean uses only the supervised players in that play and frame. A
    game's coordinates or prediction targets never enter another game's loss.
    """
    pred, truth = _physical_inputs(mean, target, valid, center, scale)
    error = pred - truth
    count = valid.sum(dim=1, keepdim=True).clamp_min(1)
    common = error.sum(dim=1, keepdim=True) / count[..., None]

    def penalty(x):
        absolute = x.abs(); quadratic = absolute.clamp_max(.5)
        return .5*quadratic.square() + .5*(absolute-quadratic)

    # Replicating the common penalty on each valid row gives n * Huber(m).
    losses = penalty(common) + penalty(error-common)
    reduced = _reduce(losses, valid, .03)
    if not torch.isfinite(reduced):
        raise FloatingPointError('Nonfinite scene-relative risk')
    return reduced


class SceneRiskModel(RoleDecompositionModel):
    """The same role-specialized model for both loss functions, without extra state."""
    def __init__(self, hidden_dim=256, *, risk='split', **options):
        if risk not in ('ordinary', 'split') or 'mode' in options:
            raise ValueError('Use the fixed role architecture and ordinary or split risk')
        super().__init__(hidden_dim=hidden_dim, mode='role', **options)
        self.risk = risk

    def training_objective(self, batch, generator=None):
        if self.risk == 'ordinary':
            return super().training_objective(batch, generator=generator)
        mask = batch['target_mask']; req = request_mask(batch, self.horizon)
        if mask.shape != req.shape or mask.dtype != torch.bool or (mask & ~req).any():
            raise ValueError('Supervision must be a subset of the requested player-frames')
        out = self(batch)
        loss = scene_huber(out['mean'].float(), batch['target'].float(), mask, batch['target_mean'], batch['target_std'])
        return {'loss': loss, 'position_loss': loss}
