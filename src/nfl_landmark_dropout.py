"""Drop explicit relative landmarks during training; preserve the native Gaussian at release."""
import torch

from nfl_champion import ChampionModel
from nfl_losses import _masked_loss


def hide_relative_history(dynamic, hidden):
    """Zero standardized ball and receiver displacement channels for entire selected plays."""
    if dynamic.ndim != 4 or dynamic.size(-1) != 10 or hidden.shape != (dynamic.size(0),) or hidden.dtype != torch.bool or hidden.device != dynamic.device:
        raise ValueError('Expected [B,P,T,10] features and one bool per play on the same device')
    part = dynamic[..., 4:8].masked_fill(hidden[:, None, None, None], 0.)
    return torch.cat((dynamic[..., :4], part, dynamic[..., 8:]), dim=-1)


class LandmarkDropoutModel(ChampionModel):
    def __init__(self, *, landmarks='intermittent', **kwargs):
        super().__init__(**kwargs)
        if landmarks not in ('intermittent', 'continuous'):
            raise ValueError('Unknown relative landmark policy')
        self.landmarks = landmarks

    def training_objective(self, batch, generator=None):
        if not self.training or generator is None or generator.device.type != 'cpu':
            raise ValueError('Training requires a dedicated seeded CPU mask generator')
        dyn = batch['dynamic']; selected = (torch.rand(dyn.size(0), generator=generator, device='cpu') < .5).to(dyn.device)
        hidden = selected if self.landmarks == 'intermittent' else torch.zeros_like(selected)
        out = self(dict(dynamic=hide_relative_history(dyn, hidden), static=batch['static'], player_mask=batch['player_mask']))
        mask = batch['target_mask']
        position = _masked_loss(out['mean'], batch['target'], mask, out['raw_variance'], 'gnll', 0., .001, 2, 'primary')
        motion = _masked_loss(out['auxiliary_mean'], batch['auxiliary_target'], batch.get('auxiliary_mask', mask), out['auxiliary_raw_variance'], 'gnll', 0., .001, 4, 'auxiliary')
        return dict(loss=.2*(position+4.*motion), position_loss=position.detach(), motion_loss=motion.detach(), hidden_play_fraction=hidden.float().mean())
