"""Change the clock of the four explicit geometry channels; keep the native Gaussian predictor."""
import torch

from nfl_champion import ChampionModel
from nfl_losses import _masked_loss


class RouteClockModel(ChampionModel):
    def __init__(self, *, clock, **kwargs):
        super().__init__(**kwargs)
        if clock not in ('progress','time'):
            raise ValueError('Unknown route history clock')
        self.clock = clock

    def forward(self, batch):
        dynamic = batch['dynamic']; routes = batch['route_landmarks']
        if routes.shape != (*dynamic.shape[:-1],8) or routes.dtype != dynamic.dtype or routes.device != dynamic.device:
            raise ValueError('Require aligned time and progress landmark histories')
        offset = 4 if self.clock == 'progress' else 0
        x = torch.cat((dynamic[...,:4], routes[...,offset:offset+4], dynamic[...,8:]),-1)
        return super().forward({'dynamic':x, 'static':batch['static'], 'player_mask':batch['player_mask']})

    def training_objective(self, batch, generator=None):
        out = self(batch); mask = batch['target_mask']
        pos = _masked_loss(out['mean'],batch['target'],mask,out['raw_variance'],'gnll',0.,.001,2,'primary')
        motion = _masked_loss(out['auxiliary_mean'],batch['auxiliary_target'],batch.get('auxiliary_mask',mask),out['auxiliary_raw_variance'],'gnll',0.,.001,4,'auxiliary')
        return {'loss':.2*(pos+4.*motion),'position_loss':pos.detach(),'motion_loss':motion.detach()}
