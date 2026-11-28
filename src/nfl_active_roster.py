"""Gaussian champion with convolutional BatchNorm over observed player rows."""
import torch

from nfl_champion import ChampionModel
from nfl_losses import _masked_loss


class ActiveRosterChampion(ChampionModel):
    def __init__(self, *, layout='packed', **kwargs):
        if layout not in ('packed', 'padded'):
            raise ValueError('layout must be packed or padded')
        super().__init__(**kwargs)
        self.layout = layout

    def forward(self, batch):
        if self.layout == 'padded':
            return super().forward(batch)
        dynamic, static, mask = (batch[name] for name in ('dynamic', 'static', 'player_mask'))
        if dynamic.ndim != 4 or dynamic.shape[2:] != (20, self.dynamic_dim):
            raise ValueError('Invalid champion dynamic observation shape')
        plays, players = dynamic.shape[:2]
        if static.shape != (plays, players, 12) or mask.shape != (plays, players):
            raise ValueError('Static observations and player mask must match the dynamic roster')
        if mask.dtype != torch.bool:
            raise TypeError('player_mask must have boolean dtype')
        if plays == 0 or players == 0 or not mask.any(dim=1).all():
            raise ValueError('Each play must have an observed player')
        active = mask.flatten().nonzero().flatten()
        if self.training and active.numel() < 2:
            raise ValueError('Training BatchNorm requires at least two real player rows in the batch')
        dynamic = dynamic.flatten(0, 1).index_select(0, active).transpose(1, 2)
        static = static.flatten(0, 1).index_select(0, active).unsqueeze(-1)
        history = self.sequence_stem(dynamic)[:, :, -1:]
        merged = self.merge_layer(torch.cat((history, self.feature_stem(static)), dim=1)).squeeze(-1)
        grid = merged.new_zeros(plays * players, self.hidden_dim).index_copy_(0, active, merged)
        context = self.encoder(grid.view(plays, players, self.hidden_dim), key_padding_mask=~mask)
        real_context = context.flatten(0, 1).index_select(0, active).unsqueeze(-1)
        projected = self.pred_sequence_layer(real_context).reshape(-1, self.decoder_dim, self.horizon)
        names = ('mean', 'raw_variance', 'auxiliary_mean', 'auxiliary_raw_variance')
        results = {}
        for name, output in zip(names, self.head(projected), strict=True):
            values = output.transpose(1, 2)
            restored = values.new_zeros(plays * players, self.horizon, values.size(2))
            results[name] = restored.index_copy_(0, active, values).view(plays, players, self.horizon, -1)
        return results

    def training_objective(self, batch, generator=None):
        output = self({key: batch[key] for key in ('dynamic', 'static', 'player_mask')})
        mask = batch['target_mask']
        position = _masked_loss(output['mean'], batch['target'], mask, output['raw_variance'],
                                'gnll', 0., .001, 2, 'primary')
        motion = _masked_loss(output['auxiliary_mean'], batch['auxiliary_target'], batch.get('auxiliary_mask', mask),
                              output['auxiliary_raw_variance'], 'gnll', 0., .001, 4, 'auxiliary')
        return dict(loss=.2 * (position + 4. * motion), position_loss=position.detach(), motion_loss=motion.detach())
