"""Two small residual mean heads after the champion's shared player attention.

Both arms use the complete champion, including its observed role features, and
the same two bottleneck MLPs. Each MLP predicts a different x/y correction at
each forecast frame in the champion's normalized displacement units. In role
mode, Defensive Coverage uses the first head and Targeted Receiver the second.
Shared mode averages both heads with fixed equal weights and receives no role
in its routing rule. Other requested roles use the shared average in both modes.
Only requested means change. Zero output projections recover the champion at
initialization. The public training objective is its physical temporal Huber.

The adapter LayerNorm operates over features of one player at a time. The
champion retains its original BatchNorm behavior, including dependence on the
source's finite padding during training. Padded input gradients are detached.
"""

import torch
from torch import nn

from nfl_champion import ChampionModel
from nfl_champion_context import ChampionObservationEncoder
from nfl_exploration_common import request_mask
from nfl_leading_objectives import leading_objective


class RoleDecompositionModel(nn.Module):
    def __init__(self, hidden_dim=256, horizon=48, *, mode='role', adapter_dim=16,
                 feature_multiplier=64, decoder_dim=32, layers=3, heads=8, dropout=.05):
        super().__init__()
        if mode not in ('role', 'shared'):
            raise ValueError('mode must be role or shared')
        if type(adapter_dim) is not int or adapter_dim < 1:
            raise ValueError('adapter_dim must be a positive integer')
        self.horizon, self.mode = horizon, mode
        self.backbone = ChampionModel(hidden_dim=hidden_dim, horizon=horizon, feature_multiplier=feature_multiplier,
                                     decoder_dim=decoder_dim, layers=layers, heads=heads, dropout=dropout)
        self.adapter_norm = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.adapters = nn.ModuleDict()
        # Keep the external CPU RNG (including the first training dropout draw)
        # where a bare champion leaves it. The two first projections are distinct.
        with torch.random.fork_rng(devices=[]):
            for name in ('defender', 'receiver'):
                head = nn.Sequential(nn.Linear(hidden_dim, adapter_dim), nn.SiLU(), nn.Linear(adapter_dim, 2 * horizon))
                nn.init.zeros_(head[-1].weight)
                nn.init.zeros_(head[-1].bias)
                self.adapters[name] = head

    def forward(self, batch):
        dynamic, static = batch['dynamic'], batch['static']
        active, history = batch['player_mask'], batch['history_mask']
        if dynamic.ndim != 4 or dynamic.shape[2:] != (20, 10):
            raise ValueError('Expected dynamic features [B,P,20,10]')
        b, p = dynamic.shape[:2]
        if (static.shape != (b, p, 12) or active.shape != (b, p) or history.shape != (b, 20)
                or active.dtype != torch.bool or history.dtype != torch.bool):
            raise ValueError('Inconsistent champion features or observation masks')
        requested = request_mask(batch, self.horizon)
        observed = active[..., None] & history[:, None]
        base = self.backbone
        dynamic = ChampionObservationEncoder._source_padding(dynamic, observed)
        static = ChampionObservationEncoder._source_padding(static, active)

        # Expose the post-attention state in one pass through the original
        # champion modules. No role-specific operation precedes player attention.
        temporal = base.sequence_stem(dynamic.permute(0, 1, 3, 2).reshape(b * p, 10, 20))
        fixed = base.feature_stem(static.reshape(b * p, 12, 1))
        merged = base.merge_layer(torch.cat((temporal[..., -1:], fixed), 1))
        context = base.encoder(merged.reshape(b, p, base.hidden_dim).contiguous(), key_padding_mask=~active)
        decoded = base.pred_sequence_layer(context.reshape(b * p, base.hidden_dim, 1))
        heads = base.head(decoded.reshape(b * p, base.decoder_dim, self.horizon))
        names = ('mean', 'raw_variance', 'auxiliary_mean', 'auxiliary_raw_variance')
        output = {name: tensor.reshape(b, p, -1, self.horizon).permute(0, 1, 3, 2).contiguous()
                  for name, tensor in zip(names, heads)}

        features = self.adapter_norm(context.masked_fill(~active[..., None], 0.))
        defender = self.adapters['defender'](features).reshape(b, p, self.horizon, 2)
        receiver = self.adapters['receiver'](features).reshape_as(defender)
        correction = .5 * (defender + receiver)
        if self.mode == 'role':
            is_defender, is_receiver = static[..., 0] == 1, static[..., 1] == 1
            if (is_defender & is_receiver & active).any():
                raise ValueError('Ambiguous defender and receiver role')
            correction = torch.where(is_defender[..., None, None], defender, correction)
            correction = torch.where(is_receiver[..., None, None], receiver, correction)
        output['mean'] = torch.where(requested[..., None], output['mean'] + correction, output['mean'])
        return output

    def training_objective(self, batch, generator=None):
        requested = request_mask(batch, self.horizon)
        mask = batch['target_mask']
        if (mask.dtype != torch.bool or mask.shape != requested.shape or mask.device != requested.device
                or (mask & ~requested).any()):
            raise ValueError('Label mask must be a subset of forecast requests')
        return leading_objective(self(batch), batch, kind='temporal_huber', delta_yards=.5, time_decay=.03)
