"""Forecast a player's motion first and condition its trajectory on the pass goal."""
from copy import deepcopy

import torch
from torch import nn

from nfl_champion import ChampionModel, _SequenceStem, _PlayerAttentionLayer
from nfl_exploration_common import request_mask
from nfl_robust_losses import temporal_huber_loss


class PositionDecoder(nn.Module):
    def __init__(self, projection, blocks, readout, channels, horizon):
        super().__init__()
        self.projection, self.blocks, self.readout = projection, blocks, readout
        self.channels, self.horizon = channels, horizon
        nn.init.zeros_(self.readout[0].weight)
        nn.init.zeros_(self.readout[0].bias)

    def forward(self, context):
        batch, players, width = context.shape
        x = self.projection(context.reshape(-1, width, 1)).reshape(-1, self.channels, self.horizon)
        return self.readout(self.blocks(x)).transpose(1, 2).reshape(batch, players, self.horizon, 2)


class MotionGoalModel(nn.Module):
    def __init__(self, hidden_dim=256, *, form='residual', horizon=48, feature_multiplier=64,
                 decoder_dim=32, layers=3, heads=8, dropout=.05):
        super().__init__()
        if form not in ('residual','direct'):
            raise ValueError('form must be residual or direct')
        self.form, self.horizon = form, horizon
        base = ChampionModel(dynamic_dim=6, horizon=horizon, hidden_dim=hidden_dim,
                             feature_multiplier=feature_multiplier, decoder_dim=decoder_dim,
                             layers=layers, heads=heads, dropout=dropout)
        self.motion_history, self.motion_static = base.sequence_stem, base.feature_stem
        self.motion_merge, self.motion_attention = base.merge_layer, base.encoder
        self.prior = PositionDecoder(base.pred_sequence_layer, base.head.model, base.head.head_mu, decoder_dim, horizon)
        self.goal_history = _SequenceStem(4, feature_multiplier)
        self.goal_static = nn.Sequential(nn.Linear(3, feature_multiplier), nn.SiLU())
        self.fuse = nn.Sequential(nn.Linear(hidden_dim+5*feature_multiplier, hidden_dim),
                                  nn.LayerNorm(hidden_dim), nn.SiLU())
        self.goal_attention = _PlayerAttentionLayer(hidden_dim, heads, dropout)
        # Identical tensor shapes, initialization and work in both experimental arms.
        self.goal = deepcopy(self.prior)

    def components(self, batch):
        dynamic, static = batch['dynamic'], batch['static']
        active, history = batch['player_mask'], batch['history_mask']
        if dynamic.ndim != 4 or dynamic.shape[2:] != (20,10):
            raise ValueError('Expected ten source dynamic features per input time')
        b,p = dynamic.shape[:2]
        if (active.shape != (b,p) or history.shape != (b,20) or static.shape != (b,p,12)
                or active.dtype != torch.bool or history.dtype != torch.bool or not active.any(1).all()):
            raise ValueError('Invalid observation layout')
        dynamic = dynamic.masked_fill(~(active[:,:,None] & history[:,None,:])[...,None], 0.)
        static = static.masked_fill(~active[...,None], 0.)
        if not torch.isfinite(dynamic).all() or not torch.isfinite(static).all():
            raise ValueError('Nonfinite observed feature')
        d = dynamic[..., [0,1,2,3,8,9]].permute(0,1,3,2).reshape(b*p,6,20)
        # Combine both offensive runner labels and withhold the ball coordinates.
        s = torch.cat((static[...,:1], static[...,1:2]+static[...,3:4], static[...,2:3],
                       torch.zeros_like(static[...,3:4]), static[...,4:8],
                       torch.zeros_like(static[...,8:10]), static[...,10:]), -1)
        z = torch.cat((self.motion_history(d)[...,-1:], self.motion_static(s.reshape(-1,12,1))), 1)
        ctx = self.motion_attention(self.motion_merge(z).reshape(b,p,-1).contiguous(), key_padding_mask=~active)
        prior = self.prior(ctx)
        goal = dynamic[...,4:8].permute(0,1,3,2).reshape(b*p,4,20)
        goal_history = self.goal_history(goal)[...,-1].reshape(b,p,-1)
        goal_static = self.goal_static(torch.cat((static[...,1:2], static[...,8:10]),-1))
        context = self.fuse(torch.cat((ctx, goal_history, goal_static), -1))
        corr = self.goal(self.goal_attention(context,key_padding_mask=~active))
        return prior, corr

    def forward(self, batch):
        prior, cond = self.components(batch)
        return {'mean': cond + prior.detach() if self.form=='residual' else cond, 'motion_mean': prior}

    def training_objective(self, batch, generator=None):
        mask = batch['target_mask']
        if not torch.equal(request_mask(batch, self.horizon),mask) or mask.dtype != torch.bool:
            raise ValueError('Supervised and requested frames must agree')
        pred = self(batch)
        args = (batch['target'].float(), mask, batch['target_mean'], batch['target_std'])
        def score(x): return temporal_huber_loss(x.float(),*args,delta_yards=.5,time_decay=.03)
        pos, motion = score(pred['mean']), score(pred['motion_mean'])
        return {'loss': .75*pos + .25*motion, 'position_loss':pos, 'motion_loss':motion}
