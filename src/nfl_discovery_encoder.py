"""History-encoder discovery while retaining champion player/forecast heads.

Three hypotheses: interaction before temporal compression, separate short/long
history routes, and attention over several compressed temporal tokens. No gain
or novelty is established by this implementation. All inputs are observed.
"""
import math

import torch
from torch import nn

from nfl_champion import ChampionModel
from nfl_exploration_common import observation_inputs, validate_observations, request_mask
from nfl_leading_objectives import leading_objective


class DiscoveryEncoderModel(nn.Module):
    def __init__(self, hidden_dim=256, horizon=48, direction='early_interaction',
                 feature_multiplier=64, decoder_dim=32, layers=3, heads=8,
                 dropout=.05, history_width=64, objective='temporal_huber',
                 recent_frames=5):
        super().__init__()
        if direction not in ('early_interaction', 'dual_timescale', 'multi_token'):
            raise ValueError('Unknown historical encoder direction')
        if history_width < 1 or not 1 <= recent_frames <= 20:
            raise ValueError('Positive history width and recent_frames in1..20 required')
        if objective not in ('temporal_huber', 'gaussian', 'physical_mse'):
            raise ValueError('Unknown encoder objective')
        self.direction, self.horizon = direction, horizon
        self.hidden_dim, self.objective = hidden_dim, objective
        self.recent_frames = recent_frames
        self.backbone = ChampionModel(hidden_dim=hidden_dim, horizon=horizon,
                                     feature_multiplier=feature_multiplier,
                                     decoder_dim=decoder_dim, layers=layers,
                                     heads=heads, dropout=dropout)
        if direction == 'early_interaction':
            self.frame_projection = nn.Linear(10, history_width)
            self.query = nn.Linear(history_width, history_width, bias=False)
            self.key = nn.Linear(history_width, history_width, bias=False)
            self.value = nn.Linear(history_width, history_width, bias=False)
            self.pair_score = nn.Sequential(nn.Linear(5, history_width), nn.SiLU(),
                                            nn.Linear(history_width, 1))
            self.to_features = nn.Linear(history_width, 10, bias=False)
            self.history_gate = nn.Parameter(torch.tensor(-2.))
        elif direction == 'dual_timescale':
            self.recent = nn.Sequential(nn.Conv1d(10, history_width, 3, padding=1),
                                         nn.SiLU(), nn.Conv1d(history_width, hidden_dim, 3, padding=1))
            self.history_gate = nn.Linear(2 * hidden_dim, hidden_dim)
            nn.init.constant_(self.history_gate.bias, -2.)
        else:
            self.token_projection = nn.Linear(10 * feature_multiplier, hidden_dim)
            self.token_attention = nn.MultiheadAttention(hidden_dim, heads, dropout=0,
                                                         batch_first=True)
            self.token_norm = nn.LayerNorm(hidden_dim)
            self.history_gate = nn.Linear(2 * hidden_dim, hidden_dim)
            nn.init.constant_(self.history_gate.bias, -2.)

    def _early(self, clean, observed):
        # Each frame attends only to players observed at that same past instant.
        x = clean['dynamic'].permute(0, 2, 1, 3)
        pos = clean['positions'].permute(0, 2, 1, 3)
        vel = clean['velocities'].permute(0, 2, 1, 3)
        valid = observed.permute(0, 2, 1)
        z = self.frame_projection(x)
        delta = (pos[:, :, None] - pos[:, :, :, None]) / 25.
        dv = (vel[:, :, None] - vel[:, :, :, None]) / 10.
        pair = torch.cat((delta, dv, delta.square().sum(-1, keepdim=True)), -1)
        with torch.autocast(device_type=z.device.type, enabled=False):
            scores = self.query(z.float()) @ self.key(z.float()).transpose(-1, -2) / math.sqrt(z.shape[-1])
            scores = scores + self.pair_score(pair.float()).squeeze(-1)
        eligible = valid[..., :, None] & valid[..., None, :]
        safe = scores.masked_fill(~eligible, -torch.inf)
        safe = torch.where(eligible.any(-1, keepdim=True), safe, 0.)
        weights = safe.softmax(-1).masked_fill(~eligible, 0.)
        update = self.to_features(weights @ self.value(z))
        x = x + self.history_gate.sigmoid() * update
        return x.permute(0, 2, 1, 3).masked_fill(~observed[..., None], 0.)

    def forward(self, batch):
        data = observation_inputs(batch)
        clean, active, observed = validate_observations(data)
        if not active.any(1).all():
            raise ValueError('Every play requires observed players')
        b, p = active.shape
        base = self.backbone
        # Preserve source finite padding seen by its BatchNorm, while gradients
        # through padded observations remain detached. Added routes use masks.
        source_dynamic = torch.where(observed[..., None], data['dynamic'],
                                     data['dynamic'].masked_fill(~torch.isfinite(data['dynamic']), 0.).detach())
        source_static = torch.where(active[..., None], data['static'],
                                    data['static'].masked_fill(~torch.isfinite(data['static']), 0.).detach())
        if self.direction == 'early_interaction':
            updated = self._early(clean, observed)
            dynamic = torch.where(observed[..., None], updated, source_dynamic)
        else:
            dynamic = source_dynamic
        tokens = base.sequence_stem(dynamic.permute(0, 1, 3, 2).reshape(b * p, 10, 20))
        static = base.feature_stem(source_static.reshape(b * p, 12, 1))
        merged = base.merge_layer(torch.cat((tokens[..., -1:], static), 1))
        state = merged.squeeze(-1)
        source_state = state
        if self.direction == 'dual_timescale':
            recent = dynamic[:, :, -self.recent_frames:]
            observed_recent = observed[:, :, -self.recent_frames:]
            route = self.recent(recent.permute(0, 1, 3, 2).reshape(b * p, 10, self.recent_frames))
            mask = observed_recent.reshape(b * p, self.recent_frames)
            route = (route * mask[:, None]).sum(-1) / mask.sum(-1, keepdim=True).clamp_min(1)
            route = route.masked_fill(~mask.any(-1, keepdim=True), 0.)
            state = state + self.history_gate(torch.cat((state, route), -1)).sigmoid() * route
        elif self.direction == 'multi_token':
            token = self.token_projection(tokens.transpose(1, 2))
            # Source stem's six outputs align with input endpoints14..19.
            time = torch.arange(token.shape[1], device=token.device, dtype=token.dtype)
            frequency = torch.exp(torch.arange(0, self.hidden_dim, 2, device=token.device,
                                               dtype=token.dtype) * (-math.log(10000.) / self.hidden_dim))
            phase = time[:, None] * frequency[None]
            encoding = torch.zeros_like(token[0])
            encoding[:, 0::2] = phase.sin()
            encoding[:, 1::2] = phase[:, :encoding[:, 1::2].shape[-1]].cos()
            token = token + encoding[None]
            valid = observed[:, :, -token.shape[1]:].reshape(b * p, -1)
            safe = valid.clone()
            safe[:, -1] |= ~safe.any(-1)
            pooled, _ = self.token_attention(state[:, None], token, token,
                                             key_padding_mask=~safe, need_weights=False)
            pooled = pooled[:, 0].masked_fill(~valid.any(-1, keepdim=True), 0.)
            state = state + self.history_gate(torch.cat((state, pooled), -1)).sigmoid() * self.token_norm(pooled)
        state = torch.where(active.reshape(b * p, 1), state, source_state)
        state = state.reshape(b, p, self.hidden_dim)
        state = base.encoder(state, key_padding_mask=~active)
        decoded = base.pred_sequence_layer(state.reshape(b * p, self.hidden_dim, 1))
        heads = base.head(decoded.reshape(b * p, base.decoder_dim, self.horizon))
        return {name: value.reshape(b, p, -1, self.horizon).permute(0, 1, 3, 2).contiguous()
                for name, value in zip(('mean', 'raw_variance', 'auxiliary_mean', 'auxiliary_raw_variance'), heads)}

    def training_objective(self, batch, generator=None):
        expected = request_mask(observation_inputs(batch), self.horizon)
        if batch['target_mask'].dtype != torch.bool or not torch.equal(batch['target_mask'], expected):
            raise ValueError('Training labels must exactly match forecast request')
        return leading_objective(self(observation_inputs(batch)), batch, kind=self.objective,
                                  delta_yards=.5, time_decay=.03)
