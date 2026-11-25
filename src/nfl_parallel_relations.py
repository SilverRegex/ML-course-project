"""Champion proposals with bounded synchronous future correspondence updates.

This is a local research hypothesis, not trained accuracy evidence. Each update
reads one complete predicted scene, then corrects all trajectories together.
There is no autoregressive horizon loop, teacher forcing or future-label input.
"""

import math
from collections.abc import Mapping

import torch
from torch import Tensor, nn

from nfl_champion import ChampionModel
from nfl_exploration_common import (
    latest_geometry, observation_inputs, request_mask, validate_observations,
)


__all__ = ('ParallelRelationsModel', 'build_parallel_relations_model')
OUTPUT_NAMES = ('mean', 'raw_variance', 'auxiliary_mean', 'auxiliary_raw_variance')


def _relation_features(positions, velocities, orientation, roles, clock):
    """[B,H,P,P+1,23] physical pair channels; last node is stationary ball.

    Clock [B,H,5] is already divided by five seconds. The 18 geometry/role
    channels are relative position/velocity, distance, closing, along/across
    facing, facing alignment, target/node roles (four each), and the ball flag.
    There are no pair copies of hidden player states.
    """
    p = positions.shape[2] - 1
    relative = positions[:, :, None] - positions[:, :, :p, None]
    delta_velocity = velocities[:, :, None] - velocities[:, :, :p, None]
    distance = torch.linalg.vector_norm(relative, dim=-1, keepdim=True)
    unit = relative / distance.clamp_min(1e-6)
    closing = -(unit * delta_velocity).sum(-1, keepdim=True)
    facing = orientation[:, :, :p, None]
    along = (relative * facing).sum(-1, keepdim=True)
    across = facing[..., :1] * relative[..., 1:2] - facing[..., 1:2] * relative[..., :1]
    alignment = (facing * orientation[:, :, None]).sum(-1, keepdim=True)
    target_roles = roles[:, None, :p, None].expand(-1, positions.shape[1], -1, p + 1, -1)
    node_roles = roles[:, None, None].expand(-1, positions.shape[1], p, -1, -1)
    ball_flag = positions.new_zeros(1, 1, 1, p + 1, 1)
    ball_flag[..., -1, :] = 1.
    return torch.cat((relative / 25., delta_velocity / 10., distance / 25.,
                      closing / 10., along / 25., across / 25., alignment,
                      target_roles, node_roles,
                      ball_flag.expand(positions.shape[0], positions.shape[1], p, -1, -1),
                      clock[:, :, None, None].expand(-1, -1, p, p + 1, -1)), -1)


class ParallelRelationsModel(nn.Module):
    """Unmodified Champion proposal/head plus one or two Jacobi-style updates.

    ``dynamic`` scores predicted future scenes; ``frozen`` reuses complete
    observed-origin weights at every time/refinement; ``no_player`` masks all
    player edges while preserving predicted target-to-ball and null context;
    ``no_correction`` returns the proposal directly. All retain identical
    parameters/buffers. Every observed player contributes a proposal, regardless
    of which players are requested. Self is excluded from relation pooling.

    Raw variance and both source auxiliary heads are EXACTLY the base heads.
    Only the normalized primary mean changes, via an additive correction in
    yards divided by fixed coordinate scales. Its last projection starts at
    zero, so the full initial output equals the Champion, including padding.
    The correction gate is target/time-dependent; null has an exact zero value.
    """

    def __init__(self, hidden_dim=256, horizon=48, feature_multiplier=64,
                 decoder_dim=32, layers=3, heads=8, dropout=0.05, *,
                 relation_dim=32, score_dim=16, refinements=1,
                 relation_mode='dynamic', gate=True, frame_seconds=0.1):
        super().__init__()
        if type(refinements) is not int or refinements not in (1, 2):
            raise ValueError('refinements must be 1 or 2')
        if relation_mode not in ('dynamic', 'frozen', 'no_player', 'no_correction'):
            raise ValueError('Unknown parallel relation mode')
        for name, value in (('relation_dim', relation_dim), ('score_dim', score_dim)):
            if type(value) is not int or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        if type(gate) is not bool:
            raise ValueError('gate must be boolean')
        if (isinstance(frame_seconds, bool) or not isinstance(frame_seconds, (float, int))
                or not math.isfinite(frame_seconds) or frame_seconds <= 0):
            raise ValueError('frame_seconds must be finite and positive')
        self.hidden_dim, self.horizon = hidden_dim, horizon
        self.relation_dim, self.score_dim = relation_dim, score_dim
        self.refinements, self.relation_mode = refinements, relation_mode
        self.gate, self.frame_seconds = gate, float(frame_seconds)
        # Construct first in precisely ChampionModel initialization order.
        self.backbone = ChampionModel(hidden_dim=hidden_dim, horizon=horizon,
                                      feature_multiplier=feature_multiplier,
                                      decoder_dim=decoder_dim, layers=layers,
                                      heads=heads, dropout=dropout)
        self.ball_encoder = nn.Sequential(nn.Linear(2, hidden_dim), nn.SiLU(),
                                          nn.LayerNorm(hidden_dim))
        self.context_norm = nn.LayerNorm(hidden_dim)
        self.query = nn.Linear(hidden_dim, score_dim, bias=False)
        self.key = nn.Linear(hidden_dim, score_dim, bias=False)
        self.relation_score = nn.Sequential(nn.Linear(23, relation_dim), nn.SiLU(),
                                            nn.Linear(relation_dim, 1))
        self.null_score = nn.Linear(hidden_dim, 1)
        self.node_value = nn.Sequential(nn.Linear(hidden_dim + 4, relation_dim), nn.SiLU())
        self.correction_head = nn.Sequential(nn.Linear(relation_dim, relation_dim, bias=False),
                                             nn.SiLU(), nn.Linear(relation_dim, 2, bias=False))
        nn.init.zeros_(self.correction_head[-1].weight)
        self.target_gate = nn.Linear(hidden_dim + relation_dim + 5, 2)
        nn.init.constant_(self.target_gate.bias, -2.)

    @staticmethod
    def _source_padding(value, valid):
        # Source BatchNorm sees finite padding. Invalid NaNs are cleared and
        # finite masked values retained detached, preserving Champion numerics.
        padding = value.masked_fill(~torch.isfinite(value), 0.).detach()
        return torch.where(valid[..., None], value, padding)

    def _proposal(self, observations, active, observed):
        b, p = active.shape
        backbone = self.backbone
        dynamic = self._source_padding(observations['dynamic'], observed)
        static = self._source_padding(observations['static'], active)
        x = dynamic.permute(0, 1, 3, 2).reshape(b * p, 10, 20)
        x = backbone.sequence_stem(x)[:, :, -1:]
        static_state = backbone.feature_stem(static.reshape(b * p, 12, 1))
        x = backbone.merge_layer(torch.cat((x, static_state), 1))
        context = backbone.encoder(x.reshape(b, p, self.hidden_dim).contiguous(),
                                   key_padding_mask=~active)
        decoded = backbone.pred_sequence_layer(context.reshape(b * p, self.hidden_dim, 1))
        heads = backbone.head(decoded.reshape(b * p, backbone.decoder_dim, self.horizon))
        proposal = {name: value.reshape(b, p, -1, self.horizon).permute(0, 1, 3, 2).contiguous()
                    for name, value in zip(OUTPUT_NAMES, heads)}
        return proposal, context.masked_fill(~active[..., None], 0.)

    def _clock(self, observations):
        lengths = observations['forecast_horizon']
        shift = observations.get('forecast_shift', torch.zeros_like(lengths))
        if (shift.shape != lengths.shape or shift.device != lengths.device
                or shift.dtype not in (torch.int32, torch.int64) or (shift < 0).any()):
            raise ValueError('forecast_shift must be nonnegative integer [B] on the observation device')
        elapsed = torch.arange(1, self.horizon + 1, device=lengths.device,
                               dtype=torch.float32)[None] * self.frame_seconds
        elapsed = elapsed.expand(lengths.shape[0], -1)
        pass_offset = shift.float()[:, None] * self.frame_seconds
        duration = lengths.float()[:, None] * self.frame_seconds
        # Shift is time until the known pass, not extra displacement elapsed.
        return torch.stack((elapsed, elapsed - pass_offset, duration - elapsed,
                            duration.expand_as(elapsed),
                            (duration - pass_offset).expand_as(elapsed)), -1) / 5.

    def _predicted_geometry(self, displacement, geometry, ball):
        b, p, h, _ = displacement.shape
        position = geometry['positions'][:, :, None].float() + displacement
        zero = displacement.new_zeros(b, p, 1, 2)
        # Parallel differences of predicted displacement, no temporal rollout.
        velocity = (displacement - torch.cat((zero, displacement[:, :, :-1]), 2)) / self.frame_seconds
        position = torch.cat((position.permute(0, 2, 1, 3), ball[:, None, None].float().expand(-1, h, -1, -1)), 2)
        velocity = torch.cat((velocity.permute(0, 2, 1, 3),
                              displacement.new_zeros(b, h, 1, 2)), 2)
        facing = torch.cat((geometry['orientation'].float(), ball.new_zeros(b, 1, 2)), 1)
        return position, velocity, facing[:, None].expand(-1, h, -1, -1)

    def _weights(self, context, node_context, features, active):
        # Fixed observed content; only geometry/time scores evolve in dynamic.
        base = self.query(self.context_norm(context)) @ self.key(self.context_norm(node_context)).transpose(1, 2)
        scores = base[:, None] / math.sqrt(self.score_dim) + self.relation_score(features).squeeze(-1)
        p = active.shape[1]
        eligible = active[:, :, None] & torch.cat((active, active.any(1, keepdim=True)), 1)[:, None]
        eligible[:, :, :p] &= ~torch.eye(p, device=active.device, dtype=torch.bool)[None]
        if self.relation_mode == 'no_player':
            eligible[:, :, :p] = False
        null = self.null_score(self.context_norm(context))[:, None].expand(-1, features.shape[1], -1, -1)
        scores = torch.cat((scores, null), -1)
        eligible = torch.cat((eligible, active[..., None]), -1)[:, None]
        safe = scores.masked_fill(~eligible, -torch.inf)
        safe = torch.where(eligible.any(-1, keepdim=True), safe, 0.)
        return safe.softmax(-1).masked_fill(~eligible, 0.)

    def _refine(self, displacement, context, node_context, geometry, ball, roles,
                clock, active, frozen_weights):
        positions, velocities, facing = self._predicted_geometry(displacement, geometry, ball)
        if frozen_weights is None:
            features = _relation_features(positions, velocities, facing, roles, clock)
            weights = self._weights(context, node_context, features, active)
        else:
            weights = frozen_weights.expand(-1, self.horizon, -1, -1)
        normalized = self.context_norm(node_context)[:, None].expand(-1, self.horizon, -1, -1)
        value_input = torch.cat((normalized, (positions - positions.new_tensor([60., 26.65])) / 25.,
                                 velocities / 10.), -1)
        values = self.node_value(value_input)
        values = torch.cat((values, values.new_zeros(values.shape[0], self.horizon, 1, self.relation_dim)), 2)
        pooled = weights @ values
        delta = self.correction_head(pooled)
        if self.gate:
            target = context[:, None].expand(-1, self.horizon, -1, -1)
            times = clock[:, :, None].expand(-1, -1, active.shape[1], -1)
            delta = delta * self.target_gate(torch.cat((target, pooled, times), -1)).sigmoid()
        return delta.permute(0, 2, 1, 3).float().masked_fill(~active[:, :, None, None], 0.)

    def forward(self, batch: Mapping[str, Tensor]) -> dict[str, Tensor]:
        observations = observation_inputs(batch)
        clean, active, observed = validate_observations(observations)
        request_mask(observations, self.horizon)
        clock = self._clock(observations)
        proposal, context = self._proposal(observations, active, observed)
        if self.relation_mode == 'no_correction':
            return proposal
        geometry, ball, _ = latest_geometry(observations)
        b, p = active.shape
        ball_state = self.ball_encoder((ball - ball.new_tensor([60., 26.65])) / 25.)
        node_context = torch.cat((context, ball_state[:, None]), 1)
        roles = torch.cat((clean['static'][..., :4], clean['static'].new_zeros(b, 1, 4)), 1)
        physical = (proposal['mean'].float() * observations['target_std'].float()
                    + observations['target_mean'].float()).masked_fill(~active[:, :, None, None], 0.)
        frozen_weights = None
        if self.relation_mode == 'frozen':
            positions = torch.cat((geometry['positions'], ball[:, None]), 1).float()[:, None]
            velocities = torch.cat((geometry['velocities'], ball.new_zeros(b, 1, 2)), 1).float()[:, None]
            facing = torch.cat((geometry['orientation'], ball.new_zeros(b, 1, 2)), 1).float()[:, None]
            origin_clock = clock[:, :1].clone()
            origin_clock[..., 0] = 0.
            origin_clock[..., 1] -= self.frame_seconds / 5.
            origin_clock[..., 2] += self.frame_seconds / 5.
            features = _relation_features(positions, velocities, facing, roles, origin_clock)
            frozen_weights = self._weights(context, node_context, features, active)
        correction = torch.zeros_like(physical)
        for _ in range(self.refinements):
            # The next complete scene becomes visible only after every player's
            # simultaneous update; time is a tensor dimension, not a loop.
            correction = correction + self._refine(physical + correction, context, node_context,
                                                   geometry, ball, roles, clock, active, frozen_weights)
        return {**proposal, 'mean': proposal['mean'] + correction / observations['target_std'].float()}


def build_parallel_relations_model(**kwargs):
    return ParallelRelationsModel(**kwargs)
