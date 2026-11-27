"""Three observation-only relation hypotheses on complete Champion proposals.

``reliable_future`` mixes proposed and observed node messages using learned
history-conditioned reliability. Causal next-observation displacement prediction
and detached-error calibration supply real historical supervision for ALL real
players. These are one-step historical errors, NOT validated post-pass futures;
their transfer to longer forecast horizons is a hypothesis.

``temporal_assignment`` encodes target-neighbor relations BEFORE time compression
with a masked recurrent state, then conditions future edge states on this history
and forecast time. Soft relations have no one-to-one or coverage-label meaning.

``latent_geometry`` learns a full-proposal embedding as an abstract message,
without treating its coordinates as trustworthy future neighbor geometry and
without invoking reliability prediction. It still has an observation-history
relation route; it is not geometrically equivariant or a generative latent model.

Defaults: coordinate-mean physical MSE + .1 * causal historical displacement
MSE; reliable_future additionally uses .1 * squared log1p error calibration.
No source auxiliary/NLL loss, temporal reweighting, pseudo future labels or
sampling. Compatibility variance/auxiliary fields are explicit untrained zeros.
Source normalization is inverted/reapplied once; forecast shift changes the
pass clock, never displacement elapsed time. Zero correction preserves Champion
means. Source padding/BatchNorm behavior is inherited, not padding invariant.

Trainer integration: instantiate DiscoveryRelationsModel(direction=...), call
training_objective(batch, generator=None) for training, forward(observations)
for evaluation. Do not substitute the generic physical loss: it omits history
and calibration. Local dependencies are module-level for source hashing.
Small preflight: hidden_dim=16, horizon=5, feature_multiplier=2, decoder_dim=4,
layers=1, heads=4, relation_dim=8, score_dim=4, dropout=0.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from nfl_exploration_common import (
    latest_geometry, observation_inputs, request_mask,
    validate_observations,
)
from nfl_mean_risk import physical_mse_objective
from nfl_parallel_relations import ParallelRelationsModel, _relation_features


__all__ = ('DiscoveryRelationsModel',)
DIRECTIONS = ('reliable_future', 'temporal_assignment', 'latent_geometry')


def _coefficient(value, name):
    if (isinstance(value, bool) or not isinstance(value, (float, int))
            or not math.isfinite(value) or value < 0):
        raise ValueError(f'{name} must be finite and nonnegative')
    return float(value)


class DiscoveryRelationsModel(ParallelRelationsModel):
    """Strong proposal plus bounded synchronous corrections in physical yards.

    Capacity bounds: at most 32 players, 128 forecast frames, relation width
    128, hidden width 512, and one/two refinements. History is always 20 slots.
    ``max_correction_yards`` bounds each correction, not cumulative motion.
    Historical auxiliary prediction uses only causal physical observations,
    fixed role bits and within-frame player messages; never full-window source
    features or the Champion context. Recurrent updates skip masked slots.
    ``generator`` is accepted for dispatch compatibility and never consumed.
    """

    def __init__(self, hidden_dim=256, horizon=48, direction='reliable_future', *,
                 feature_multiplier=64, decoder_dim=32, layers=3, heads=8,
                 dropout=.05, relation_dim=32, score_dim=16, refinements=1,
                 history_weight=.1, reliability_weight=None,
                 max_correction_yards=5.):
        if direction not in DIRECTIONS:
            raise ValueError(f'direction must be one of {DIRECTIONS}')
        for name, value, upper in (('horizon', horizon, 128),
                                   ('hidden_dim', hidden_dim, 512),
                                   ('relation_dim', relation_dim, 128)):
            if type(value) is not int or not 1 <= value <= upper:
                raise ValueError(f'{name} must be an integer in 1..{upper}')
        self.history_weight = _coefficient(history_weight, 'history_weight')
        if reliability_weight is None:
            reliability_weight = .1 if direction == 'reliable_future' else 0.
        self.reliability_weight = _coefficient(reliability_weight, 'reliability_weight')
        if direction != 'reliable_future' and self.reliability_weight:
            raise ValueError('Only reliable_future has error-calibrated reliability')
        self.max_correction_yards = _coefficient(max_correction_yards, 'max_correction_yards')
        if not self.max_correction_yards:
            raise ValueError('max_correction_yards must be positive')
        super().__init__(hidden_dim=hidden_dim, horizon=horizon,
                         feature_multiplier=feature_multiplier, decoder_dim=decoder_dim,
                         layers=layers, heads=heads, dropout=dropout,
                         relation_dim=relation_dim, score_dim=score_dim,
                         refinements=refinements)
        self.direction = direction
        r = relation_dim
        self.history_edge = nn.Sequential(nn.Linear(23, r), nn.SiLU())
        self.history_relation_cell = nn.GRUCell(r, r)
        self.history_player_cell = nn.GRUCell(6 + r, r)
        self.history_predictor = nn.Linear(r, 2)
        self.history_to_context = nn.Linear(r, hidden_dim, bias=False)
        self.future_relation = nn.Sequential(nn.Linear(r + 5, r), nn.SiLU(),
                                              nn.Linear(r, r), nn.Tanh())
        self.edge_score = nn.Linear(r, 1, bias=False)
        if direction == 'reliable_future':
            self.history_error = nn.Linear(r, 1)
            self.reliability_gate = nn.Linear(r + 5, 1)
        if direction == 'latent_geometry':
            self.proposal_latent = nn.Sequential(nn.Linear(horizon * 2, r), nn.SiLU(),
                                                 nn.Linear(r, r))
            self.latent_context = nn.Linear(hidden_dim, r)
            self.latent_clock = nn.Linear(5, r)
            self.latent_key = nn.Linear(r, score_dim, bias=False)

    def _history(self, observations, clean, active):
        """Interact each frame first; compress edge/player streams causally.

        The ball edge is excluded here: a landing reference known at the
        forecasting boundary is not causal metadata at earlier history origins.
        """
        b, p = active.shape
        t, r = 20, self.relation_dim
        position = torch.cat((clean['positions'].permute(0, 2, 1, 3),
                              clean['ball'][:, None, None].expand(-1, t, 1, -1)), 2)
        velocity = torch.cat((clean['velocities'].permute(0, 2, 1, 3),
                              position.new_zeros(b, t, 1, 2)), 2)
        facing = torch.cat((clean['orientation'].permute(0, 2, 1, 3),
                            position.new_zeros(b, t, 1, 2)), 2)
        roles = torch.cat((clean['static'][..., :4], position.new_zeros(b, 1, 4)), 1)
        clock = position.new_zeros(b, t, 5)
        # Actual slot times, with no future pass/horizon metadata in causal task.
        clock[..., 0] = torch.arange(t, device=position.device) * .1 / 5.
        edge = self.history_edge(_relation_features(position, velocity, facing, roles, clock))
        eligible = active[:, :, None] & torch.cat((active, active.any(1, keepdim=True)), 1)[:, None]
        eligible[:, :, :p] &= ~torch.eye(p, device=active.device, dtype=torch.bool)[None]
        eligible[..., -1] = False
        edge = edge.masked_fill(~eligible[:, None, :, :, None], 0.)
        # Instantaneous all-player interaction precedes player time compression.
        pooled = edge.sum(3) / eligible.sum(-1).clamp_min(1)[:, None, :, None]
        local = torch.cat(((clean['positions'] - position.new_tensor([60., 26.65])) / 25.,
                           clean['velocities'] / 10., clean['orientation']), -1).permute(0, 2, 1, 3)
        edge_state = edge.new_zeros(b, p, p + 1, r)
        player_state = edge.new_zeros(b, p, r)
        predictions, errors = [], []
        for index in range(t):
            valid = observations['history_mask'][:, index]
            new_edge = self.history_relation_cell(edge[:, index].reshape(-1, r),
                                                  edge_state.reshape(-1, r)).reshape_as(edge_state)
            edge_state = torch.where((valid[:, None, None] & eligible)[..., None],
                                     new_edge, edge_state)
            player_input = torch.cat((local[:, index], pooled[:, index]), -1)
            new_player = self.history_player_cell(player_input.reshape(-1, 6 + r),
                                                  player_state.reshape(-1, r)).reshape_as(player_state)
            player_state = torch.where((valid[:, None] & active)[..., None], new_player, player_state)
            predictions.append(self.history_predictor(player_state))
            if self.direction == 'reliable_future':
                errors.append(F.softplus(self.history_error(player_state).float()).squeeze(-1))
        return {'edges': edge_state, 'players': player_state,
                'prediction': torch.stack(predictions, 2),
                'error': torch.stack(errors, 2) if errors else None}

    def _edge_states(self, history, clock):
        b, p, nodes, r = history['edges'].shape
        state = history['edges'][:, None].expand(-1, self.horizon, -1, -1, -1)
        time = clock[:, :, None, None].expand(b, self.horizon, p, nodes, 5)
        return self.future_relation(torch.cat((state, time), -1))

    def _reliability(self, history, clock):
        """[B,H,P,1]: learned historical suitability, not a confidence claim."""
        b, p, r = history['players'].shape
        state = history['players'][:, None].expand(-1, self.horizon, -1, -1)
        time = clock[:, :, None].expand(b, self.horizon, p, 5)
        gate = self.reliability_gate(torch.cat((state, time), -1)).sigmoid()
        error = F.softplus(self.history_error(history['players']).float())[:, None]
        return gate / (1. + error)

    def _edge_weights(self, context, nodes, features, active, states):
        base = self.query(self.context_norm(context)) @ self.key(self.context_norm(nodes)).transpose(1, 2)
        scores = (base[:, None] / math.sqrt(self.score_dim)
                  + self.relation_score(features).squeeze(-1)
                  + self.edge_score(states).squeeze(-1))
        return self._normalize_weights(scores, context, active)

    def _normalize_weights(self, scores, context, active):
        b, p = active.shape
        eligible = active[:, :, None] & torch.cat((active, active.any(1, keepdim=True)), 1)[:, None]
        eligible[:, :, :p] &= ~torch.eye(p, device=active.device, dtype=torch.bool)[None]
        null = self.null_score(self.context_norm(context))[:, None].expand(-1, self.horizon, -1, -1)
        scores = torch.cat((scores, null), -1)
        eligible = torch.cat((eligible, active[..., None]), -1)[:, None]
        safe = scores.masked_fill(~eligible, -torch.inf)
        safe = torch.where(eligible.any(-1, keepdim=True), safe, 0.)
        return safe.softmax(-1).masked_fill(~eligible, 0.)

    def _node_values(self, nodes, positions, velocities):
        normalized = self.context_norm(nodes)[:, None].expand(-1, self.horizon, -1, -1)
        return self.node_value(torch.cat((normalized,
            (positions - positions.new_tensor([60., 26.65])) / 25., velocities / 10.), -1))

    def _discovery_refine(self, physical, context, nodes, geometry, ball, roles,
                          clock, active, history):
        states = self._edge_states(history, clock)
        if self.direction == 'latent_geometry':
            # No reliability, predicted distances/velocities, or physical-neighbor
            # assertions: the full proposal is merely a learned message input.
            b, p, h, _ = physical.shape
            latent = self.proposal_latent((physical / 25.).reshape(b, p, h * 2))
            latent = latent + self.latent_context(context)
            ball_latent = self.latent_context(nodes[:, -1:])
            latent = torch.cat((latent, ball_latent), 1)
            values = torch.tanh(latent[:, None] + self.latent_clock(clock)[:, :, None])
            scores = (self.query(self.context_norm(context))[:, None]
                      @ self.latent_key(values).transpose(-1, -2)) / math.sqrt(self.score_dim)
            scores = scores + self.edge_score(states).squeeze(-1)
            weights = self._normalize_weights(scores, context, active)
        else:
            positions, velocities, facing = self._predicted_geometry(physical, geometry, ball)
            features = _relation_features(positions, velocities, facing, roles, clock)
            values = self._node_values(nodes, positions, velocities)
            if self.direction == 'reliable_future':
                original_position = torch.cat((geometry['positions'], ball[:, None]), 1)[:, None].expand_as(positions)
                original_velocity = torch.cat((geometry['velocities'], ball.new_zeros(ball.shape[0], 1, 2)), 1)[:, None].expand_as(velocities)
                observed_features = _relation_features(original_position, original_velocity, facing, roles, clock)
                quality = self._reliability(history, clock)
                # Ball is known reference metadata; it needs no player reliability.
                quality = torch.cat((quality, quality.new_ones(quality.shape[0], self.horizon, 1, 1)), 2)
                features = quality[:, :, None] * features + (1. - quality[:, :, None]) * observed_features
                observed_values = self._node_values(nodes, original_position, original_velocity)
                values = quality * values + (1. - quality) * observed_values
            weights = self._edge_weights(context, nodes, features, active, states)
        values = torch.cat((values, values.new_zeros(values.shape[0], self.horizon, 1, self.relation_dim)), 2)
        pooled = weights @ values
        # Time-conditioned relation states are edge messages as well as scores.
        pooled = pooled + (weights[..., :-1, None] * states).sum(3)
        delta = self.max_correction_yards * torch.tanh(self.correction_head(pooled))
        target = context[:, None].expand(-1, self.horizon, -1, -1)
        times = clock[:, :, None].expand(-1, -1, active.shape[1], -1)
        delta = delta * self.target_gate(torch.cat((target, pooled, times), -1)).sigmoid()
        return delta.permute(0, 2, 1, 3).float().masked_fill(~active[:, :, None, None], 0.)

    def _forward_details(self, observations):
        clean, active, observed = validate_observations(observations)
        if active.shape[1] > 32:
            raise ValueError('At most 32 player slots are supported')
        request_mask(observations, self.horizon)
        clock = self._clock(observations)
        proposal, context = self._proposal(observations, active, observed)
        history = self._history(observations, clean, active)
        context = context + self.history_to_context(history['players'])
        geometry, ball, _ = latest_geometry(observations)
        ball_state = self.ball_encoder((ball - ball.new_tensor([60., 26.65])) / 25.)
        nodes = torch.cat((context, ball_state[:, None]), 1)
        roles = torch.cat((clean['static'][..., :4], ball.new_zeros(active.shape[0], 1, 4)), 1)
        physical = (proposal['mean'].float() * observations['target_std'].float()
                    + observations['target_mean'].float()).masked_fill(~active[:, :, None, None], 0.)
        correction = torch.zeros_like(physical)
        for _ in range(self.refinements):
            correction = correction + self._discovery_refine(
                physical + correction, context, nodes, geometry, ball, roles,
                clock, active, history)
        # Reapply normalization only once. Add normalized delta to preserve the
        # exact zero-correction Champion result, avoiding an inverse round trip.
        mean = proposal['mean'].float() + correction / observations['target_std'].float()
        dummy_auxiliary = mean.new_zeros(*mean.shape[:-1], 4)
        return {'mean': mean, 'raw_variance': torch.zeros_like(mean),
                'auxiliary_mean': dummy_auxiliary,
                'auxiliary_raw_variance': torch.zeros_like(dummy_auxiliary)}, history, clean

    def forward(self, batch):
        return self._forward_details(observation_inputs(batch))[0]

    def training_objective(self, batch, generator=None):
        observations = observation_inputs(batch)
        expected = request_mask(observations, self.horizon)
        mask = batch['target_mask']
        if (mask.shape != expected.shape or mask.dtype != torch.bool
                or mask.device != expected.device or not torch.equal(mask, expected)):
            raise ValueError('target_mask must exactly match the explicit forecast request')
        output, history, clean = self._forward_details(observations)
        primary = physical_mse_objective(output, batch)['primary_loss']
        valid = (observations['player_mask'][..., None]
                 & observations['history_mask'][:, None, :-1]
                 & observations['history_mask'][:, None, 1:])
        prediction = history['prediction'][:, :, :-1].float()
        zero = prediction.sum() * 0.
        history_mse, calibration = zero, zero
        if valid.any():
            # These labels are actual adjacent historical observations only.
            target = clean['positions'][:, :, 1:] - clean['positions'][:, :, :-1]
            errors = (prediction[valid] - target[valid].float()).square()
            history_mse = errors.mean()
            if self.direction == 'reliable_future':
                predicted_error = history['error'][:, :, :-1][valid]
                calibration = (torch.log1p(predicted_error)
                               - torch.log1p(errors.mean(-1).detach())).square().mean()
        loss = primary + self.history_weight * history_mse + self.reliability_weight * calibration
        result = {'loss': loss, 'physical_mse': primary,
                  'history_displacement_mse': history_mse,
                  'history_error_calibration': calibration}
        if any(value.ndim != 0 or not torch.isfinite(value) for value in result.values()):
            raise FloatingPointError('Nonfinite discovery relation objective')
        return result
