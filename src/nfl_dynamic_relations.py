"""Compact recurrent player/landing-point relations for trajectory forecasting.

This is an untested modeling hypothesis. Synthetic CPU checks establish input,
mask, recurrence and unit contracts; they do not establish forecast accuracy or
recovery of real defensive assignments. Forward reads observations and explicit
request metadata only. Supervision belongs to the separate objective.
"""

import math
from collections.abc import Mapping

import torch
from torch import Tensor, nn

from nfl_exploration_common import (
    ObservedPlayEncoder,
    displacement_to_mean,
    latest_geometry,
    observation_inputs,
    request_mask,
    validate_observations,
)
from nfl_leading_objectives import leading_objective
from nfl_target_interaction import entmax15


__all__ = ('DynamicRelationsModel', 'build_dynamic_relations_model',
           'dynamic_relations_objective')


def _pair_features(positions, velocities, orientation, roles, event_clock):
    """22 compact channels, with the last node always the landing-point ball.

    Relative x/y position /25, relative x/y velocity /10, distance /25,
    closing speed /10 (positive when approaching), along/across facing /25,
    facing alignment, target/node four-role vectors, role agreement, ball flag,
    then elapsed/remaining/event-duration seconds /5. The ball is a known
    landing-point anchor, not an observed moving football trajectory.
    """
    p = positions.shape[1] - 1
    relative_position = positions[:, None] - positions[:, :p, None]
    relative_velocity = velocities[:, None] - velocities[:, :p, None]
    # vector_norm has a finite zero subgradient for coincident nodes.
    distance = torch.linalg.vector_norm(relative_position, dim=-1, keepdim=True)
    unit = relative_position / distance.clamp_min(1e-6)
    closing = -(unit * relative_velocity).sum(-1, keepdim=True)
    facing = orientation[:, :p, None]
    along = (relative_position * facing).sum(-1, keepdim=True)
    across = (facing[..., 0:1] * relative_position[..., 1:2]
              - facing[..., 1:2] * relative_position[..., 0:1])
    alignment = (facing * orientation[:, None]).sum(-1, keepdim=True)
    target_roles = roles[:, :p, None].expand(-1, -1, p + 1, -1)
    node_roles = roles[:, None].expand(-1, p, -1, -1)
    agreement = (target_roles * node_roles).sum(-1, keepdim=True)
    ball_flag = positions.new_zeros(1, 1, p + 1, 1)
    ball_flag[..., -1, :] = 1.
    return torch.cat((relative_position / 25., relative_velocity / 10.,
                      distance / 25., closing / 10., along / 25., across / 25.,
                      alignment, target_roles, node_roles, agreement,
                      ball_flag.expand(positions.shape[0], p, -1, -1),
                      event_clock[:, None, None].expand(-1, p, p + 1, -1)), -1)


class _CompactRelations(nn.Module):
    """Only [B,P,P+1,R] recurrent state, never pair copies of node histories."""

    def __init__(self, relation_dim):
        super().__init__()
        self.features = nn.Sequential(nn.Linear(22, relation_dim), nn.SiLU())
        self.cell = nn.GRUCell(relation_dim, relation_dim)
        self.score = nn.Linear(relation_dim, 1)

    def forward(self, state, features, valid):
        # Zero inactive inputs before arithmetic, and never advance their state.
        features = features.masked_fill(~valid[..., None], 0.)
        proposal = self.cell(self.features(features).reshape(-1, state.shape[-1]),
                             state.reshape(-1, state.shape[-1])).reshape_as(state)
        return torch.where(valid[..., None], proposal, state)


class DynamicRelationsModel(nn.Module):
    """One historical GRU, compact relations, and joint autoregressive motion.

    All modes retain all ten dynamic and twelve static features and the same
    parameter schema. ``dynamic`` updates observed relations on valid frames,
    then updates them after each predicted step from predicted player geometry
    and request-derived event time. ``frozen`` holds the final observed relation
    states AND pooling weights fixed throughout the forecast; shared node values
    and own motion still evolve. ``none`` skips pair recurrence and permits only
    ball/null pooling, with learned content scores. It still encodes every player.

    The direct control changes only the interpretation of the two physical mean
    head channels: total displacement versus per-step displacement. Both use the
    same motion recurrence, heads, feedback, constant-velocity baseline, and all
    parameters. A bias-free context residual gives exact identity at zero pool
    value; ``gate=False`` bypasses only its sigmoid, retaining gate parameters.

    Outputs cover ALL observed real players for the fixed forecast capacity.
    Optional request fields specify supervision layout and event duration; they
    never select nodes. If absent, duration is horizon * frame_seconds. The
    supplied ball landing point stays stationary and observed facing stays fixed
    in forecasts. No true future geometry, target or target_mask enters forward.
    """

    def __init__(self, hidden_dim=128, horizon=48, relation_dim=16, score_dim=16,
                 relation_mode='dynamic', decoder='increments', gate=True,
                 pool='softmax', frame_seconds=0.1, return_relations=False):
        super().__init__()
        for name, value in (('hidden_dim', hidden_dim), ('horizon', horizon),
                            ('relation_dim', relation_dim), ('score_dim', score_dim)):
            if type(value) is not int or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        if relation_mode not in ('dynamic', 'frozen', 'none'):
            raise ValueError('relation_mode must be dynamic, frozen or none')
        if decoder not in ('increments', 'direct'):
            raise ValueError('decoder must be increments or direct')
        if pool not in ('softmax', 'entmax'):
            raise ValueError('pool must be softmax or entmax')
        if type(gate) is not bool or type(return_relations) is not bool:
            raise ValueError('gate and return_relations must be boolean')
        if (isinstance(frame_seconds, bool) or not isinstance(frame_seconds, (int, float))
                or not math.isfinite(frame_seconds) or frame_seconds <= 0):
            raise ValueError('frame_seconds must be finite and positive')
        self.hidden_dim, self.horizon = hidden_dim, horizon
        self.relation_dim, self.score_dim = relation_dim, score_dim
        self.relation_mode, self.decoder = relation_mode, decoder
        self.gate, self.pool = gate, pool
        self.frame_seconds = float(frame_seconds)
        self.return_relations = return_relations
        self.encoder = ObservedPlayEncoder(hidden_dim, spatial=False, heads=1)
        self.relations = _CompactRelations(relation_dim)
        self.ball_encoder = nn.Sequential(nn.Linear(2, hidden_dim), nn.SiLU(),
                                          nn.LayerNorm(hidden_dim))
        self.node_norm = nn.LayerNorm(hidden_dim)
        self.query = nn.Linear(hidden_dim, score_dim, bias=False)
        self.key = nn.Linear(hidden_dim, score_dim, bias=False)
        self.value = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.null_score = nn.Linear(hidden_dim, 1)
        self.context_projection = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.context_gate = nn.Linear(2 * hidden_dim, hidden_dim)
        nn.init.constant_(self.context_gate.bias, -2.)
        self.motion_cell = nn.GRUCell(hidden_dim + 9, hidden_dim)
        self.motion_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
                                         nn.Linear(hidden_dim, 12))

    def _metadata(self, observations, active):
        lengths = observations.get('forecast_horizon')
        if lengths is None:
            lengths = torch.full((active.shape[0],), self.horizon,
                                 device=active.device, dtype=torch.long)
        if (lengths.shape != (active.shape[0],) or lengths.device != active.device
                or lengths.dtype not in (torch.int32, torch.int64)
                or (lengths < 1).any() or (lengths > self.horizon).any()):
            raise ValueError('forecast_horizon must be integer [B] in 1..capacity')
        requested = observations.get('requested_player_mask')
        if requested is not None:
            if (requested.shape != active.shape or requested.dtype != torch.bool
                    or requested.device != active.device or (requested & ~active).any()
                    or (active.any(1) & ~requested.any(1)).any()):
                raise ValueError('requested_player_mask must request observed real players')
        return lengths.float() * self.frame_seconds

    @staticmethod
    def _nodes(player_geometry, ball):
        return torch.cat((player_geometry, ball[:, None]), 1)

    def _eligible(self, active):
        p = active.shape[1]
        nodes = torch.cat((active, active.any(1, keepdim=True)), 1)
        eligible = active[:, :, None] & nodes[:, None]
        # Own motion is already in the direct path; self is never a relation key.
        self_key = torch.cat((torch.eye(p, device=active.device, dtype=torch.bool),
                              torch.zeros(p, 1, device=active.device, dtype=torch.bool)), 1)
        return eligible & ~self_key[None]

    def _weights(self, base_scores, null_scores, state, eligible, active):
        if self.relation_mode == 'none':
            ball_only = torch.zeros_like(eligible)
            ball_only[..., -1] = eligible[..., -1]
            eligible = ball_only
            scores = base_scores
        else:
            scores = base_scores + self.relations.score(state).squeeze(-1)
        scores = torch.cat((scores, null_scores), -1)
        eligible = torch.cat((eligible, active[..., None]), -1)
        if self.pool == 'entmax':
            return entmax15(scores, eligible)
        safe = scores.masked_fill(~eligible, -torch.inf)
        safe = torch.where(eligible.any(-1, keepdim=True), safe, 0.)
        return safe.softmax(-1).masked_fill(~eligible, 0.)

    def _pool_context(self, state, ball_state, weights, active):
        # Values are shared across queries. Null has exactly zero value and bias.
        nodes = self._nodes(state, ball_state)
        values = self.value(self.node_norm(nodes))
        values = torch.cat((values, values.new_zeros(values.shape[0], 1,
                                                    values.shape[-1])), 1)
        return (weights @ values).masked_fill(~active[..., None], 0.)

    def _fuse_context(self, state, context):
        update = self.context_projection(context)
        if self.gate:
            update = self.context_gate(torch.cat((state, context), -1)).sigmoid() * update
        return state + update

    def forward(self, batch: Mapping[str, Tensor]) -> dict[str, Tensor]:
        observations = observation_inputs(batch)
        clean, active, _ = validate_observations(observations)
        duration = self._metadata(observations, active)
        encoded = self.encoder(observations)
        geometry, ball, _ = latest_geometry(observations)
        b, p = active.shape
        eligible = self._eligible(active)
        roles = self._nodes(clean['static'][..., :4], clean['static'].new_zeros(b, 4))
        zero_vector = geometry['positions'].new_zeros(b, 2)
        relation_state = encoded['context'].new_zeros(b, p, p + 1, self.relation_dim)
        # Historical clock channels are zero: missing slots do not advance the
        # pair recurrence, and no elapsed-time evolution is fabricated in gaps.
        history_clock = geometry['positions'].new_zeros(b, 3)
        if self.relation_mode != 'none':
            for t in range(20):
                valid_frame = observations['history_mask'][:, t]
                if not valid_frame.any():
                    continue
                features = _pair_features(self._nodes(clean['positions'][:, :, t], ball),
                                          self._nodes(clean['velocities'][:, :, t], zero_vector),
                                          self._nodes(clean['orientation'][:, :, t], zero_vector),
                                          roles, history_clock)
                relation_state = self.relations(relation_state, features,
                                                eligible & valid_frame[:, None, None])
        observed_relation_state = relation_state
        center = ball.new_tensor([60., 26.65])
        ball_state = self.ball_encoder((ball - center) / 25.)
        ball_state = ball_state.masked_fill(~active.any(1)[:, None], 0.)
        state = encoded['context']
        scored_nodes = self.node_norm(self._nodes(state, ball_state))
        base_scores = self.query(self.node_norm(state)) @ self.key(scored_nodes).transpose(1, 2)
        base_scores = base_scores / math.sqrt(self.score_dim)
        null_scores = self.null_score(self.node_norm(state))
        weights = self._weights(base_scores, null_scores, relation_state, eligible, active)
        start_position = geometry['positions'].float()
        start_velocity = geometry['velocities'].float()
        position, velocity = start_position, start_velocity
        displacement = start_position.new_zeros(b, p, 2)
        steps, head_outputs, weight_history = [], [], []
        for k in range(self.horizon):
            elapsed = duration.new_full((b,), k * self.frame_seconds)
            clock = torch.stack((elapsed, duration - elapsed, duration), -1) / 5.
            if k > 0 and self.relation_mode == 'dynamic':
                # Joint predictions, including unrequested context players,
                # provide the ONLY future player geometry for relation updates.
                features = _pair_features(self._nodes(position, ball.float()),
                                          self._nodes(velocity, zero_vector.float()),
                                          self._nodes(geometry['orientation'].float(), zero_vector.float()),
                                          roles.float(), clock)
                relation_state = self.relations(relation_state,
                                                features.to(relation_state.dtype), eligible)
                weights = self._weights(base_scores, null_scores, relation_state, eligible, active)
            context = self._pool_context(state, ball_state, weights, active)
            own_motion = torch.cat(((position - center.float()) / 25., velocity / 10.,
                                    geometry['orientation'].float(),
                                    clock[:, None].expand(-1, p, -1)), -1)
            decoder_input = torch.cat((self._fuse_context(state, context),
                                       own_motion.to(state.dtype)), -1)
            state = self.motion_cell(decoder_input.reshape(b * p, -1),
                                     state.reshape(b * p, -1)).reshape(b, p, self.hidden_dim)
            state = state.masked_fill(~active[..., None], 0.)
            head = self.motion_head(state).masked_fill(~active[..., None], 0.)
            if self.decoder == 'increments':
                physical_step = start_velocity * self.frame_seconds + head[..., :2].float()
                next_displacement = displacement + physical_step
                steps.append(physical_step)
            else:
                next_displacement = start_velocity * ((k + 1) * self.frame_seconds) + head[..., :2].float()
                physical_step = next_displacement - displacement
                steps.append(next_displacement)
            displacement = next_displacement.masked_fill(~active[..., None], 0.)
            position = start_position + displacement
            velocity = (physical_step / self.frame_seconds).masked_fill(~active[..., None], 0.)
            head_outputs.append(head)
            if self.return_relations:
                weight_history.append(weights)
        physical = torch.stack(steps, 2).float()
        if self.decoder == 'increments':
            # Physical FP32 cumsum FIRST, then one source centering/scaling.
            physical = physical.cumsum(2)
        heads = torch.stack(head_outputs, 2)
        output = {'mean': displacement_to_mean(physical, observations),
                  'raw_variance': heads[..., 2:4],
                  'auxiliary_mean': heads[..., 4:8],
                  'auxiliary_raw_variance': heads[..., 8:12]}
        output = {name: value.masked_fill(~active[:, :, None, None], 0.)
                  for name, value in output.items()}
        if self.return_relations:
            output['relation_weights'] = torch.stack(weight_history, -1)  # [B,P,P+2,H]
            output['observed_relation_state'] = observed_relation_state
            output['final_relation_state'] = relation_state
        return output


def build_dynamic_relations_model(**kwargs):
    """Factory exported for the parent registry; no adapter or runner side effects."""
    return DynamicRelationsModel(**kwargs)


def dynamic_relations_objective(output, batch, *, kind='gaussian',
                                delta_yards=0.5, time_decay=0.03):
    """Existing main objective, after checking exact explicit request supervision.

    Gaussian trains all four heads with the existing 0.2/0.8 primary/auxiliary
    weighting. Physical MSE and temporal Huber train only the primary mean.
    Physical MSE uses the unweighted valid-coordinate mean of squared yard
    errors, matching the pooled RMSE regression target before taking its root.
    There is no relation
    penalty, assignment supervision, or hidden extra loss. Explicit request
    fields are required here, even though forward permits their omission.
    """
    if kind not in ('gaussian', 'temporal_huber', 'physical_mse'):
        raise ValueError('kind must be gaussian, temporal_huber or physical_mse')
    expected = request_mask(observation_inputs(batch), output['mean'].shape[2])
    actual = batch['target_mask']
    if (actual.dtype != torch.bool or actual.shape != expected.shape
            or actual.device != expected.device or not torch.equal(actual, expected)):
        raise ValueError('target_mask must exactly match the explicit forecast request')
    auxiliary_mask = batch.get('auxiliary_mask', actual)
    if (auxiliary_mask.dtype != torch.bool or auxiliary_mask.shape != expected.shape
            or auxiliary_mask.device != expected.device or (auxiliary_mask & ~expected).any()):
        raise ValueError('auxiliary_mask must be a subset of the explicit forecast request')
    return leading_objective(output, batch, kind=kind, delta_yards=delta_yards,
                             time_decay=time_decay)
