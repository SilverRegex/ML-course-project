"""Controlled champion CNN/Transformer plus one late target-context pool.

This is an engineering hypothesis inspired by the champion and Takoi's
fourth-place description, not the author's pipeline or a novel algorithm.
Synthetic CPU checks establish implementation properties, not score gains.
Every control retains all ten source dynamic and twelve static features.
"""

import math
from collections.abc import Mapping

import torch
from torch import Tensor, nn

from nfl_champion import ChampionModel
from nfl_exploration_common import (
    displacement_to_mean, observation_inputs, request_mask, validate_observations,
)
from nfl_target_interaction import entmax15


OUTPUT_NAMES = ('mean', 'raw_variance', 'auxiliary_mean', 'auxiliary_raw_variance')


class _LateTargetPool(nn.Module):
    """Shared node values; only scores and eight-feature geometry have pairs.

    Exclude the target's own player. The reserved final null column has zero
    value, and zero weight when disabled. Empty support returns finite zero
    with either normalizer, including a no-ball/no-null singleton.
    Geometry uses only the latest observed frame, not relation transitions.
    """

    def __init__(self, hidden_dim):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.query = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.key = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.value = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.geometry = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 1))
        self.null_score = nn.Linear(hidden_dim, 1)

    def forward(self, targets, nodes, geometry, active, node_mask, *, context, null):
        count = targets.shape[1]
        target = self.norm(targets.masked_fill(~active[..., None], 0.))
        normalized_nodes = self.norm(nodes.masked_fill(~node_mask[..., None], 0.))
        positions, velocities, orientation = (geometry[name] for name in
                                               ('positions', 'velocities', 'orientation'))
        delta_position = (positions[:, None] - positions[:, :count, None]) / 25.
        delta_velocity = (velocities[:, None] - velocities[:, :count, None]) / 10.
        facing = orientation[:, :count, None]
        along = (delta_position * facing).sum(-1, keepdim=True)
        across = (delta_position[..., 1:2] * facing[..., 0:1]
                  - delta_position[..., 0:1] * facing[..., 1:2])
        alignment = (orientation[:, None] * facing).sum(-1, keepdim=True)
        pair_geometry = torch.cat((delta_position, delta_velocity,
                                   delta_position.square().sum(-1, keepdim=True),
                                   along, across, alignment), -1)
        scores = self.query(target) @ self.key(normalized_nodes).transpose(1, 2)
        scores = scores / math.sqrt(targets.shape[-1]) + self.geometry(pair_geometry).squeeze(-1)
        eligible = active[:, :, None] & node_mask[:, None, :]
        eligible[:, :, :count] &= ~torch.eye(count, device=targets.device, dtype=torch.bool)[None]
        scores = torch.cat((scores, self.null_score(target)), -1)
        eligible = torch.cat((eligible, active[:, :, None] & null), -1)
        if context == 'entmax':
            weights = entmax15(scores, eligible)
        elif context == 'softmax':
            safe = scores.masked_fill(~eligible, -torch.inf)
            safe = torch.where(eligible.any(-1, keepdim=True), safe, 0.)
            weights = safe.softmax(-1).masked_fill(~eligible, 0.)
        else:
            raise ValueError('A running pool requires softmax or entmax context')
        values = self.value(normalized_nodes)
        values = torch.cat((values, values.new_zeros(values.shape[0], 1, values.shape[-1])), 1)
        pooled = (weights @ values).masked_fill(~active[..., None], 0.)
        return pooled, weights


class EngineeredTrajectoryModel(nn.Module):
    """Full source-feature champion backbone and an optional single late pool.

    Defaults: 256 hidden channels, three eight-head player Transformer layers,
    source 640-channel temporal/64-channel static stems, 32-channel decoder,
    48 forecast frames; entmax context, explicit ball, null and gate enabled.
    Controls bypass execution but retain all modules, parameters and buffers.
    Equal seeds before construction give identical states for every control.

    Forward accepts only the common observation/request fields (labels are
    filtered before use). All observed real players are decoded; request
    metadata is validated, not used as supervision or an output-zeroing mask.
    Direct primary heads predict centered source-normalized displacement.
    Increments predict uncentered std-unit steps, accumulated in FP32 in yards
    and centered once. Variances and four learned source auxiliary heads remain
    direct predictions; variances are logits for the parent's softplus+0.001.

    Finite CNN padding is retained for source BatchNorm compatibility, with
    detached masked input gradients. Only nonfinite padding is replaced by
    zero; nonfinite observed values fail. No-context/attention-on outputs retain
    source padding outputs for full-tensor parity. Other controls zero padded
    states/outputs. Empty-history requests fail shared validation. BatchNorm training
    still depends on finite padding and slot count, and requires >1 static/merge
    element. Player permutation equivariance is an evaluation property; spatial
    rotation/reflection/translation equivariance is NOT claimed.
    """

    def __init__(self, hidden_dim=256, horizon=48, feature_multiplier=64,
                 decoder_dim=32, layers=3, heads=8, dropout=0.05, *,
                 player_attention=True, context='entmax', ball_node=True,
                 null=True, gate=True, decoder='direct'):
        super().__init__()
        for name, value in dict(player_attention=player_attention, ball_node=ball_node,
                                null=null, gate=gate).items():
            if type(value) is not bool:
                raise ValueError(f'{name} must be boolean')
        if context not in ('none', 'softmax', 'entmax'):
            raise ValueError('context must be none, softmax or entmax')
        if decoder not in ('direct', 'increments'):
            raise ValueError('decoder must be direct or increments')
        self.hidden_dim, self.horizon, self.decoder_dim = hidden_dim, horizon, decoder_dim
        self.player_attention, self.context = player_attention, context
        self.ball_node, self.null, self.gate, self.decoder = ball_node, null, gate, decoder
        self.dynamic_columns, self.static_columns = tuple(range(10)), tuple(range(12))
        # Construct this first, with the same initialization order as ChampionModel.
        self.backbone = ChampionModel(dynamic_dim=10, hidden_dim=hidden_dim, horizon=horizon,
                                      feature_multiplier=feature_multiplier,
                                      decoder_dim=decoder_dim, layers=layers,
                                      heads=heads, dropout=dropout)
        # These are intentionally registered even when bypassed by a control.
        self.context_pool = _LateTargetPool(hidden_dim)
        self.ball_encoder = nn.Sequential(nn.Linear(2, hidden_dim), nn.SiLU(), nn.LayerNorm(hidden_dim))
        self.context_projection = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.context_gate = nn.Linear(2 * hidden_dim, hidden_dim)
        nn.init.constant_(self.context_gate.bias, -2.)

    @staticmethod
    def _source_padding(value, valid):
        """Keep finite masked values numerically, but remove their gradient route."""
        finite_padding = value.masked_fill(~torch.isfinite(value), 0.).detach()
        return torch.where(valid[..., None], value, finite_padding)

    def _encode(self, dynamic, static, active):
        b, p = active.shape
        backbone = self.backbone
        x = dynamic.permute(0, 1, 3, 2).reshape(b * p, 10, 20)
        x = backbone.sequence_stem(x)[:, :, -1:]
        feature = backbone.feature_stem(static.reshape(b * p, 12, 1))
        x = backbone.merge_layer(torch.cat((x, feature), 1))
        x = x.reshape(b, p, self.hidden_dim).contiguous()
        if self.player_attention:
            safe = active.clone()
            safe[:, 0] |= ~safe.any(1)
            x = backbone.encoder(x, key_padding_mask=~safe)
        return x

    def _fuse_context(self, target, pooled):
        """Bias-free projection makes zero context an exact residual identity."""
        update = self.context_projection(pooled)
        if self.gate:
            update = self.context_gate(torch.cat((target, pooled), -1)).sigmoid() * update
        return target + update

    def forward(self, batch: Mapping[str, Tensor]) -> dict[str, Tensor]:
        batch = observation_inputs(batch)
        clean, active, observed = validate_observations(batch)
        request_mask(batch, self.horizon)
        dynamic = self._source_padding(batch['dynamic'], observed)
        static = self._source_padding(batch['static'], active)
        b, p = active.shape
        state = self._encode(dynamic, static, active)
        preserve_padding = self.player_attention and self.context == 'none'
        if not preserve_padding:
            state = state.masked_fill(~active[..., None], 0.)
        if self.context != 'none':
            last = torch.arange(20, device=dynamic.device)[None].expand(b, -1)
            last = last.masked_fill(~batch['history_mask'], -1).amax(1).clamp_min(0)
            geometry = {name: clean[name].gather(2, last[:, None, None, None].expand(b, p, 1, 2)).squeeze(2)
                        for name in ('positions', 'velocities', 'orientation')}
            nodes, node_mask = state, active
            if self.ball_node:
                ball = clean['ball']
                ball_state = self.ball_encoder((ball - ball.new_tensor([60., 26.65])) / 25.)
                ball_mask = active.any(1, keepdim=True)
                nodes = torch.cat((nodes, ball_state[:, None].masked_fill(~ball_mask[..., None], 0.)), 1)
                node_mask = torch.cat((node_mask, ball_mask), 1)
                geometry['positions'] = torch.cat((geometry['positions'], ball[:, None]), 1)
                for name in ('velocities', 'orientation'):
                    geometry[name] = torch.cat((geometry[name], geometry[name].new_zeros(b, 1, 2)), 1)
            pooled, _ = self.context_pool(state, nodes, geometry, active, node_mask,
                                          context=self.context, null=self.null)
            state = self._fuse_context(state, pooled).masked_fill(~active[..., None], 0.)
        decoded = self.backbone.pred_sequence_layer(state.reshape(b * p, self.hidden_dim, 1))
        values = self.backbone.head(decoded.reshape(b * p, self.decoder_dim, self.horizon))
        output = {name: value.reshape(b, p, -1, self.horizon).permute(0, 1, 3, 2).contiguous()
                  for name, value in zip(OUTPUT_NAMES, values)}
        if self.decoder == 'increments':
            physical_steps = output['mean'].float() * batch['target_std'].float()
            output['mean'] = displacement_to_mean(physical_steps.cumsum(2, dtype=torch.float32), batch)
        if preserve_padding:
            # Shared request validation requires an observed player per play;
            # normal source samples preserve every padded output too.
            keep = active.any(1)[:, None, None, None]
        else:
            keep = active[:, :, None, None]
        return {name: value.masked_fill(~keep, 0.) for name, value in output.items()}


def copy_champion_state(model: EngineeredTrajectoryModel, champion: nn.Module) -> dict:
    """Copy all champion parameters AND buffers after a strict schema preflight.

    ``champion`` can be the local ChampionModel or the original extracted Model
    with identical state names/shapes/dtypes. No checkpoint is read. Maps every
    ``name`` to ``backbone.name`` and leaves all extra modules untouched. All
    mismatches fail before any copying; the returned report is JSON serializable.
    Control variants can instead load one entire untrained engineered state
    with load_state_dict(..., strict=True), because their schemas are identical.
    """
    if not isinstance(model, EngineeredTrajectoryModel) or not isinstance(champion, nn.Module):
        raise TypeError('Expected an engineered destination and an nn.Module champion')
    source, destination = champion.state_dict(), model.backbone.state_dict()
    missing, extra = sorted(set(destination) - set(source)), sorted(set(source) - set(destination))
    mismatches = {name: {'source_shape': list(source[name].shape),
                         'destination_shape': list(destination[name].shape),
                         'source_dtype': str(source[name].dtype),
                         'destination_dtype': str(destination[name].dtype)}
                  for name in source.keys() & destination.keys()
                  if source[name].shape != destination[name].shape or source[name].dtype != destination[name].dtype}
    if missing or extra or mismatches:
        raise ValueError(f'Champion state mismatch: missing={missing}, extra={extra}, mismatches={mismatches}')
    model.backbone.load_state_dict(source, strict=True)
    parameters = dict(model.backbone.named_parameters())
    buffers = dict(model.backbone.named_buffers())
    return {
        'copied_tensors': len(source),
        'copied_parameter_elements': sum(value.numel() for value in parameters.values()),
        'copied_buffer_elements': sum(value.numel() for value in buffers.values()),
        'name_mapping': {name: f'backbone.{name}' for name in source},
        'untouched_extra_state': [name for name in model.state_dict() if not name.startswith('backbone.')],
        'checkpoint_loaded': False,
    }
