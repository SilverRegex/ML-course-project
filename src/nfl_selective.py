"""Selective late interaction on top of the champion's depthwise temporal CNN.

This experimental model encodes each player once and applies one target-specific
pool. It is a new mechanism hypothesis, not a measured accuracy improvement.
Local internal champion stem/merge/head components and the existing entmax15
primitive are reused explicitly; shared model sources are not modified.
"""

import math
from collections.abc import Mapping

import torch
from torch import Tensor, nn

from nfl_champion import _Head, _ResBlock, _SequenceStem
from nfl_target_interaction import entmax15


class _SelectivePool(nn.Module):
    """One query per player, excluding self and adding a zero-value null key.

    Only compact [B,P,N,8] geometry and [B,P,N] scores have target/node axes.
    The shared node values are [B,N,D]; full histories are never expanded over
    targets. The last weight is the null token; its value is always zero.
    """

    def __init__(self, hidden_dim: int, pool: str):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.query = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.key = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.value = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.geometry = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 1))
        self.null_score = nn.Linear(hidden_dim, 1)
        self.pool = pool

    def forward(self, targets, nodes, positions, velocities, orientation,
                target_mask, node_mask):
        count = targets.shape[1]
        target = self.norm(targets)
        normalized_nodes = self.norm(nodes)
        relative_position = (positions[:, None] - positions[:, :count, None]) / 25.0
        relative_velocity = (velocities[:, None] - velocities[:, :count, None]) / 10.0
        facing = orientation[:, :count, None]
        along = (relative_position * facing).sum(-1, keepdim=True)
        across = (relative_position[..., 1:2] * facing[..., 0:1]
                  - relative_position[..., 0:1] * facing[..., 1:2])
        alignment = (orientation[:, None] * facing).sum(-1, keepdim=True)
        geometry = torch.cat((relative_position, relative_velocity,
                              relative_position.square().sum(-1, keepdim=True),
                              along, across, alignment), dim=-1)
        scores = self.query(target) @ self.key(normalized_nodes).transpose(1, 2)
        scores = scores / math.sqrt(targets.shape[-1]) + self.geometry(geometry).squeeze(-1)
        eligible = target_mask[:, :, None] & node_mask[:, None, :]
        own_player = torch.eye(count, device=targets.device, dtype=torch.bool)
        eligible[:, :, :count] &= ~own_player[None]
        scores = torch.cat((scores, self.null_score(target)), dim=-1)
        eligible = torch.cat((eligible, target_mask[:, :, None]), dim=-1)
        if self.pool == 'entmax':
            weights = entmax15(scores, eligible)
        else:
            safe = scores.masked_fill(~eligible, -torch.inf)
            safe = torch.where(eligible.any(-1, keepdim=True), safe, 0.0)
            weights = safe.softmax(-1).masked_fill(~eligible, 0.0)
        values = self.value(normalized_nodes)
        # Null score is learned, but its value has no parameter, bias or geometry.
        values = torch.cat((values, values.new_zeros(values.shape[0], 1, values.shape[-1])), dim=1)
        context = weights @ values
        return context.masked_fill(~target_mask[..., None], 0.0), weights


class SelectiveTrajectoryModel(nn.Module):
    """Depthwise player histories plus one optional gated late interaction pool.

    Batch fields match the leading adapter: dynamic[B,P,20,10] and static[B,P,12]
    in archived champion scales; boolean player_mask[B,P], history_mask[B,20];
    physical canonical positions/velocities/orientation[B,P,20,2] in yards,
    yards/s and unit x/y; ball[B,2] yards; unbatched target_mean/target_std[2].
    History masks zero missing frames before the fixed 20-frame CNN, retaining
    champion convolution semantics. No recurrent compaction is performed.

    All real players are decoded in parallel. Outputs are mean/raw_variance
    [B,P,H,2] and auxiliary_mean/auxiliary_raw_variance[B,P,H,4]. Direct means
    are centered normalized displacement from the last observation. Increment
    means accumulate uncentered std-unit increments, then normalize total
    physical displacement once. Auxiliary outputs are separate source-scaled
    first/second frame-difference predictions, not numerical derivatives.

    With ball_node=True, individual dynamic ball/receiver offsets and static
    ball coordinates are omitted; ball geometry enters only through the node.
    interaction=False disables the learned pool; shared passer/static geometry
    and, with ball_node=False, restored receiver/ball feature routes remain.
    gate=True uses a sigmoid of concatenated target/context to scale a context
    projection added to the target; a zero context gives an exact identity.

    Imported champion BatchNorm layers retain their slot-based training
    statistics: padding content is sanitized, but the number of padded slots
    can affect training statistics. Evaluation excludes all padded keys/outputs.
    """

    def __init__(self, hidden_dim=256, horizon=48, feature_multiplier=64,
                 decoder_dim=32, pool='entmax', interaction=True, ball_node=True,
                 decoder='direct', gate=True):
        super().__init__()
        for name, value in (('hidden_dim', hidden_dim), ('horizon', horizon),
                            ('feature_multiplier', feature_multiplier), ('decoder_dim', decoder_dim)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f'{name} must be a positive integer')
        if pool not in ('entmax', 'softmax'):
            raise ValueError('pool must be entmax or softmax')
        if decoder not in ('direct', 'increments'):
            raise ValueError('decoder must be direct or increments')
        for name, value in (('interaction', interaction), ('ball_node', ball_node), ('gate', gate)):
            if not isinstance(value, bool):
                raise ValueError(f'{name} must be boolean')
        self.hidden_dim, self.horizon, self.decoder_dim = hidden_dim, horizon, decoder_dim
        self.interaction, self.ball_node, self.decoder = interaction, ball_node, decoder
        self.dynamic_columns = (0, 1, 2, 3, 8, 9) if ball_node else tuple(range(10))
        self.static_columns = (0, 1, 2, 3, 4, 5, 6, 7, 10, 11) if ball_node else tuple(range(12))
        dynamic_dim, static_dim = len(self.dynamic_columns), len(self.static_columns)
        self.sequence_stem = _SequenceStem(dynamic_dim, feature_multiplier)
        self.feature_stem = nn.Sequential(
            nn.Conv1d(static_dim, feature_multiplier, kernel_size=1, bias=False),
            nn.BatchNorm1d(feature_multiplier), nn.SiLU(),
        )
        self.merge_layer = nn.Sequential(
            nn.Conv1d((dynamic_dim + 1) * feature_multiplier, hidden_dim, kernel_size=1, bias=False),
            nn.BatchNorm1d(hidden_dim), _ResBlock(hidden_dim, kernel_size=1),
            _ResBlock(hidden_dim, kernel_size=1), nn.BatchNorm1d(hidden_dim),
        )
        self.context_pool = _SelectivePool(hidden_dim, pool) if interaction else None
        self.ball_encoder = (nn.Sequential(nn.Linear(2, hidden_dim), nn.SiLU(), nn.LayerNorm(hidden_dim))
                             if interaction and ball_node else None)
        self.context_projection = nn.Linear(hidden_dim, hidden_dim, bias=False) if interaction else None
        self.context_gate = nn.Linear(2 * hidden_dim, hidden_dim) if interaction and gate else None
        if self.context_gate is not None:
            # Initially cautious context use; gate and projection both remain trainable.
            nn.init.constant_(self.context_gate.bias, -2.0)
        self.pred_sequence_layer = nn.Sequential(nn.Conv1d(hidden_dim, horizon * decoder_dim, kernel_size=1))
        self.head = _Head(decoder_dim)

    def _clean_batch(self, batch):
        dynamic = batch['dynamic']
        if dynamic.ndim != 4 or dynamic.shape[2:] != (20, 10) or min(dynamic.shape[:2]) < 1:
            raise ValueError('dynamic must have shape [B,P,20,10] with B,P > 0')
        b, p = dynamic.shape[:2]
        shapes = {'static': (b, p, 12), 'player_mask': (b, p), 'history_mask': (b, 20),
                  'positions': (b, p, 20, 2), 'velocities': (b, p, 20, 2),
                  'orientation': (b, p, 20, 2), 'ball': (b, 2),
                  'target_mean': (2,), 'target_std': (2,)}
        for name, shape in shapes.items():
            if batch[name].shape != shape:
                raise ValueError(f'{name} must have shape {shape}')
        for name in ('player_mask', 'history_mask'):
            if batch[name].dtype != torch.bool or batch[name].device != dynamic.device:
                raise ValueError(f'{name} must be boolean on the dynamic device')
        for name in ('dynamic', 'static', 'positions', 'velocities', 'orientation', 'ball'):
            if not batch[name].is_floating_point() or batch[name].device != dynamic.device:
                raise ValueError(f'{name} must be floating point on the dynamic device')
        for name in ('target_mean', 'target_std'):
            if not batch[name].is_floating_point() or not torch.isfinite(batch[name]).all():
                raise ValueError(f'{name} must be finite floating point')
        if not (batch['target_std'] > 0).all():
            raise ValueError('target_std must be positive')
        mask = batch['player_mask'] & batch['history_mask'].any(1, keepdim=True)
        valid = mask[:, :, None] & batch['history_mask'][:, None, :]
        clean = {'dynamic': dynamic[..., self.dynamic_columns].masked_fill(~valid[..., None], 0.0),
                 'static': batch['static'][..., self.static_columns].masked_fill(~mask[..., None], 0.0)}
        if self.interaction:
            for name in ('positions', 'velocities', 'orientation'):
                clean[name] = batch[name].masked_fill(~valid[..., None], 0.0)
        if self.ball_encoder is not None:
            clean['ball'] = batch['ball'].masked_fill(~mask.any(1)[:, None], 0.0)
        for name, value in clean.items():
            if not torch.isfinite(value).all():
                raise ValueError(f'Nonfinite valid {name} input')
        return clean, mask

    def _fuse_context(self, target, context):
        """Null context is an exact identity, including when the gate is enabled."""
        update = self.context_projection(context)
        if self.context_gate is not None:
            update = self.context_gate(torch.cat((target, context), dim=-1)).sigmoid() * update
        return target + update

    def forward(self, batch: Mapping[str, Tensor]) -> dict[str, Tensor]:
        clean, mask = self._clean_batch(batch)
        dynamic, static = clean['dynamic'], clean['static']
        b, p = dynamic.shape[:2]
        dynamic = dynamic.permute(0, 1, 3, 2).reshape(b * p, len(self.dynamic_columns), 20)
        dynamic = self.sequence_stem(dynamic)[:, :, -1:]
        static = self.feature_stem(static.reshape(b * p, len(self.static_columns), 1))
        target = self.merge_layer(torch.cat((dynamic, static), dim=1)).reshape(b, p, self.hidden_dim)
        target = target.masked_fill(~mask[..., None], 0.0)
        state = target
        if self.context_pool is not None:
            # Physical geometry is used only once, at the last observed frame.
            clock = torch.arange(20, device=dynamic.device)[None, :].expand(b, -1)
            last = clock.masked_fill(~batch['history_mask'], -1).amax(1).clamp_min(0)
            geometry = {name: clean[name].gather(2, last[:, None, None, None].expand(b, p, 1, 2)).squeeze(2)
                        for name in ('positions', 'velocities', 'orientation')}
            nodes, node_mask = target, mask
            if self.ball_encoder is not None:
                center = clean['ball'].new_tensor([60.0, 26.65])
                ball_state = self.ball_encoder((clean['ball'] - center) / 25.0)
                ball_mask = mask.any(1, keepdim=True)
                ball_state = ball_state.masked_fill(~ball_mask, 0.0)
                nodes = torch.cat((target, ball_state[:, None]), dim=1)
                node_mask = torch.cat((mask, ball_mask), dim=1)
                geometry['positions'] = torch.cat((geometry['positions'], clean['ball'][:, None]), dim=1)
                for name in ('velocities', 'orientation'):
                    geometry[name] = torch.cat((geometry[name], geometry[name].new_zeros(b, 1, 2)), dim=1)
            context, _ = self.context_pool(target, nodes, geometry['positions'], geometry['velocities'],
                                            geometry['orientation'], mask, node_mask)
            state = self._fuse_context(target, context).masked_fill(~mask[..., None], 0.0)
        decoded = self.pred_sequence_layer(state.reshape(b * p, self.hidden_dim, 1))
        outputs = self.head(decoded.reshape(b * p, self.decoder_dim, self.horizon))
        names = ('mean', 'raw_variance', 'auxiliary_mean', 'auxiliary_raw_variance')
        output = {name: value.reshape(b, p, -1, self.horizon).permute(0, 1, 3, 2).contiguous()
                  for name, value in zip(names, outputs)}
        if self.decoder == 'increments':
            # Stable FP32 accumulation under CUDA autocast. Head means are
            # uncentered std-unit increments in this control, not centered targets.
            std = batch['target_std'].to(device=dynamic.device, dtype=torch.float32)
            mean = batch['target_mean'].to(device=dynamic.device, dtype=torch.float32)
            displacement = output['mean'].float().cumsum(2) * std
            output['mean'] = (displacement - mean) / std
        return {name: value.masked_fill(~mask[:, :, None, None], 0.0) for name, value in output.items()}
