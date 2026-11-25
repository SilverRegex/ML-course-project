"""Target-specific reconstruction inspired by Takoi's fourth-place writeup.

Shared temporal/spatial encoders run once per play. Each real player supplies
its own query and sparse context pool; histories are not replicated per target.
This is a described-architecture reconstruction, not the author's full code.
"""

import math
from collections.abc import Mapping

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class _Entmax15(torch.autograd.Function):
    """Exact sorted-threshold alpha=1.5 entmax with its support-aware Jacobian."""

    @staticmethod
    def forward(ctx, logits, mask, dim):
        # Accumulate half-precision thresholds in float32. Invalid keys are
        # excluded from moments, rather than squaring an infinite sentinel.
        dtype = logits.dtype
        scores = logits.float() if dtype in (torch.float16, torch.bfloat16) else logits
        maximum = scores.masked_fill(~mask, -torch.inf).amax(dim=dim, keepdim=True)
        maximum = maximum.masked_fill(~mask.any(dim=dim, keepdim=True), 0.0)
        z = (scores.masked_fill(~mask, 0.0) - maximum) / 2.0
        sorted_z, indices = z.masked_fill(~mask, -torch.inf).sort(dim=dim, descending=True)
        sorted_mask = mask.gather(dim, indices)
        sorted_z = sorted_z.masked_fill(~sorted_mask, 0.0)
        shape = [1] * scores.ndim
        shape[dim] = scores.shape[dim]
        rho = torch.arange(1, scores.shape[dim] + 1, device=scores.device,
                           dtype=scores.dtype).reshape(shape)
        mean = sorted_z.cumsum(dim) / rho
        mean_square = sorted_z.square().cumsum(dim) / rho
        variance_sum = (rho * (mean_square - mean.square())).clamp_min(0.0)
        delta = ((1.0 - variance_sum) / rho).clamp_min(0.0)
        threshold = mean - delta.sqrt()
        support = sorted_mask & (threshold <= sorted_z)
        size = support.sum(dim, keepdim=True).clamp_min(1)
        tau = threshold.gather(dim, size - 1)
        probability = (z - tau).clamp_min(0.0).square().masked_fill(~mask, 0.0)
        ctx.save_for_backward(probability)
        ctx.dim = dim
        ctx.input_dtype = dtype
        return probability.to(dtype)

    @staticmethod
    def backward(ctx, gradient):
        (probability,) = ctx.saved_tensors
        root = probability.sqrt()
        weighted = gradient.to(root.dtype) * root
        denominator = root.sum(ctx.dim, keepdim=True).clamp_min(torch.finfo(root.dtype).tiny)
        correction = weighted.sum(ctx.dim, keepdim=True) / denominator
        return (weighted - correction * root).to(ctx.input_dtype), None, None


def entmax15(logits: Tensor, mask: Tensor | None = None, dim: int = -1) -> Tensor:
    """Masked alpha=1.5 entmax; fully masked rows return zero, not NaN.

    The distribution has exact zeros outside its selected support. ``mask``
    broadcasts to logits and uses True for eligible keys. Only the active
    probabilities enter the backward Jacobian; no extra package is required.
    """
    if not logits.is_floating_point() or logits.ndim == 0:
        raise ValueError('entmax15 requires floating-point logits with at least one dimension')
    dim %= logits.ndim
    if logits.shape[dim] == 0:
        raise ValueError('entmax15 requires at least one key')
    if mask is None:
        mask = torch.ones_like(logits, dtype=torch.bool)
    elif mask.dtype != torch.bool or mask.device != logits.device:
        raise ValueError('entmax15 mask must be boolean on the logits device')
    mask = torch.broadcast_to(mask, logits.shape)
    return _Entmax15.apply(logits, mask, dim)


class _TemporalSpatialBlock(nn.Module):
    """Masked per-player GRU followed by a per-frame spatial Transformer."""

    def __init__(self, hidden_dim, heads, dropout):
        super().__init__()
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.temporal_norm = nn.LayerNorm(hidden_dim)
        self.spatial_norm = nn.LayerNorm(hidden_dim)
        self.attention = nn.MultiheadAttention(hidden_dim, heads, dropout=dropout, batch_first=True)
        self.feedforward_norm = nn.LayerNorm(hidden_dim)
        self.feedforward = nn.Sequential(
            nn.Linear(hidden_dim, 4 * hidden_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(4 * hidden_dim, hidden_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, players, ball_state, lengths, frame_mask, player_mask):
        batch_size, count, frames, width = players.shape
        packed = pack_padded_sequence(
            players.reshape(batch_size * count, frames, width),
            lengths.clamp_min(1).repeat_interleave(count).cpu(),
            batch_first=True, enforce_sorted=False,
        )
        recurrent, _ = self.gru(packed)
        recurrent, _ = pad_packed_sequence(recurrent, batch_first=True, total_length=frames)
        players = self.temporal_norm(players + self.dropout(recurrent.reshape_as(players)))
        valid = player_mask[:, :, None] & frame_mask[:, None, :]
        players = players.masked_fill(~valid[..., None], 0.0)
        if ball_state is not None:
            # Fresh constant landing-point anchor in every block. Its spatial
            # output is discarded; it has no motion history or recurrent state.
            anchor = ball_state[:, None, None, :].expand(-1, 1, frames, -1)
            nodes = torch.cat((players, anchor), dim=1)
            ball_valid = player_mask.any(dim=1, keepdim=True)[:, :, None] & frame_mask[:, None, :]
            valid = torch.cat((valid, ball_valid), dim=1)
        else:
            nodes = players
        nodes = nodes.permute(0, 2, 1, 3).reshape(batch_size * frames, -1, width)
        valid = valid.transpose(1, 2).reshape(batch_size * frames, -1)
        nodes = nodes.masked_fill(~valid[..., None], 0.0)
        safe_keys = valid.clone()
        safe_keys[:, 0] |= ~valid.any(dim=1)
        normalized = self.spatial_norm(nodes)
        context, _ = self.attention(normalized, normalized, normalized,
                                    key_padding_mask=~safe_keys, need_weights=False)
        nodes = nodes + self.dropout(context)
        nodes = nodes + self.dropout(self.feedforward(self.feedforward_norm(nodes)))
        nodes = nodes.masked_fill(~valid[..., None], 0.0)
        return nodes.reshape(batch_size, frames, -1, width)[:, :, :count].permute(0, 2, 1, 3)


class _TargetPool(nn.Module):
    """One learned query per target plus a compact target-to-node geometry bias."""

    def __init__(self, hidden_dim, sparse):
        super().__init__()
        self.query = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.key = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.value = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.geometry = nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, 1))
        self.sparse = sparse

    def forward(self, targets, nodes, positions, velocities, orientation, node_mask, target_mask):
        count = targets.shape[1]
        relative_position = (positions[:, None, :, :] - positions[:, :count, None, :]) / 25.0
        relative_velocity = (velocities[:, None, :, :] - velocities[:, :count, None, :]) / 10.0
        facing = orientation[:, :count, None, :]
        along = (relative_position * facing).sum(-1, keepdim=True)
        across = relative_position[..., 0:1] * facing[..., 1:2] - relative_position[..., 1:2] * facing[..., 0:1]
        alignment = (orientation[:, None, :, :] * facing).sum(-1, keepdim=True)
        geometry = torch.cat((relative_position, relative_velocity,
                              relative_position.square().sum(-1, keepdim=True),
                              along, across, alignment), dim=-1)
        scores = self.query(targets) @ self.key(nodes).transpose(1, 2) / math.sqrt(targets.shape[-1])
        scores = scores + self.geometry(geometry).squeeze(-1)
        eligible = node_mask[:, None, :] & target_mask[:, :, None]
        if self.sparse:
            weights = entmax15(scores, eligible)
        else:
            safe_scores = scores.masked_fill(~eligible, -torch.inf)
            safe_scores = torch.where(eligible.any(-1, keepdim=True), safe_scores, 0.0)
            weights = safe_scores.softmax(-1).masked_fill(~eligible, 0.0)
        return weights @ self.value(nodes), weights


class TargetInteractionModel(nn.Module):
    """Predict each real player's normalized displacement with its own context.

    Required batch tensors: dynamic[B,P,20,10], static[B,P,12] in archived
    champion scales; boolean player_mask[B,P], history_mask[B,20]; canonical
    positions[B,P,20,2] in yards, velocities in yards/s, orientation unit x/y;
    ball[B,2] in yards; target_mean[2], target_std[2] in yards. False history
    entries are missing observations and are skipped in chronological order.
    Entirely empty histories/plays produce zero masked outputs.

    Output mean/raw_variance[B,P,H,2] and auxiliary_mean/auxiliary_raw_variance
    [B,P,H,4]. Increment heads use target-standard-deviation units with NO
    centering. Mean normalizes the cumulative physical displacement once.
    Auxiliary heads separately predict normalized champion first/second frame
    differences; they are not derivatives of mean. Raw variances are untouched
    logits for the caller's positive Gaussian variance transform.

    prediction_horizon=None retains the original full-horizon numerical path.
    prediction_horizon=34 decodes frames 1..34 and repeats each head's final
    output through H. Mean accumulates in float32 only on the capped path.
    This changes predictions, never the caller's labels or supervision masks.
    """

    def __init__(self, hidden_dim=128, layers=4, heads=4, horizon=48, dropout=0.05,
                 ball_node=True, sparse_pool=True, prediction_horizon=None):
        super().__init__()
        for name, value in (('hidden_dim', hidden_dim), ('layers', layers),
                            ('heads', heads), ('horizon', horizon)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        if hidden_dim % heads:
            raise ValueError('hidden_dim must be divisible by heads')
        if not math.isfinite(dropout) or not 0 <= dropout < 1:
            raise ValueError('dropout must be in [0, 1)')
        if prediction_horizon is not None and (
                type(prediction_horizon) is not int or not 1 <= prediction_horizon <= horizon):
            raise ValueError('prediction_horizon must be an integer in [1,horizon] or None')
        self.horizon = horizon
        self.prediction_horizon = horizon if prediction_horizon is None else prediction_horizon
        self.ball_node = ball_node
        self.dynamic_columns = (0, 1, 2, 3, 8, 9) if ball_node else tuple(range(10))
        self.static_columns = (0, 1, 2, 3, 4, 5, 6, 7, 10, 11) if ball_node else tuple(range(12))
        self.dynamic_encoder = nn.Linear(len(self.dynamic_columns), hidden_dim)
        self.static_encoder = nn.Linear(len(self.static_columns), hidden_dim)
        self.motion_encoder = nn.Linear(6, hidden_dim)
        self.input_norm = nn.LayerNorm(hidden_dim)
        self.ball_encoder = nn.Sequential(nn.Linear(2, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim)) if ball_node else None
        # Type marker for the single fixed ball node, never a player/slot ID.
        self.ball_type = nn.Parameter(torch.zeros(hidden_dim)) if ball_node else None
        self.blocks = nn.ModuleList([_TemporalSpatialBlock(hidden_dim, heads, dropout) for _ in range(layers)])
        self.target_pool = _TargetPool(hidden_dim, sparse_pool)
        self.decoder_input = nn.Sequential(nn.Linear(2 * hidden_dim, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim))
        self.forecast_embedding = nn.Embedding(horizon, hidden_dim)
        self.decoder_conv = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, 3, padding=1), nn.GELU(), nn.Dropout(dropout),
            nn.Conv1d(hidden_dim, hidden_dim, 3, padding=1),
        )
        self.decoder_mlp = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim),
                                         nn.GELU(), nn.Dropout(dropout))
        self.increment_head = nn.Linear(hidden_dim, 2)
        self.raw_variance_head = nn.Linear(hidden_dim, 2)
        self.auxiliary_mean_head = nn.Linear(hidden_dim, 4)
        self.auxiliary_raw_variance_head = nn.Linear(hidden_dim, 4)

    def _check_batch(self, batch):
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
            value = batch[name]
            if not value.is_floating_point() or not torch.isfinite(value).all():
                raise ValueError(f'{name} must be finite floating point')
        if not (batch['target_std'] > 0).all():
            raise ValueError('target_std must be positive')

    def forward(self, batch: Mapping[str, Tensor]) -> dict[str, Tensor]:
        self._check_batch(batch)
        dynamic = batch['dynamic'][..., self.dynamic_columns]
        static = batch['static'][..., self.static_columns]
        history_mask = batch['history_mask']
        player_mask = batch['player_mask'] & history_mask.any(dim=1, keepdim=True)
        valid = player_mask[:, :, None] & history_mask[:, None, :]
        dynamic = dynamic.masked_fill(~valid[..., None], 0.0)
        static = static.masked_fill(~player_mask[..., None], 0.0)
        geometry = {name: batch[name].masked_fill(~valid[..., None], 0.0)
                    for name in ('positions', 'velocities', 'orientation')}
        for name, value in {'dynamic': dynamic, 'static': static, **geometry}.items():
            if not torch.isfinite(value).all():
                raise ValueError(f'Nonfinite valid {name} input')
        b, p, frames = dynamic.shape[:3]
        center = dynamic.new_tensor([60.0, 26.65])
        motion = torch.cat(((geometry['positions'] - center) / 25.0,
                            geometry['velocities'] / 10.0, geometry['orientation']), dim=-1)
        players = self.input_norm(self.dynamic_encoder(dynamic) + self.motion_encoder(motion)
                                  + self.static_encoder(static)[:, :, None, :])
        players = players.masked_fill(~valid[..., None], 0.0)
        # Stable compaction skips masked frames in every GRU block, including
        # internal gaps. No recurrent state is advanced for absent observations.
        order = (~history_mask).to(torch.int64).argsort(dim=1, stable=True)
        players = players.gather(2, order[:, None, :, None].expand(b, p, frames, players.shape[-1]))
        lengths = history_mask.sum(dim=1)
        frame_mask = torch.arange(frames, device=dynamic.device)[None, :] < lengths[:, None]
        ball_state = None
        if self.ball_encoder is not None:
            ball_valid = player_mask.any(dim=1)
            ball = batch['ball'].masked_fill(~ball_valid[:, None], 0.0)
            if not torch.isfinite(ball).all():
                raise ValueError('Nonfinite valid ball input')
            ball_state = self.ball_encoder((ball - center) / 25.0) + self.ball_type
            ball_state = ball_state.masked_fill(~ball_valid[:, None], 0.0)
        for block in self.blocks:
            players = block(players, ball_state, lengths, frame_mask, player_mask)
        latest = (lengths - 1).clamp_min(0)
        targets = players.gather(2, latest[:, None, None, None].expand(b, p, 1, players.shape[-1])).squeeze(2)
        latest_original = order.gather(1, latest[:, None]).squeeze(1)
        last_geometry = {name: value.gather(2, latest_original[:, None, None, None].expand(b, p, 1, 2)).squeeze(2)
                         for name, value in geometry.items()}
        nodes, node_mask = targets, player_mask
        if ball_state is not None:
            nodes = torch.cat((nodes, ball_state[:, None, :]), dim=1)
            node_mask = torch.cat((player_mask, player_mask.any(1, keepdim=True)), dim=1)
            last_geometry['positions'] = torch.cat((last_geometry['positions'], ball[:, None, :]), dim=1)
            for name in ('velocities', 'orientation'):
                last_geometry[name] = torch.cat((last_geometry[name], dynamic.new_zeros(b, 1, 2)), dim=1)
        context, _ = self.target_pool(targets, nodes, last_geometry['positions'], last_geometry['velocities'],
                                      last_geometry['orientation'], node_mask, player_mask)
        state = self.decoder_input(torch.cat((targets, context), dim=-1))
        capped = self.prediction_horizon < self.horizon
        embedding = (self.forecast_embedding.weight[:self.prediction_horizon] if capped
                     else self.forecast_embedding.weight)
        forecast = state.reshape(b * p, 1, -1) + embedding[None, :, :]
        decoded = forecast + self.decoder_conv(forecast.transpose(1, 2)).transpose(1, 2)
        decoded = self.decoder_mlp(decoded).reshape(b, p, self.prediction_horizon, -1)
        std = batch['target_std'].to(device=dynamic.device, dtype=dynamic.dtype)
        mean = batch['target_mean'].to(device=dynamic.device, dtype=dynamic.dtype)
        # Increment units are std yards, not centered displacement targets.
        # Subtract the target mean exactly once, after physical accumulation.
        increments = self.increment_head(decoded)
        if capped:
            # Keep the full-horizon branch bit-for-bit compatible with saved runs.
            # On the new control accumulate before repeating the final POSITION.
            dtype = torch.float64 if increments.dtype == torch.float64 else torch.float32
            with torch.autocast(device_type=dynamic.device.type, enabled=False):
                displacement = increments.to(dtype).cumsum(dim=2) * std.to(dtype)
                normalized = (displacement - mean.to(dtype)) / std.to(dtype)
        else:
            displacement = increments.cumsum(dim=2) * std
            normalized = (displacement - mean) / std
        output = {'mean': normalized,
                  'raw_variance': self.raw_variance_head(decoded),
                  'auxiliary_mean': self.auxiliary_mean_head(decoded),
                  'auxiliary_raw_variance': self.auxiliary_raw_variance_head(decoded)}
        if capped:
            # Repeat logits/auxiliary estimates for the shared interface; their
            # interpretation beyond the cap is a declared reconstruction choice.
            output = {name: torch.cat((value, value[:, :, -1:].expand(
                -1, -1, self.horizon - self.prediction_horizon, -1)), dim=2)
                      for name, value in output.items()}
        return {name: value.masked_fill(~player_mask[:, :, None, None], 0.0)
                for name, value in output.items()}
