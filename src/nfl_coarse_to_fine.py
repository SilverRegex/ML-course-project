"""Writeup reconstruction of WOOSUNG YOON's 23rd-place coarse-to-fine GRU.

Architecture inspiration: https://www.kaggle.com/competitions/
nfl-big-data-bowl-2026-prediction/writeups/gru-solution
No loss, target labels, sampling or competition-score claim is embedded here.
"""

from collections.abc import Mapping
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class _LinearInterpolation(nn.Module):
    """Fixed align-corners interpolation with a matrix-multiply backward."""

    def __init__(self, source_knots: int, output_knots: int):
        super().__init__()
        if source_knots < 1 or output_knots < 1:
            raise ValueError('Interpolation knot counts must be positive')
        # Construct on CPU in float64 once; buffers follow the model device/dtype.
        # A single output knot selects the first source knot, as align_corners does.
        coordinate = torch.arange(output_knots, dtype=torch.float64)
        coordinate *= (source_knots - 1) / max(1, output_knots - 1)
        lower = coordinate.floor().long().clamp_max(source_knots - 1)
        upper = (lower + 1).clamp_max(source_knots - 1)
        fraction = coordinate - lower
        weight = torch.zeros(output_knots, source_knots, dtype=torch.float64)
        rows = torch.arange(output_knots)
        weight[rows, lower] = 1 - fraction
        weight[rows, upper] += fraction
        weight[0].zero_()
        weight[0, 0] = 1
        if output_knots > 1:
            weight[-1].zero_()
            weight[-1, -1] = 1
        # Derived constants keep existing parameter/state-dict keys compatible.
        self.register_buffer('weight', weight, persistent=False)

    def forward(self, path: Tensor) -> Tensor:
        weight = self.weight.to(dtype=path.dtype)
        return F.linear(path.transpose(1, 2), weight).transpose(1, 2)


class _TrajectoryLevel(nn.Module):
    """Predict future control-point displacements or residuals in yards."""

    def __init__(self, hidden_dim: int, points: int, dropout: float):
        super().__init__()
        self.points = points
        self.network = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, points * 2),
        )

    def forward(self, context: Tensor) -> Tensor:
        future = self.network(context).reshape(-1, self.points, 2)
        return torch.cat((future.new_zeros(future.shape[0], 1, 2), future), dim=1)


class CoarseToFineModel(nn.Module):
    """Encode masked histories, attend to neighbors, refine anchored trajectories.

    Required batch fields:
      dynamic [B,P,20,10], static [B,P,12]: already scaled champion inputs.
      player_mask [B,P], history_mask [B,20]: bool, True means observed.
      positions, velocities, orientation [B,P,20,2]: canonical x/y in yards,
          yards/second, and unit orientation vectors respectively.
      ball [B,2]: canonical landing coordinates in yards.
      target_mean, target_std [2]: archived displacement statistics in yards;
          their original estimation provenance is unknown.

    Outputs mean/raw_variance [B,P,H,2] and auxiliary_mean/
    auxiliary_raw_variance [B,P,H,4]. Mean is (displacement_yards - mean)/std;
    raw variances are unconstrained in standardized coordinates. Auxiliary heads
    directly predict the external runner's standardized first/second differences.
    The external loss applies softplus and the variance floor. Invalid players
    return zero in every head. Extra batch fields (including labels) are ignored.

    neighbor_gate=False retains attention with unit gate; hierarchical=False
    predicts the full anchored path in one level. Player order carries no meaning.
    """

    def __init__(self, hidden_dim=128, layers=2, heads=4, horizon=48,
                 dropout=0.05, neighbor_gate=True, hierarchical=True):
        super().__init__()
        for name, value in dict(hidden_dim=hidden_dim, layers=layers,
                                heads=heads, horizon=horizon).items():
            if type(value) is not int or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        if hidden_dim % heads:
            raise ValueError('hidden_dim must be divisible by heads')
        if not 0 <= dropout < 1:
            raise ValueError('dropout must be in [0, 1)')
        if type(neighbor_gate) is not bool or type(hierarchical) is not bool:
            raise ValueError('neighbor_gate and hierarchical must be bool')
        self.hidden_dim, self.heads, self.horizon = hidden_dim, heads, horizon
        self.neighbor_gate, self.hierarchical = neighbor_gate, hierarchical
        self.input_projection = nn.Sequential(nn.Linear(10, hidden_dim), nn.GELU())
        self.temporal_encoder = nn.GRU(
            hidden_dim, hidden_dim, num_layers=layers, batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        # Each ego has different keys/values because neighbor geometry is relative.
        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.key = nn.Linear(hidden_dim + 6, hidden_dim)
        self.value = nn.Linear(hidden_dim + 6, hidden_dim)
        self.attention_output = nn.Linear(hidden_dim, hidden_dim)
        self.gate = nn.Linear(2 * hidden_dim, hidden_dim) if neighbor_gate else None
        self.attention_dropout = nn.Dropout(dropout)
        self.pool_query = nn.Parameter(torch.randn(hidden_dim) / math.sqrt(hidden_dim))
        self.pool_key = nn.Linear(hidden_dim, hidden_dim)
        # 12 static features + ball-relative xy + velocity xy + orientation xy.
        self.static_encoder = nn.Sequential(nn.Linear(18, hidden_dim), nn.GELU())
        self.context_projection = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim), nn.GELU(),
            nn.LayerNorm(hidden_dim), nn.Dropout(dropout),
        )
        self.level_sizes = tuple(max(1, math.ceil(horizon / divisor))
                                 for divisor in (8, 4, 2, 1)) if hierarchical else (horizon,)
        self.trajectory_levels = nn.ModuleList(
            _TrajectoryLevel(hidden_dim, size, dropout) for size in self.level_sizes
        )
        self.interpolation = nn.ModuleList(
            _LinearInterpolation(source + 1, output + 1)
            for source, output in zip(self.level_sizes[:-1], self.level_sizes[1:])
        )
        self.forecast_embedding = nn.Embedding(horizon, hidden_dim)
        self.output_features = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU())
        self.raw_variance_head = nn.Linear(hidden_dim, 2)
        self.auxiliary_mean_head = nn.Linear(hidden_dim, 4)
        self.auxiliary_raw_variance_head = nn.Linear(hidden_dim, 4)

    def _inputs(self, batch):
        dynamic = batch['dynamic']
        if dynamic.ndim != 4 or dynamic.shape[2:] != (20, 10) or min(dynamic.shape[:2]) < 1:
            raise ValueError('dynamic must have shape [B,P,20,10] with B,P > 0')
        b, p = dynamic.shape[:2]
        player, history = batch['player_mask'], batch['history_mask']
        for name, value, shape in (('player_mask', player, (b, p)),
                                   ('history_mask', history, (b, 20))):
            if value.shape != shape or value.dtype != torch.bool or value.device != dynamic.device:
                raise ValueError(f'{name} must be bool with shape {shape} on the input device')
        if (player.any(dim=1) & ~history.any(dim=1)).any():
            raise ValueError('Every nonempty play needs at least one observed history frame')
        observed = player[:, :, None] & history[:, None, :]
        clean = {}
        fields = [('dynamic', (b, p, 20, 10), observed),
                  ('static', (b, p, 12), player),
                  ('positions', (b, p, 20, 2), observed),
                  ('velocities', (b, p, 20, 2), observed),
                  ('orientation', (b, p, 20, 2), observed),
                  ('ball', (b, 2), player.any(dim=1))]
        for name, shape, mask in fields:
            value = batch[name]
            if (value.shape != shape or not value.is_floating_point() or
                    value.device != dynamic.device or value.dtype != dynamic.dtype):
                raise ValueError(f'{name} must have shape {shape} and the input floating dtype/device')
            if not torch.isfinite(value[mask]).all():
                raise ValueError(f'{name} has nonfinite observed values')
            # Mask before differences, projection or multiplication: 0 * NaN is NaN.
            clean[name] = value.masked_fill(~mask.unsqueeze(-1), 0)
        for name in ('target_mean', 'target_std'):
            value = batch[name]
            if (value.shape != (2,) or not value.is_floating_point() or
                    value.device != dynamic.device or value.dtype != dynamic.dtype or
                    not torch.isfinite(value).all()):
                raise ValueError(f'{name} must be finite [2] with the input floating dtype/device')
            clean[name] = value
        if not (clean['target_std'] > 0).all():
            raise ValueError('target_std must be strictly positive')
        return clean, player, history, observed

    def _encode_history(self, dynamic, player, history):
        b, p, t, _ = dynamic.shape
        active = player.flatten().nonzero(as_tuple=True)[0]
        sequence = dynamic.new_zeros(b * p, t, self.hidden_dim)
        if active.numel():
            # Compact observed frames chronologically, including left padding or gaps.
            valid = history[:, None, :].expand(b, p, t).reshape(b * p, t)[active]
            lengths = valid.sum(dim=1)
            order = torch.arange(t, device=dynamic.device).expand_as(valid)
            order = order.masked_fill(~valid, t).argsort(dim=1, stable=True)
            selected = dynamic.reshape(b * p, t, 10)[active]
            compact = selected.gather(1, order[:, :, None].expand(-1, -1, 10))
            packed = pack_padded_sequence(self.input_projection(compact), lengths.cpu(),
                                          batch_first=True, enforce_sorted=False)
            encoded, _ = self.temporal_encoder(packed)
            encoded, _ = pad_packed_sequence(encoded, batch_first=True, total_length=t)
            rank = (valid.long().cumsum(dim=1) - 1).clamp_min(0)
            aligned = encoded.gather(1, rank[:, :, None].expand(-1, -1, self.hidden_dim))
            aligned = aligned.masked_fill(~valid[:, :, None], 0)
            # Autocast can return half/bfloat16 GRU states for float32 inputs.
            # CUDA index_copy requires identical dtypes; the cast retains autograd.
            sequence = sequence.index_copy(0, active, aligned.to(sequence.dtype))
        return sequence.reshape(b, p, t, self.hidden_dim)

    def _neighbor_context(self, temporal, clean, player, history):
        """Factor linear pair projections without constructing [B,T,P,P,C].

        For each head, k_ij = A_k z_j + G_k r_ij + b_k. Contract the
        six geometry channels into the query before forming pair scores.
        For values, aggregate geometry before applying G_v. The same dropped
        attention weights multiply both value terms, including the bias in
        A_v z_j + b_v; after dropout their sum need not be one.
        """
        b, p, t, width = temporal.shape
        temporal = temporal.permute(0, 2, 1, 3)  # [B,T,P,C]
        position = clean['positions'].permute(0, 2, 1, 3)
        velocity = clean['velocities'].permute(0, 2, 1, 3)
        orientation = clean['orientation'].permute(0, 2, 1, 3)
        relative = torch.cat(((position[:, :, None] - position[:, :, :, None]) / 20.0,
                              (velocity[:, :, None] - velocity[:, :, :, None]) / 10.0,
                              orientation[:, :, None].expand(-1, -1, p, -1, -1)), dim=-1)
        head_width = width // self.heads
        query = self.query(temporal).reshape(b, t, p, self.heads, head_width)
        # Retain the original Linear parameter shapes and checkpoint names.
        key = F.linear(temporal, self.key.weight[:, :width], self.key.bias)
        key = key.reshape(b, t, p, self.heads, head_width)
        geometry_key = self.key.weight[:, width:].reshape(self.heads, head_width, 6)
        geometry_query = torch.einsum('btihd,hdg->btihg', query, geometry_key)
        score = (torch.einsum('btihd,btjhd->bthij', query, key) +
                 torch.einsum('btihg,btijg->bthij', geometry_query, relative)) / math.sqrt(head_width)
        valid = (player[:, None, :, None] & player[:, None, None, :] &
                 history[:, :, None, None] &
                 ~torch.eye(p, device=temporal.device, dtype=torch.bool)[None, None])
        has_neighbor = valid.any(dim=-1)
        score = score.masked_fill(~valid[:, :, None], -torch.inf)
        score = torch.where(has_neighbor[:, :, None, :, None], score, 0.0)
        weight = score.softmax(dim=-1).masked_fill(~valid[:, :, None], 0)
        weight = self.attention_dropout(weight)
        value = F.linear(temporal, self.value.weight[:, :width], self.value.bias)
        value = value.reshape(b, t, p, self.heads, head_width)
        geometry_value = self.value.weight[:, width:].reshape(self.heads, head_width, 6)
        weighted_geometry = torch.einsum('bthij,btijg->btihg', weight, relative)
        context = (torch.einsum('bthij,btjhd->btihd', weight, value) +
                   torch.einsum('btihg,hdg->btihd', weighted_geometry, geometry_value))
        context = self.attention_output(context.reshape(b, t, p, width))
        context = context.masked_fill(~has_neighbor[:, :, :, None], 0)
        if self.gate is not None:
            context = context * torch.sigmoid(self.gate(torch.cat((temporal, context), dim=-1)))
        return context.permute(0, 2, 1, 3)

    def decode_displacement(self, context: Tensor) -> Tensor:
        """Return [N,H+1,2] in yards, including exact zero at observation time 0.

        Each residual has a fixed zero initial knot. Interpolation includes both
        endpoints, so the time-0 anchor survives every refinement (and H=1).
        """
        path = None
        for index, level in enumerate(self.trajectory_levels):
            residual = level(context)
            if path is None:
                path = residual
            else:
                path = self.interpolation[index - 1](path) + residual
        return path

    def forward(self, batch: Mapping[str, Tensor]) -> dict[str, Tensor]:
        clean, player, history, observed = self._inputs(batch)
        temporal = self._encode_history(clean['dynamic'], player, history)
        fused = temporal + self._neighbor_context(temporal, clean, player, history)
        score = (self.pool_key(fused) * self.pool_query).sum(dim=-1) / math.sqrt(self.hidden_dim)
        score = score.masked_fill(~observed, -torch.inf)
        score = torch.where(player[:, :, None], score, 0.0)
        weight = score.softmax(dim=-1).masked_fill(~observed, 0)
        pooled = (fused * weight[:, :, :, None]).sum(dim=2)
        last = torch.arange(20, device=history.device).expand_as(history)
        last = last.masked_fill(~history, -1).amax(dim=1).clamp_min(0)
        b, p = player.shape

        def final(value):
            index = last[:, None, None, None].expand(b, p, 1, value.shape[-1])
            return value.gather(2, index).squeeze(2)

        physical = torch.cat((clean['static'],
                              (clean['ball'][:, None] - final(clean['positions'])) / 20.0,
                              final(clean['velocities']) / 10.0,
                              final(clean['orientation'])), dim=-1)
        static = self.static_encoder(physical)
        context = self.context_projection(torch.cat((pooled, final(fused), static), dim=-1))
        flat = context.reshape(b * p, self.hidden_dim)
        displacement = self.decode_displacement(flat)[:, 1:]
        mean = (displacement - clean['target_mean']) / clean['target_std']
        feature = self.output_features(flat[:, None] + self.forecast_embedding.weight[None])
        result = {'mean': mean, 'raw_variance': self.raw_variance_head(feature),
                  'auxiliary_mean': self.auxiliary_mean_head(feature),
                  'auxiliary_raw_variance': self.auxiliary_raw_variance_head(feature)}
        return {name: value.reshape(b, p, self.horizon, -1).masked_fill(
                    ~player[:, :, None, None], 0) for name, value in result.items()}
