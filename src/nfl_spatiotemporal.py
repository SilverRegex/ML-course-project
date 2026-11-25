"""Parallel player reconstruction inspired by epsilon's archived ST2 model.

Input features are already scaled by the shared dataset. Physical geometry is
supplied separately in canonical yards, seconds, and x/y unit vectors. Outputs
use the shared trajectory-loss contract, including raw softplus variance logits.
"""

import math
from collections.abc import Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class _GeometryBias(nn.Module):
    """Soft, head-specific interaction scores from observed physical quantities."""

    def __init__(self, heads: int):
        super().__init__()
        # Distance, closing speed, collision, visibility, offense teammates,
        # defense teammates, opponents. Signed amplitudes remain learnable.
        self.amplitudes = nn.Parameter(torch.tensor(
            [0.4, 0.2, 0.4, 0.2, 0.1, 0.1, 0.1],
        ).repeat(heads, 1))
        self.distance_log_scale = nn.Parameter(torch.full((heads,), math.log(10.0)))
        self.collision_log_time = nn.Parameter(torch.full((heads,), math.log(2.0)))
        self.collision_log_distance = nn.Parameter(torch.full((heads,), math.log(1.5)))
        self.visibility_log_sharpness = nn.Parameter(torch.full((heads,), math.log(5.0)))

    def forward(self, positions, velocities, orientation, roles, valid):
        """Accept [N,P,2] geometry and [N,P] roles/mask; return [N,heads,P,P]."""
        # Model.forward already masks before arithmetic. Repeat that boundary
        # here so this helper also remains safe when used independently.
        positions = positions.masked_fill(~valid[..., None], 0.0).float()
        velocities = velocities.masked_fill(~valid[..., None], 0.0).float()
        orientation = orientation.masked_fill(~valid[..., None], 0.0).float()
        relative = positions[:, None, :, :] - positions[:, :, None, :]
        relative_velocity = velocities[:, None, :, :] - velocities[:, :, None, :]
        distance_sq = relative.square().sum(-1) + 1e-4
        distance = distance_sq.sqrt()
        dot = (relative * relative_velocity).sum(-1)
        closing_speed = -dot / distance
        speed_sq = relative_velocity.square().sum(-1) + 1e-4
        closest_time = (-dot / speed_sq).clamp(0.0, 10.0)
        closest_relative = relative + relative_velocity * closest_time[..., None]
        closest_distance_sq = closest_relative.square().sum(-1)
        bearing_rate = (
            relative[..., 0] * relative_velocity[..., 1]
            - relative[..., 1] * relative_velocity[..., 0]
        ) / distance_sq
        facing_cosine = (orientation[:, :, None, :] * relative).sum(-1) / distance

        distance_scale = self.distance_log_scale.exp().clamp_min(1e-3)[None, :, None, None]
        time_scale = self.collision_log_time.exp().clamp_min(1e-3)[None, :, None, None]
        collision_scale = self.collision_log_distance.exp().clamp_min(1e-3)[None, :, None, None]
        sharpness = self.visibility_log_sharpness.exp()[None, :, None, None]
        proximity = 1.0 / (1.0 + distance[:, None] / distance_scale)
        closing = torch.tanh(closing_speed[:, None] / 5.0) * proximity
        collision = torch.exp(-0.5 * (
            (closest_time[:, None] / time_scale).square()
            + closest_distance_sq[:, None] / collision_scale.square()
            + bearing_rate[:, None].square()
        ))
        visibility = proximity * torch.sigmoid(sharpness * (facing_cosine[:, None] - 0.5))

        defense = roles == 0  # Shared role order: coverage, receiver, passer, other route runner.
        offense = ~defense
        offense_pair = (offense[:, :, None] & offense[:, None, :]).float()
        defense_pair = (defense[:, :, None] & defense[:, None, :]).float()
        opponents = (defense[:, :, None] != defense[:, None, :]).float()
        scores = torch.stack([
            proximity, closing, collision, visibility,
            offense_pair[:, None].expand_as(proximity),
            defense_pair[:, None].expand_as(proximity),
            opponents[:, None].expand_as(proximity),
        ], dim=-1)
        bias = (scores * self.amplitudes[None, :, None, None, :]).sum(-1)
        pair_mask = valid[:, :, None] & valid[:, None, :]
        diagonal = torch.eye(valid.shape[1], dtype=torch.bool, device=valid.device)
        return bias.masked_fill(~pair_mask[:, None] | diagonal[None, None], 0.0)


class _AttentionBlock(nn.Module):
    """Pre-norm attention and feedforward with safe empty sequences."""

    def __init__(self, hidden_dim, heads, dropout):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.qkv = nn.Linear(hidden_dim, 3 * hidden_dim)
        self.out = nn.Linear(hidden_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.feedforward = nn.Sequential(
            nn.Linear(hidden_dim, 4 * hidden_dim), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(4 * hidden_dim, hidden_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, valid, bias=None):
        n, length, width = x.shape
        x = x.masked_fill(~valid[..., None], 0.0)
        normalized = self.norm1(x).masked_fill(~valid[..., None], 0.0)
        qkv = self.qkv(normalized).reshape(n, length, 3, self.heads, width // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        # Every entirely empty sequence exposes one finite dummy key; all of
        # its queries are erased afterwards. Nonempty sequences need no dummy.
        safe_keys = valid.clone()
        safe_keys[:, 0] |= ~valid.any(dim=1)
        mask = x.new_zeros((n, 1, 1, length))
        mask = mask.masked_fill(~safe_keys[:, None, None, :], float('-inf'))
        if bias is not None:
            mask = mask + bias.to(dtype=x.dtype)
        attended = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask,
            dropout_p=self.dropout.p if self.training else 0.0,
        ).transpose(1, 2).reshape(n, length, width)
        x = (x + self.dropout(self.out(attended))).masked_fill(~valid[..., None], 0.0)
        x = x + self.dropout(self.feedforward(self.norm2(x)))
        return x.masked_fill(~valid[..., None], 0.0)


class _TXPDecoder(nn.Module):
    """Treat observed time as channels; convolve over latent feature positions."""

    def __init__(self, hidden_dim, horizon, dropout):
        super().__init__()
        self.time_to_horizon = nn.Conv1d(20, horizon, kernel_size=3, padding=1)
        self.activation = nn.PReLU(horizon)
        self.feature_conv = nn.Conv1d(horizon, horizon, kernel_size=3, padding=1)
        self.residual_activation = nn.PReLU(horizon)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # [B*P,20,D] -> [B*P,H,D]. D is the convolution's spatial axis.
        x = self.activation(self.time_to_horizon(x))
        x = x + self.dropout(self.residual_activation(self.feature_conv(x)))
        return self.norm(x)


class SpatioTemporalModel(nn.Module):
    """Alternate observed-time/player attention, then decode each player's history.

    Required floating inputs: ``dynamic[B,P,20,10]`` and ``static[B,P,12]``
    in the shared dataset's archived champion scales; ``positions``,
    ``velocities``, ``orientation[B,P,20,2]`` in canonical yards, yards/second,
    and x/y unit vectors; ``ball[B,2]`` in yards. Boolean ``player_mask[B,P]``
    and ``history_mask[B,20]`` use True for valid. All are on one device.
    ``target_mean[2]`` and positive ``target_std[2]`` define displacement
    normalization, are shared metadata, and may reside on CPU.

    Returns ``mean``/``raw_variance[B,P,H,2]`` and
    ``auxiliary_mean``/``auxiliary_raw_variance[B,P,H,4]``. Mean is cumulative
    predicted displacement normalized as (yards - target_mean) / target_std;
    the offset is applied once, after accumulation. Variance heads are raw
    logits in normalized target units, not log variances or increment variances.
    Auxiliary heads separately predict the shared normalized frame differences.
    Future targets and target masks are never read. Players without history,
    including entirely empty plays, return zeros in every head.
    """

    def __init__(self, hidden_dim=128, layers=2, heads=4, horizon=48,
                 dropout=0.05, interaction_bias=True):
        super().__init__()
        for name, value in dict(hidden_dim=hidden_dim, layers=layers,
                                heads=heads, horizon=horizon).items():
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        if hidden_dim % heads:
            raise ValueError('hidden_dim must be divisible by heads')
        if not math.isfinite(dropout) or not 0 <= dropout < 1:
            raise ValueError('dropout must be finite and in [0, 1)')
        if not isinstance(interaction_bias, bool):
            raise ValueError('interaction_bias must be bool')
        self.hidden_dim, self.horizon = hidden_dim, horizon
        self.interaction_bias = interaction_bias
        self.dynamic_projection = nn.Linear(10, hidden_dim)
        self.static_projection = nn.Linear(12, hidden_dim)
        self.ball_projection = nn.Linear(2, hidden_dim)
        self.input_norm = nn.LayerNorm(hidden_dim)
        self.register_buffer('time_frequencies', torch.exp(
            torch.arange(0, hidden_dim, 2, dtype=torch.float32) * (-math.log(10000.0) / hidden_dim),
        ))
        self.register_buffer('field_center', torch.tensor([60.0, 26.65]))
        self.temporal_blocks = nn.ModuleList([
            _AttentionBlock(hidden_dim, heads, dropout) for _ in range(layers)
        ])
        self.player_blocks = nn.ModuleList([
            _AttentionBlock(hidden_dim, heads, dropout) for _ in range(layers)
        ])
        # Keep identical state dictionaries for a paired bias-toggle intervention.
        self.geometry_biases = nn.ModuleList([_GeometryBias(heads) for _ in range(layers)])
        self.trajectory_decoder = _TXPDecoder(hidden_dim, horizon, dropout)
        self.variance_decoder = _TXPDecoder(hidden_dim, horizon, dropout)
        self.increment_head = nn.Linear(hidden_dim, 2)
        self.raw_variance_head = nn.Linear(hidden_dim, 2)
        self.auxiliary_mean_head = nn.Linear(hidden_dim, 4)
        self.auxiliary_raw_variance_head = nn.Linear(hidden_dim, 4)

    def forward(self, batch: Mapping[str, Tensor]) -> dict[str, Tensor]:
        dynamic = batch['dynamic']
        if dynamic.ndim != 4 or dynamic.shape[2:] != (20, 10):
            raise ValueError('dynamic must have shape [B, P, 20, 10]')
        b, p = dynamic.shape[:2]
        if not b or not p:
            raise ValueError('B and P must be positive')
        shapes = dict(static=(b, p, 12), player_mask=(b, p), history_mask=(b, 20),
                      positions=(b, p, 20, 2), velocities=(b, p, 20, 2),
                      orientation=(b, p, 20, 2), ball=(b, 2),
                      target_mean=(2,), target_std=(2,))
        for name, shape in shapes.items():
            if batch[name].shape != shape:
                raise ValueError(f'{name} must have shape {shape}')
            if name not in ('target_mean', 'target_std') and batch[name].device != dynamic.device:
                raise ValueError(f'{name} must be on the dynamic input device')
        for name in ('player_mask', 'history_mask'):
            if batch[name].dtype != torch.bool:
                raise ValueError(f'{name} must be bool')
        for name in ('dynamic', 'static', 'positions', 'velocities', 'orientation',
                     'ball', 'target_mean', 'target_std'):
            if not batch[name].is_floating_point():
                raise ValueError(f'{name} must be floating point')

        player_mask, history_mask = batch['player_mask'], batch['history_mask']
        valid = player_mask[:, :, None] & history_mask[:, None, :]
        active = player_mask & history_mask.any(dim=1)[:, None]
        dtype = self.dynamic_projection.weight.dtype
        clean = {}
        for name in ('dynamic', 'positions', 'velocities', 'orientation'):
            clean[name] = batch[name].masked_fill(~valid[..., None], 0.0).to(dtype=dtype)
        clean['static'] = batch['static'].masked_fill(~active[..., None], 0.0).to(dtype=dtype)
        clean['ball'] = batch['ball'].masked_fill(~active.any(dim=1)[:, None], 0.0).to(dtype=dtype)
        for name, value in clean.items():
            if not torch.isfinite(value).all():
                raise ValueError(f'{name} contains nonfinite valid inputs')
        target_mean = batch['target_mean'].to(device=dynamic.device, dtype=torch.float32)
        target_std = batch['target_std'].to(device=dynamic.device, dtype=torch.float32)
        if not torch.isfinite(target_mean).all() or not torch.isfinite(target_std).all() or (target_std <= 0).any():
            raise ValueError('target statistics must be finite with positive target_std')

        # Relative to the latest valid observation, also for histories ending
        # before slot 19. No player identity enters this encoding.
        indices = torch.arange(20, device=dynamic.device)
        last = indices.expand(b, 20).masked_fill(~history_mask, -1).amax(dim=1)
        phase = (indices[None, :] - last[:, None]).float()[..., None] * self.time_frequencies
        time_encoding = torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(-2)[..., :self.hidden_dim]
        x = (self.dynamic_projection(clean['dynamic'])
             + self.static_projection(clean['static'])[:, :, None, :]
             + self.ball_projection((clean['ball'] - self.field_center) / 25.0)[:, None, None, :]
             + time_encoding[:, None].to(dtype=dtype))
        x = self.input_norm(x).masked_fill(~valid[..., None], 0.0)
        spatial_valid = valid.permute(0, 2, 1).reshape(b * 20, p)
        geometry = [clean[name].permute(0, 2, 1, 3).reshape(b * 20, p, 2)
                    for name in ('positions', 'velocities', 'orientation')]
        roles = clean['static'][..., :4].argmax(-1)[:, None, :].expand(b, 20, p).reshape(b * 20, p)
        for temporal, spatial, geometry_bias in zip(
            self.temporal_blocks, self.player_blocks, self.geometry_biases, strict=True,
        ):
            x = temporal(x.reshape(b * p, 20, self.hidden_dim), valid.reshape(b * p, 20))
            x = x.reshape(b, p, 20, self.hidden_dim).permute(0, 2, 1, 3)
            bias = geometry_bias(*geometry, roles, spatial_valid) if self.interaction_bias else None
            x = spatial(x.reshape(b * 20, p, self.hidden_dim), spatial_valid, bias)
            x = x.reshape(b, 20, p, self.hidden_dim).permute(0, 2, 1, 3).contiguous()

        history = x.reshape(b * p, 20, self.hidden_dim)
        trajectory = self.trajectory_decoder(history).reshape(b, p, self.horizon, self.hidden_dim)
        variance = self.variance_decoder(history).reshape(b, p, self.horizon, self.hidden_dim)
        # Each increment is measured in target_std yards. Convert cumulative
        # displacement to the shared affine normalization once, after cumsum.
        displacement = self.increment_head(trajectory).float().cumsum(dim=2) * target_std
        output = {
            'mean': (displacement - target_mean) / target_std,
            'raw_variance': self.raw_variance_head(variance),
            'auxiliary_mean': self.auxiliary_mean_head(trajectory),
            'auxiliary_raw_variance': self.auxiliary_raw_variance_head(variance),
        }
        return {name: value.masked_fill(~active[:, :, None, None], 0.0)
                for name, value in output.items()}
