"""Final-third NoFreeLunch diagram reconstruction, independent of chack3.

Four regression tasks: future displacement, later-input displacement,
input-to-endpoint displacement, and all input-to-future correspondences.
Future labels enter only extra_loss, never DualAuxiliaryModel.forward.
"""

import math
from collections.abc import Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class _ResidualProjection(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.skip = nn.Linear(input_dim, output_dim)
        self.residual = nn.Sequential(nn.Linear(input_dim, output_dim), nn.GELU(),
                                      nn.Linear(output_dim, output_dim))
        self.norm = nn.LayerNorm(output_dim)

    def forward(self, x):
        return self.norm(self.skip(x) + self.residual(x))


class _MaskedTransformer(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.layer = nn.TransformerEncoderLayer(
            width, heads, dim_feedforward=2 * width, dropout=0.0,
            activation='gelu', batch_first=True, norm_first=True,
        )

    def forward(self, x, valid):
        x = x.masked_fill(~valid[..., None], 0.0)
        safe = valid.clone()
        safe[:, 0] |= ~valid.any(dim=-1)
        x = self.layer(x, src_key_padding_mask=~safe)
        return x.masked_fill(~valid[..., None], 0.0)


class _PairHead(nn.Module):
    """Two-coordinate bilinear pairs, never a hidden-width pair expansion."""

    def __init__(self, width, rank=8):
        super().__init__()
        self.rank = rank
        self.source = nn.Linear(width, 2)
        self.destination = nn.Linear(width, 2)
        self.source_factor = nn.Linear(width, 2 * rank)
        self.destination_factor = nn.Linear(width, 2 * rank)

    def forward(self, source, destination):
        # Both [B,P,sequence,D]. Only the final [B,P,T,U,2] is dense.
        a = self.source_factor(source).unflatten(-1, (2, self.rank))
        b = self.destination_factor(destination).unflatten(-1, (2, self.rank))
        pair = torch.einsum('bptcr,bpucr->bptuc', a, b) / math.sqrt(self.rank)
        return pair + self.source(source)[:, :, :, None] + self.destination(destination)[:, :, None]


def _check_inputs(batch):
    dynamic = batch['dynamic']
    if dynamic.ndim != 4 or dynamic.shape[2:] != (20, 10) or min(dynamic.shape[:2]) < 1:
        raise ValueError('dynamic must be [B,P,20,10] with positive B/P')
    b, p = dynamic.shape[:2]
    shapes = dict(static=(b, p, 12), player_mask=(b, p), history_mask=(b, 20),
                  positions=(b, p, 20, 2), raw_motion=(b, p, 20, 6),
                  ball=(b, 2), target_mean=(2,), target_std=(2,))
    for name, shape in shapes.items():
        if batch[name].shape != shape:
            raise ValueError(f'{name} must have shape {shape}')
        if name not in ('target_mean', 'target_std') and batch[name].device != dynamic.device:
            raise ValueError(f'{name} must be on the input device')
    for name in ('player_mask', 'history_mask'):
        if batch[name].dtype != torch.bool:
            raise ValueError(f'{name} must be bool')
    for name in ('dynamic', 'static', 'raw_motion', 'positions', 'ball', 'target_mean', 'target_std'):
        if not batch[name].is_floating_point():
            raise ValueError(f'{name} must be floating point')
    valid = batch['player_mask'][:, :, None] & batch['history_mask'][:, None, :]
    active = valid.any(dim=2)
    clean = {}
    for name in ('dynamic', 'positions', 'raw_motion'):
        clean[name] = batch[name].masked_fill(~valid[..., None], 0.0).float()
    clean['static'] = batch['static'].masked_fill(~active[..., None], 0.0).float()
    clean['ball'] = batch['ball'].masked_fill(~active.any(1)[:, None], 0.0).float()
    for name, value in clean.items():
        if not torch.isfinite(value).all():
            raise ValueError(f'Nonfinite valid {name}')
    mean = batch['target_mean'].to(device=dynamic.device, dtype=torch.float32)
    std = batch['target_std'].to(device=dynamic.device, dtype=torch.float32)
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std <= 0).any():
        raise ValueError('Finite target statistics and positive target_std are required')
    return clean, valid, active, mean, std


class DualAuxiliaryModel(nn.Module):
    """13/26-feature dual paths and four supervised diagram tasks.

    Diagram defaults: hidden_dim=384, layers=2, interaction_dim=64,
    interaction_layers=2, no dropout. hidden_dim=128 is the common-capacity
    adaptation. History/forecast capacities are locally adapted from 36/64 to
    20/48. Player encoding is shared role/position encoding, not fixed player IDs.

    Common batch fields plus raw_motion[B,P,20,6] are required. raw_motion is
    canonical x,y,s,a,mathematical direction/orientation in DEGREES. Future
    labels and future masks are ignored. target_mean/std[2] normalize primary
    physical displacement once. Extra task predictions are all raw yard deltas:
    input_pair[B,P,20,20,2], endpoint[B,P,20,2], correspondence[B,P,20,H,2].
    raw_variance and four-channel auxiliary outputs are zero compatibility
    placeholders, not additional learned tasks or valid Gaussian uncertainty.
    Use the parent's main physical TemporalHuber plus this module's extra_loss;
    do not apply the champion auxiliary GNLL to these placeholders.
    """

    def __init__(self, hidden_dim=384, layers=2, heads=8, horizon=48,
                 interaction_dim=64, interaction_layers=2, dropout=0.0, pair_rank=8):
        super().__init__()
        for name, value in dict(hidden_dim=hidden_dim, layers=layers, heads=heads,
                                horizon=horizon, interaction_dim=interaction_dim,
                                interaction_layers=interaction_layers, pair_rank=pair_rank).items():
            if type(value) is not int or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        if hidden_dim % heads or interaction_dim % heads:
            raise ValueError('Both path widths must be divisible by heads')
        if dropout != 0.0:
            raise ValueError('The reconstruction has no dropout; dropout must be zero')
        self.hidden_dim, self.horizon = hidden_dim, horizon
        self.interaction_projection = _ResidualProjection(13, interaction_dim)
        self.interaction_blocks = nn.ModuleList([
            _MaskedTransformer(interaction_dim, heads) for _ in range(interaction_layers)
        ])
        self.main_projection = _ResidualProjection(13, hidden_dim)
        self.extra_projection = _ResidualProjection(26, hidden_dim)
        self.fusion = _ResidualProjection(2 * hidden_dim + 2 * interaction_dim, hidden_dim)
        self.time_embedding = nn.Parameter(torch.randn(20, hidden_dim) * 0.02)
        self.player_embedding = _ResidualProjection(6, hidden_dim)
        self.temporal_blocks = nn.ModuleList([_MaskedTransformer(hidden_dim, heads) for _ in range(layers)])
        self.player_blocks = nn.ModuleList([_MaskedTransformer(hidden_dim, heads) for _ in range(layers)])
        self.time_to_future = nn.Linear(20, horizon)
        self.future_projection = _ResidualProjection(hidden_dim, hidden_dim)
        self.primary_head = nn.Linear(hidden_dim, 2)
        self.input_pair_head = _PairHead(hidden_dim, pair_rank)
        self.endpoint_head = nn.Sequential(_ResidualProjection(2 * hidden_dim, hidden_dim),
                                           nn.Linear(hidden_dim, 2))
        self.correspondence_head = _PairHead(hidden_dim, pair_rank)

    def forward(self, batch: Mapping[str, Tensor]) -> dict[str, Tensor]:
        clean, valid, active, target_mean, target_std = _check_inputs(batch)
        b, p, t = valid.shape
        raw = clean['raw_motion']
        direction, facing = torch.deg2rad(raw[..., 4]), torch.deg2rad(raw[..., 5])
        unit_direction = torch.stack((direction.cos(), direction.sin()), dim=-1)
        unit_orientation = torch.stack((facing.cos(), facing.sin()), dim=-1)
        clock = (torch.arange(t, device=raw.device, dtype=torch.float32) - (t - 1)) / 10.0
        # Explicit local 13-feature basis; original feature names are unavailable.
        base = torch.cat(((raw[..., :2] - raw.new_tensor([60.0, 26.65])) / 25.0,
                          raw[..., 2:3] * unit_direction / 10.0,
                          unit_orientation, raw[..., 2:4] / 10.0, unit_direction,
                          (clean['ball'][:, None, None] - raw[..., :2]) / 25.0,
                          clock[None, None, :, None].expand(b, p, t, 1)), dim=-1)
        base = base.masked_fill(~valid[..., None], 0.0)
        observed_fraction = valid.float().sum(-1, keepdim=True) / t
        full = torch.cat((base, clean['static'][:, :, None].expand(b, p, t, 12),
                          observed_fraction[:, :, None].expand(b, p, t, 1)), dim=-1)
        full = full.masked_fill(~valid[..., None], 0.0)
        spatial_valid = valid.transpose(1, 2).reshape(b * t, p)
        interaction = self.interaction_projection(base).transpose(1, 2).reshape(b * t, p, -1)
        for block in self.interaction_blocks:
            interaction = block(interaction, spatial_valid)
        interaction = interaction.reshape(b, t, p, -1)
        total = interaction.sum(dim=2)
        average = total / spatial_valid.reshape(b, t, p).sum(-1).clamp_min(1)[..., None]
        aggregate = torch.cat((total, average), dim=-1)[:, None].expand(b, p, t, -1)
        x = self.fusion(torch.cat((self.main_projection(base), aggregate,
                                   self.extra_projection(full)), dim=-1))
        player_features = torch.cat((clean['static'][..., :4],
                                     (clean['positions'] - raw.new_tensor([60.0, 26.65])).masked_fill(
                                         ~valid[..., None], 0.0).sum(2)
                                     / valid.sum(2).clamp_min(1)[..., None] / 25.0), dim=-1)
        x = x + self.time_embedding[None, None] + self.player_embedding(player_features)[:, :, None]
        x = x.masked_fill(~valid[..., None], 0.0)
        for temporal, spatial in zip(self.temporal_blocks, self.player_blocks, strict=True):
            x = temporal(x.reshape(b * p, t, self.hidden_dim), valid.reshape(b * p, t))
            x = x.reshape(b, p, t, self.hidden_dim).transpose(1, 2)
            x = spatial(x.reshape(b * t, p, self.hidden_dim), spatial_valid)
            x = x.reshape(b, t, p, self.hidden_dim).transpose(1, 2).contiguous()
        future = self.time_to_future(x.transpose(2, 3)).transpose(2, 3)
        future = self.future_projection(future)
        displacement = self.primary_head(future).float()
        mean = ((displacement - target_mean) / target_std).masked_fill(~active[:, :, None, None], 0.0)
        latest = torch.arange(t, device=x.device).expand(b, t).masked_fill(~batch['history_mask'], -1).amax(-1).clamp_min(0)
        last = x.gather(2, latest[:, None, None, None].expand(b, p, 1, self.hidden_dim))
        endpoint = self.endpoint_head(torch.cat((x, last.expand_as(x)), dim=-1)).float()
        pair = self.input_pair_head(x, x).float()
        correspondence = self.correspondence_head(x, future).float()
        pair_valid = valid[:, :, :, None] & valid[:, :, None, :]
        return {
            'mean': mean, 'raw_variance': torch.zeros_like(mean),
            'auxiliary_mean': mean.new_zeros(b, p, self.horizon, 4),
            'auxiliary_raw_variance': mean.new_zeros(b, p, self.horizon, 4),
            'input_pair': pair.masked_fill(~pair_valid[..., None], 0.0),
            'endpoint': endpoint.masked_fill(~valid[..., None], 0.0),
            'correspondence': correspondence.masked_fill(~valid[:, :, :, None, None], 0.0),
        }


def _masked_huber(prediction, target, mask, delta):
    prediction, target = prediction[mask].float(), target[mask].float()
    if not torch.isfinite(prediction).all() or not torch.isfinite(target).all():
        raise ValueError('Nonfinite valid auxiliary predictions or targets')
    if not prediction.numel():
        return prediction.sum(), 0
    loss = F.huber_loss(prediction, target, reduction='sum', delta=delta)
    if not torch.isfinite(loss):
        raise FloatingPointError('Auxiliary loss overflow')
    return loss, prediction.numel()


def extra_loss(pred: Mapping[str, Tensor], batch: Mapping[str, Tensor],
               delta_yards=0.5, chunk_size=4) -> dict[str, Tensor]:
    """Return auxiliary total and unweighted task means, in physical yard units.

    Mapping keys: loss, input_pair_loss, endpoint_loss, correspondence_loss.
    loss = input_pair_loss + 0.1*endpoint_loss + 0.1*correspondence_loss.
    Parent adds its separately computed main physical TemporalHuber (weight 1,
    time_decay 0.03). Auxiliaries use uniform coordinate-counted Huber, delta
    0.5 yards by default. Target masks are read ONLY here, after model forward.

    Needs existing positions[B,P,20,2], history_mask[B,20], player_mask[B,P],
    target[B,P,H,2], target_mask[B,P,H], target_mean/std[2]. No new labels or
    auxiliary_target are required. Later-input pairs include all observed
    players, even those not requested for future prediction; endpoint and
    correspondences require future supervision. Empty individual task support
    contributes differentiable zero; no valid future frames is an error.
    """
    if not math.isfinite(delta_yards) or delta_yards <= 0 or type(chunk_size) is not int or chunk_size < 1:
        raise ValueError('Positive finite delta and positive integer chunk_size are required')
    positions, player, history = batch['positions'], batch['player_mask'], batch['history_mask']
    target, forecast_mask = batch['target'], batch['target_mask']
    if positions.ndim != 4 or positions.shape[2:] != (20, 2):
        raise ValueError('positions must be [B,P,20,2]')
    b, p, t, _ = positions.shape
    if target.ndim != 4 or target.shape[:2] != (b, p) or target.shape[-1] != 2 or target.shape[2] < 1:
        raise ValueError('target must be [B,P,H,2] with H > 0')
    h = target.shape[2]
    for name, value, shape in (('player_mask', player, (b, p)), ('history_mask', history, (b, t)),
                                ('target_mask', forecast_mask, (b, p, h))):
        if value.dtype != torch.bool or value.shape != shape or value.device != positions.device:
            raise ValueError(f'Invalid {name} shape, dtype or device')
    if target.device != positions.device or not target.is_floating_point() or not positions.is_floating_point():
        raise ValueError('Targets/positions must be floating point on one device')
    observed = player[:, :, None] & history[:, None, :]
    if (forecast_mask & ~observed.any(-1)[..., None]).any():
        raise ValueError('Forecast supervision requires a real player with observed history')
    if not forecast_mask.any():
        raise ValueError('No valid future frames')
    shapes = dict(input_pair=(b, p, t, t, 2), endpoint=(b, p, t, 2),
                  correspondence=(b, p, t, h, 2))
    for name, shape in shapes.items():
        if pred[name].shape != shape or pred[name].device != positions.device or not pred[name].is_floating_point():
            raise ValueError(f'{name} must be floating point {shape} on the input device')
    mean, std = batch['target_mean'], batch['target_std']
    if mean.shape != (2,) or std.shape != (2,) or not mean.is_floating_point() or not std.is_floating_point():
        raise ValueError('target_mean/std must be floating [2]')
    mean, std = mean.to(positions.device).float(), std.to(positions.device).float()
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std <= 0).any():
        raise ValueError('Invalid target normalization statistics')
    xy = positions.masked_fill(~observed[..., None], 0.0).float()
    future = target.masked_fill(~forecast_mask[..., None], 0.0).float()
    if not torch.isfinite(xy).all() or not torch.isfinite(future).all():
        raise ValueError('Nonfinite valid positions or future targets')
    last_input = torch.arange(t, device=xy.device).expand(b, t).masked_fill(~history, -1).amax(-1).clamp_min(0)
    release = xy.gather(2, last_input[:, None, None, None].expand(b, p, 1, 2))
    future = future * std + mean + release
    last_output = torch.arange(h, device=xy.device).expand(b, p, h).masked_fill(~forecast_mask, -1).amax(-1).clamp_min(0)
    endpoint = future.gather(2, last_output[..., None, None].expand(b, p, 1, 2))
    endpoint_mask = observed & forecast_mask.any(-1)[..., None]
    endpoint_sum, endpoint_count = _masked_huber(pred['endpoint'], endpoint - xy, endpoint_mask, delta_yards)
    input_sum = pred['input_pair'][..., :0, :].float().sum()
    correspondence_sum = pred['correspondence'][..., :0, :].float().sum()
    input_count, correspondence_count = 0, 0
    clock = torch.arange(t, device=xy.device)
    for start in range(0, t, chunk_size):
        stop = min(t, start + chunk_size)
        pair_mask = (observed[:, :, start:stop, None] & observed[:, :, None, :]
                     & (clock[None, :] > clock[start:stop, None])[None, None])
        subtotal, count = _masked_huber(pred['input_pair'][:, :, start:stop],
                                       xy[:, :, None] - xy[:, :, start:stop, None], pair_mask, delta_yards)
        input_sum, input_count = input_sum + subtotal, input_count + count
        pair_mask = observed[:, :, start:stop, None] & forecast_mask[:, :, None, :]
        subtotal, count = _masked_huber(pred['correspondence'][:, :, start:stop],
                                       future[:, :, None] - xy[:, :, start:stop, None], pair_mask, delta_yards)
        correspondence_sum, correspondence_count = correspondence_sum + subtotal, correspondence_count + count
    input_loss = input_sum / max(input_count, 1)
    endpoint_loss = endpoint_sum / max(endpoint_count, 1)
    correspondence_loss = correspondence_sum / max(correspondence_count, 1)
    total = input_loss + 0.1 * endpoint_loss + 0.1 * correspondence_loss
    return dict(loss=total, input_pair_loss=input_loss, endpoint_loss=endpoint_loss,
                correspondence_loss=correspondence_loss)
