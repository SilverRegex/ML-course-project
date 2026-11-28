"""Shared observation contracts for independent trajectory research modules.

These components use the existing source-scaled leading inputs; they fit no
statistics. Forecast request metadata is supplied by the task, not inferred
from target coordinates. Forward never consumes future targets or target_mask.
"""

from collections.abc import Mapping

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


OBSERVATION_FIELDS = ('dynamic', 'static', 'player_mask', 'history_mask',
                      'positions', 'velocities', 'orientation', 'ball',
                      'raw_motion', 'target_mean', 'target_std',
                      'forecast_horizon', 'requested_player_mask', 'forecast_shift',
                      'field_corners', 'field_axes', 'route_landmarks')


def observation_inputs(batch):
    """Only allowed history/geometry/scales/request fields; omit all labels."""
    return {name: batch[name] for name in OBSERVATION_FIELDS if name in batch}


def validate_observations(batch: Mapping[str, Tensor]):
    dynamic = batch['dynamic']
    if dynamic.ndim != 4 or dynamic.shape[2:] != (20, 10) or min(dynamic.shape[:2]) < 1:
        raise ValueError('dynamic must be [B,P,20,10]')
    b, p = dynamic.shape[:2]
    shapes = {'static': (b, p, 12), 'player_mask': (b, p), 'history_mask': (b, 20),
              'positions': (b, p, 20, 2), 'velocities': (b, p, 20, 2),
              'orientation': (b, p, 20, 2), 'ball': (b, 2),
              'target_mean': (2,), 'target_std': (2,)}
    for name, shape in shapes.items():
        value = batch[name]
        if value.shape != shape or value.device != dynamic.device:
            raise ValueError(f'{name} must be {shape} on the observation device')
        if name in ('player_mask', 'history_mask'):
            if value.dtype != torch.bool:
                raise ValueError(f'{name} must be boolean')
        elif not value.is_floating_point():
            raise ValueError(f'{name} must be floating point')
    if not dynamic.is_floating_point():
        raise ValueError('dynamic must be floating point')
    if any(not torch.isfinite(batch[name]).all() or batch[name].requires_grad
           for name in ('target_mean', 'target_std')) or not (batch['target_std'] > 0).all():
        raise ValueError('Target normalization must be fixed finite metadata with positive scale')
    active = batch['player_mask'] & batch['history_mask'].any(1, keepdim=True)
    observed = active[..., None] & batch['history_mask'][:, None, :]
    clean = {}
    for name in ('dynamic', 'positions', 'velocities', 'orientation'):
        clean[name] = batch[name].masked_fill(~observed[..., None], 0.)
    clean['static'] = batch['static'].masked_fill(~active[..., None], 0.)
    clean['ball'] = batch['ball'].masked_fill(~active.any(1)[:, None], 0.)
    if any(not torch.isfinite(value).all() for value in clean.values()):
        raise ValueError('Nonfinite valid observation')
    return clean, active, observed


def latest_geometry(batch):
    clean, active, observed = validate_observations(batch)
    b, p = active.shape
    latest = torch.arange(20, device=active.device)[None].expand(b, -1)
    latest = latest.masked_fill(~batch['history_mask'], -1).amax(1).clamp_min(0)
    geometry = {name: clean[name].gather(2, latest[:, None, None, None].expand(b, p, 1, 2)).squeeze(2)
                for name in ('positions', 'velocities', 'orientation')}
    return geometry, clean['ball'], active


def request_mask(batch, horizon):
    """Forecast layout derives solely from explicit inference request metadata."""
    if type(horizon) is not int or horizon < 1:
        raise ValueError('Forecast capacity must be a positive integer')
    active = batch['player_mask'] & batch['history_mask'].any(1, keepdim=True)
    requested = batch['requested_player_mask']
    lengths = batch['forecast_horizon']
    if requested.dtype != torch.bool or requested.shape != active.shape or requested.device != active.device:
        raise ValueError('requested_player_mask must be bool [B,P] on the input device')
    if (lengths.shape != (active.shape[0],) or lengths.dtype not in (torch.int32, torch.int64)
            or lengths.device != active.device or (lengths < 1).any() or (lengths > horizon).any()):
        raise ValueError('forecast_horizon must be integer [B] in 1..capacity')
    if (requested & ~active).any() or not requested.any(1).all():
        raise ValueError('Each play must request observed real players')
    return requested[..., None] & (torch.arange(horizon, device=active.device)[None, None] < lengths[:, None, None])


def displacement_to_mean(displacement, batch):
    """Physical yard displacement -> source normalized mean, center once."""
    dtype = torch.float64 if displacement.dtype == torch.float64 else torch.float32
    return (displacement.to(dtype) - batch['target_mean'].to(dtype)) / batch['target_std'].to(dtype)


class ObservedPlayEncoder(nn.Module):
    """Small shared historical GRU plus optional final player attention.

    This is a common comparison scaffold, not an author pipeline. Histories are
    encoded once per player; a compacted clock skips unobserved slots. Return
    chronological states, final contexts and masks, without any future labels.
    """
    def __init__(self, hidden_dim=128, spatial=True, heads=4):
        super().__init__()
        if type(hidden_dim) is not int or hidden_dim < 1 or type(heads) is not int or heads < 1 or hidden_dim % heads:
            raise ValueError('Positive hidden width must be divisible by heads')
        self.hidden_dim = hidden_dim
        self.projection = nn.Linear(22, hidden_dim)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)
        self.attention = nn.MultiheadAttention(hidden_dim, heads, batch_first=True) if spatial else None
        self.context_norm = nn.LayerNorm(hidden_dim)

    def forward(self, batch):
        clean, active, observed = validate_observations(batch)
        b, p, t, _ = clean['dynamic'].shape
        x = torch.cat((clean['dynamic'], clean['static'][:, :, None].expand(b, p, t, 12)), -1)
        x = self.projection(x).masked_fill(~observed[..., None], 0.)
        order = (~batch['history_mask']).long().argsort(dim=1, stable=True)
        compact = x.gather(2, order[:, None, :, None].expand(b, p, t, self.hidden_dim))
        lengths = batch['history_mask'].sum(1)
        packed = pack_padded_sequence(compact.reshape(b * p, t, self.hidden_dim),
                                      lengths.clamp_min(1).repeat_interleave(p).cpu(),
                                      batch_first=True, enforce_sorted=False)
        encoded, _ = self.gru(packed)
        encoded, _ = pad_packed_sequence(encoded, batch_first=True, total_length=t)
        encoded = encoded.reshape(b, p, t, self.hidden_dim)
        # Recover original history slots without scatter/overwrite ambiguity.
        inverse = order.argsort(1)
        history = self.norm(encoded.gather(2, inverse[:, None, :, None].expand_as(encoded)))
        history = history.masked_fill(~observed[..., None], 0.)
        index = torch.arange(t, device=x.device)[None].expand(b, -1).masked_fill(~batch['history_mask'], -1).amax(1).clamp_min(0)
        context = history.gather(2, index[:, None, None, None].expand(b, p, 1, self.hidden_dim)).squeeze(2)
        if self.attention is not None:
            safe = active.clone()
            safe[:, 0] |= ~safe.any(1)
            update, _ = self.attention(context, context, context, key_padding_mask=~safe, need_weights=False)
            context = self.context_norm(context + update)
        context = context.masked_fill(~active[..., None], 0.)
        return {'history': history, 'context': context, 'active': active, 'observed': observed}
