"""Second-place-inspired recurrent delta reconstruction, not recovered author code.

Yuanzhe Zhou's full architecture is unavailable. This implementation makes its
temporal recurrence, symmetric spatial fusion and physical increment decoding
explicit. It embeds no loss, optimizer, EMA policy, labels or future rotary code.
"""

from collections.abc import Mapping
import math

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class _RecurrentSpatialBlock(nn.Module):
    """Shared temporal encoding followed by permutation-invariant recurrent fusion."""

    def __init__(self, hidden_dim, encoder, interaction, dropout):
        super().__init__()
        self.recurrent = encoder == 'gru'
        self.temporal = (nn.GRU(hidden_dim, hidden_dim, batch_first=True) if self.recurrent
                         else nn.Linear(hidden_dim, hidden_dim))
        self.temporal_norm = nn.LayerNorm(hidden_dim)
        self.spatial_cell = nn.GRUCell(hidden_dim, hidden_dim) if interaction else None
        self.spatial_norm = nn.LayerNorm(hidden_dim) if interaction else None
        self.dropout = nn.Dropout(dropout)

    def forward(self, value, lengths, valid):
        b, p, t, width = value.shape
        if self.recurrent:
            packed = pack_padded_sequence(value.reshape(b * p, t, width),
                                          lengths.clamp_min(1).repeat_interleave(p).cpu(),
                                          batch_first=True, enforce_sorted=False)
            encoded, _ = self.temporal(packed)
            encoded, _ = pad_packed_sequence(encoded, batch_first=True, total_length=t)
            encoded = encoded.reshape(b, p, t, width)
        else:
            encoded = self.temporal(value)
        value = self.temporal_norm(value + self.dropout(encoded))
        value = value.masked_fill(~valid[..., None], 0)
        if self.spatial_cell is not None:
            # Each player shares the same mean-of-other-real-players operator.
            # No arbitrary recurrent scan over the unordered player dimension.
            count = valid.sum(dim=1, keepdim=True) - valid.to(torch.long)
            context = (value.sum(dim=1, keepdim=True) - value) / count.clamp_min(1)[..., None]
            fused = self.spatial_cell(context.reshape(-1, width), value.reshape(-1, width))
            fused = self.spatial_norm(value + self.dropout(fused.reshape_as(value)))
            # A singleton has no spatial update; biases cannot invent neighbors.
            value = torch.where((count > 0)[..., None], fused, value)
            value = value.masked_fill(~valid[..., None], 0)
        return value


class RecurrentDeltaModel(nn.Module):
    """Leading interface with raw/simple motion inputs and physical delta decoding.

    Required leading fields: dynamic[B,P,20,10], static[B,P,12], bool
    player_mask[B,P], history_mask[B,20], positions/velocities/orientation
    [B,P,20,2], ball[B,2], and unbatched target_mean/std[2]. Default raw path
    additionally requires raw_motion[B,P,20,6] = x,y,s,a,math-dir,math-o in
    yards, yards/s, yards/s^2 and degrees. The parent supplies exact augmented
    raw motion; this model neither derives acceleration nor guesses angle units.

    Controls: feature_source='raw' or 'common'; encoder='gru' or 'linear';
    interaction=True/False; decoder='gru' or 'linear'. Only future time has a
    scalar encoding. No player embeddings, temporal Transformer, future RoPE or
    bidirectional decoder. Each output has the common [B,P,H,2/4] contract.
    """

    def __init__(self, hidden_dim=128, layers=2, horizon=48, dropout=0.05,
                 encoder='gru', interaction=True, decoder='gru', feature_source='raw'):
        super().__init__()
        for name, value in (('hidden_dim', hidden_dim), ('layers', layers), ('horizon', horizon)):
            if type(value) is not int or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        if not math.isfinite(dropout) or not 0 <= dropout < 1:
            raise ValueError('dropout must be in [0,1)')
        if encoder not in ('gru', 'linear') or decoder not in ('gru', 'linear'):
            raise ValueError('encoder and decoder must be gru or linear')
        if feature_source not in ('raw', 'common'):
            raise ValueError('feature_source must be raw or common')
        if type(interaction) is not bool:
            raise ValueError('interaction must be bool')
        self.horizon, self.hidden_dim = horizon, hidden_dim
        self.encoder, self.interaction, self.decoder = encoder, interaction, decoder
        self.feature_source = feature_source
        self.motion_projection = nn.Linear(10, hidden_dim)
        self.static_projection = nn.Linear(12, hidden_dim)
        self.input_norm = nn.LayerNorm(hidden_dim)
        self.blocks = nn.ModuleList(_RecurrentSpatialBlock(hidden_dim, encoder, interaction, dropout)
                                    for _ in range(layers))
        self.context_projection = nn.Sequential(nn.Linear(2 * hidden_dim, hidden_dim), nn.GELU(),
                                                 nn.LayerNorm(hidden_dim), nn.Dropout(dropout))
        self.time_projection = nn.Linear(1, hidden_dim)
        self.future_decoder = (nn.GRU(hidden_dim, hidden_dim, batch_first=True) if decoder == 'gru'
                               else nn.Linear(hidden_dim, hidden_dim))
        self.decoder_norm = nn.LayerNorm(hidden_dim)
        self.increment_head = nn.Linear(hidden_dim, 2)
        self.raw_variance_head = nn.Linear(hidden_dim, 2)
        self.auxiliary_mean_head = nn.Linear(hidden_dim, 4)
        self.auxiliary_raw_variance_head = nn.Linear(hidden_dim, 4)

    def _prepare(self, batch):
        dynamic = batch['dynamic']
        if dynamic.ndim != 4 or dynamic.shape[2:] != (20, 10) or min(dynamic.shape[:2]) < 1:
            raise ValueError('dynamic must have shape [B,P,20,10] with B,P > 0')
        b, p = dynamic.shape[:2]
        shapes = {'static': (b, p, 12), 'player_mask': (b, p), 'history_mask': (b, 20),
                  'positions': (b, p, 20, 2), 'velocities': (b, p, 20, 2),
                  'orientation': (b, p, 20, 2), 'ball': (b, 2),
                  'target_mean': (2,), 'target_std': (2,)}
        if self.feature_source == 'raw':
            shapes['raw_motion'] = (b, p, 20, 6)
        for name, shape in shapes.items():
            value = batch[name]
            if value.shape != shape or value.device != dynamic.device:
                raise ValueError(f'{name} must have shape {shape} on the dynamic device')
            if name in ('history_mask', 'player_mask'):
                if value.dtype != torch.bool:
                    raise ValueError(f'{name} must be bool')
            elif not value.is_floating_point():
                raise ValueError(f'{name} must be floating point')
        if not dynamic.is_floating_point():
            raise ValueError('dynamic must be floating point')
        for name in ('target_mean', 'target_std'):
            if not torch.isfinite(batch[name]).all() or batch[name].requires_grad:
                raise ValueError(f'{name} must be fixed finite metadata')
        if not (batch['target_std'] > 0).all():
            raise ValueError('target_std must be positive')
        history = batch['history_mask']
        player = batch['player_mask'] & history.any(dim=1, keepdim=True)
        observed = player[:, :, None] & history[:, None, :]
        source = batch['raw_motion'] if self.feature_source == 'raw' else dynamic
        if not torch.isfinite(source[observed]).all() or not torch.isfinite(batch['static'][player]).all():
            raise ValueError('Nonfinite observed motion/static input')
        source = source.masked_fill(~observed[..., None], 0)
        static = batch['static'].masked_fill(~player[..., None], 0)
        if self.feature_source == 'raw':
            ball = batch['ball'].masked_fill(~player.any(dim=1)[:, None], 0)
            if not torch.isfinite(ball).all():
                raise ValueError('Nonfinite observed ball input')
            # Physical preprocessing stays FP32 under FP16 autocast. Circular
            # math angles are encoded as x/y cos/sin, never raw NFL headings.
            with torch.autocast(device_type=dynamic.device.type, enabled=False):
                raw = source.double() if source.dtype == torch.float64 else source.float()
                radians = raw[..., 4:6] * (math.pi / 180)
                center = raw.new_tensor([60., 26.65])
                features = torch.cat(((raw[..., :2] - center) / 25., raw[..., 2:4] / 10.,
                                      radians[..., :1].cos(), radians[..., :1].sin(),
                                      radians[..., 1:].cos(), radians[..., 1:].sin(),
                                      (ball[:, None, None].to(raw.dtype) - raw[..., :2]) / 25.), dim=-1)
        else:
            features = source  # Common archived feature scales already applied.
        return features.masked_fill(~observed[..., None], 0), static, player, history

    def forward(self, batch: Mapping[str, Tensor]) -> dict[str, Tensor]:
        features, static, player, history = self._prepare(batch)
        b, p, t, _ = features.shape
        value = self.input_norm(self.motion_projection(features) + self.static_projection(static)[:, :, None])
        valid = player[:, :, None] & history[:, None, :]
        value = value.masked_fill(~valid[..., None], 0)
        # Pack shared history once; all later blocks use the same compact clock.
        order = (~history).long().argsort(dim=1, stable=True)
        value = value.gather(2, order[:, None, :, None].expand(b, p, t, self.hidden_dim))
        lengths = history.sum(dim=1)
        frame_mask = torch.arange(t, device=history.device)[None] < lengths[:, None]
        valid = player[:, :, None] & frame_mask[:, None]
        for block in self.blocks:
            value = block(value, lengths, valid)
        latest_index = (lengths - 1).clamp_min(0)
        latest = value.gather(2, latest_index[:, None, None, None].expand(b, p, 1, self.hidden_dim)).squeeze(2)
        pooled = value.sum(dim=2) / lengths.clamp_min(1)[:, None, None]
        context = self.context_projection(torch.cat((latest, pooled), dim=-1))
        context = context.reshape(b * p, self.hidden_dim)
        time = torch.arange(1, self.horizon + 1, device=value.device, dtype=features.dtype)
        future = context[:, None] + self.time_projection((time / self.horizon)[:, None])[None]
        if self.decoder == 'gru':
            decoded, _ = self.future_decoder(future, context[None].contiguous())
        else:
            decoded = self.future_decoder(future)
        decoded = self.decoder_norm(decoded).reshape(b, p, self.horizon, self.hidden_dim)
        # Increment head outputs physical yards per frame, without target center.
        # FP32 accumulation prevents FP16 cumsum drift; center is subtracted ONCE.
        dtype = torch.float64 if decoded.dtype == torch.float64 else torch.float32
        increment = self.increment_head(decoded).to(dtype)
        with torch.autocast(device_type=features.device.type, enabled=False):
            displacement = increment.cumsum(dim=2)
            mean = (displacement - batch['target_mean'].to(dtype)) / batch['target_std'].to(dtype)
        output = {'mean': mean, 'raw_variance': self.raw_variance_head(decoded),
                  'auxiliary_mean': self.auxiliary_mean_head(decoded),
                  'auxiliary_raw_variance': self.auxiliary_raw_variance_head(decoded)}
        return {name: result.masked_fill(~player[:, :, None, None], 0) for name, result in output.items()}
