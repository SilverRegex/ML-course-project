"""T0m fifth-place diagram reconstruction with parallel recurrent delta decoding.

V1 x4: reconstructed temporal squeeze block, then player Transformer.
Last-frame spatial Transformer x2; future RoPE; BiLSTM x2 and BiGRU x2
in parallel; concatenate/project with skip; future temporal/player V2 x2.
Author dimensions and squeezeFormer internals are unavailable. Shared Gaussian
heads/scales and a 20/48-frame interface are adaptations, not exact author code.
"""

import math
from collections.abc import Mapping

import torch
from torch import Tensor, nn


def apply_future_rope(features: Tensor, frame_numbers: Tensor) -> Tensor:
    """Rotate adjacent feature pairs by future-frame phase (base 10000).

    features [...,H,D] has even D; frame_numbers [H] counts future frames.
    Trigonometry/rotation use float32 for half inputs and retain float64 for
    numerical checks. This rotates repeated future context, not player slots.
    """
    if features.ndim < 2 or features.shape[-1] % 2 or features.shape[-1] == 0:
        raise ValueError('RoPE requires [...,H,D] with positive even D')
    if frame_numbers.shape != (features.shape[-2],):
        raise ValueError('RoPE frame_numbers must have shape [H]')
    working = features.float() if features.dtype in (torch.float16, torch.bfloat16) else features
    frequencies = torch.exp(torch.arange(0, features.shape[-1], 2, device=features.device,
                                         dtype=working.dtype) * (-math.log(10000.0) / features.shape[-1]))
    phase = frame_numbers.to(device=features.device, dtype=working.dtype)[:, None] * frequencies
    even, odd = working[..., 0::2], working[..., 1::2]
    rotated = torch.stack((even * phase.cos() - odd * phase.sin(),
                           even * phase.sin() + odd * phase.cos()), dim=-1)
    return rotated.flatten(-2).to(dtype=features.dtype)


class _MaskedTransformer(nn.Module):
    """Pre-norm softmax attention/FFN, explicit matmuls and finite empty rows."""

    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.projection = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.feedforward = nn.Sequential(nn.Linear(width, 2 * width), nn.SiLU(),
                                          nn.Dropout(dropout), nn.Linear(2 * width, width))
        self.dropout = nn.Dropout(dropout)

    def forward(self, features, valid, bias=None):
        n, length, width = features.shape
        features = features.masked_fill(~valid[..., None], 0.0)
        normalized = self.norm1(features).masked_fill(~valid[..., None], 0.0)
        qkv = self.qkv(normalized).reshape(n, length, 3, self.heads, width // self.heads)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        # Explicit math attention avoids nondeterministic fused attention
        # backward. Disable autocast only for score/probability contractions.
        with torch.autocast(device_type=features.device.type, enabled=False):
            dtype = torch.float64 if query.dtype == torch.float64 else torch.float32
            scores = query.to(dtype) @ key.to(dtype).transpose(-1, -2) / math.sqrt(width // self.heads)
            if bias is not None:
                scores = scores + bias.to(dtype)
            safe = valid.clone()
            safe[:, 0] |= ~valid.any(dim=1)
            scores = scores.masked_fill(~safe[:, None, None, :], -torch.inf)
            probability = self.dropout(scores.softmax(-1))
            attended = (probability @ value.to(dtype)).transpose(1, 2).reshape(n, length, width)
        features = features + self.dropout(self.projection(attended.to(value.dtype)))
        features = features.masked_fill(~valid[..., None], 0.0)
        features = features + self.dropout(self.feedforward(self.norm2(features)))
        return features.masked_fill(~valid[..., None], 0.0)


class _ReconstructedSqueezeFormer(nn.Module):
    """Temporal attention plus local depthwise/pointwise convolution substitute.

    Exact squeezeFormer sublayers, compression and normalization were not
    published in the supplied diagram. This preserves its temporal position in
    V1 and adds local motion mixing; it makes no source-numerical parity claim.
    """

    def __init__(self, width, heads, dropout):
        super().__init__()
        self.temporal_attention = _MaskedTransformer(width, heads, dropout)
        self.convolution_norm = nn.LayerNorm(width)
        self.local_convolution = nn.Sequential(nn.Conv1d(width, width, 3, padding=1, groups=width),
                                               nn.SiLU(), nn.Conv1d(width, width, 1))
        self.dropout = nn.Dropout(dropout)

    def forward(self, features, valid):
        features = self.temporal_attention(features, valid)
        local = self.convolution_norm(features).masked_fill(~valid[..., None], 0.0)
        local = self.local_convolution(local.transpose(1, 2)).transpose(1, 2)
        return (features + self.dropout(local)).masked_fill(~valid[..., None], 0.0)


class SpatioTemporalEncoderBlockV1(nn.Module):
    """Diagram V1: [B*P,T,D] temporal squeeze, then [B*T,P,D] player attention."""

    def __init__(self, width, heads, dropout):
        super().__init__()
        self.squeeze_former = _ReconstructedSqueezeFormer(width, heads, dropout)
        self.player_transformer = _MaskedTransformer(width, heads, dropout)

    def forward(self, features, observed):
        b, p, t, width = features.shape
        features = self.squeeze_former(features.reshape(b * p, t, width), observed.reshape(b * p, t))
        features = features.reshape(b, p, t, width).transpose(1, 2)
        features = self.player_transformer(features.reshape(b * t, p, width),
                                            observed.transpose(1, 2).reshape(b * t, p))
        return features.reshape(b, t, p, width).transpose(1, 2).contiguous()


class _FinalFrameSpatialBlock(nn.Module):
    """Final-frame player Transformer with observed-distance attention bias."""

    def __init__(self, width, heads, dropout):
        super().__init__()
        self.distance_log_scale = nn.Parameter(torch.full((heads,), math.log(10.0)))
        self.distance_strength = nn.Parameter(torch.ones(heads))
        self.transformer = _MaskedTransformer(width, heads, dropout)

    def forward(self, features, positions, active):
        difference = positions[:, :, None] - positions[:, None]
        distance_squared = difference.float().square().sum(-1)
        scale = self.distance_log_scale.exp().clamp_min(1e-3)
        bias = -torch.log1p(distance_squared[:, None] / scale[None, :, None, None].square())
        bias = bias * self.distance_strength[None, :, None, None]
        return self.transformer(features, active, bias)


class SpatioTemporalEncoderBlockV2(nn.Module):
    """Diagram V2: future temporal Transformer, then player Transformer."""

    def __init__(self, width, heads, dropout):
        super().__init__()
        self.temporal_transformer = _MaskedTransformer(width, heads, dropout)
        self.player_transformer = _MaskedTransformer(width, heads, dropout)

    def forward(self, features, active):
        b, p, horizon, width = features.shape
        valid = active[:, :, None].expand(b, p, horizon)
        features = self.temporal_transformer(features.reshape(b * p, horizon, width), valid.reshape(b * p, horizon))
        features = features.reshape(b, p, horizon, width).transpose(1, 2)
        features = self.player_transformer(features.reshape(b * horizon, p, width),
                                            valid.transpose(1, 2).reshape(b * horizon, p))
        return features.reshape(b, horizon, p, width).transpose(1, 2).contiguous()


def masked_acceleration(velocities: Tensor, observed: Tensor) -> Tensor:
    """10 Hz vector acceleration from adjacent observed velocities only.

    First observed frames, missing frames and frames following a gap have zero
    acceleration. No raw acceleration magnitude or missing value enters a diff.
    """
    velocity = velocities.masked_fill(~observed[..., None], 0.0)
    consecutive = observed[..., 1:] & observed[..., :-1]
    difference = ((velocity[..., 1:, :] - velocity[..., :-1, :]) * 10.0)
    difference = difference.masked_fill(~consecutive[..., None], 0.0)
    return torch.cat((torch.zeros_like(velocity[..., :1, :]), difference), dim=-2)


class RoPERecurrentModel(nn.Module):
    """Fifth-place block-order reconstruction on the common source-scaled inputs.

    Defaults follow image6's depths: V1=4, final spatial=2, parallel BiLSTM/
    BiGRU=2 layers each, future V2=2. hidden_dim=128/decoder_dim=64 are local
    practical widths. Author's 36-frame input is adapted to common 20 frames.

    Required fields: dynamic[B,P,20,10], static[B,P,12], boolean player_mask
    [B,P]/history_mask[B,20], physical canonical positions/velocities/orientation
    [B,P,20,2], ball[B,2], unbatched target_mean/std[2]. Optional raw_motion
    [B,P,20,6] is canonical x,y,s,a,mathematical dir,o (angles in degrees).
    When supplied, x/y,s,dir,o reconstruct physical motion; raw a is ignored.
    Acceleration is always derived from adjacent masked velocity at 10 Hz.

    No labels or future masks are read. Mean/raw_variance[B,P,H,2], auxiliary
    mean/raw_variance[B,P,H,4] follow the shared Gaussian-head contract. Primary
    increments predict previous-frame physical deltas in std units; accumulate
    in FP32 and normalize total physical displacement once. Auxiliaries are
    separate normalized frame-difference predictions, not derivatives of mean.
    recurrent_decoder='parallel'|'bilstm'|'bigru'|'none'; rotary=True|False.
    """

    def __init__(self, hidden_dim=128, decoder_dim=64, layers=4, heads=4, horizon=48,
                 dropout=0.05, final_spatial_layers=2, recurrent_layers=2, future_layers=2,
                 recurrent_decoder='parallel', rotary=True, cudnn_recurrent=True):
        super().__init__()
        for name, value in dict(hidden_dim=hidden_dim, decoder_dim=decoder_dim, layers=layers,
                                heads=heads, horizon=horizon, final_spatial_layers=final_spatial_layers,
                                recurrent_layers=recurrent_layers, future_layers=future_layers).items():
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        if hidden_dim % heads or decoder_dim % 2:
            raise ValueError('hidden_dim must divide into heads; decoder_dim must be even for RoPE')
        if not math.isfinite(dropout) or not 0 <= dropout < 1:
            raise ValueError('dropout must be in [0,1)')
        if recurrent_decoder not in ('parallel', 'bilstm', 'bigru', 'none'):
            raise ValueError('recurrent_decoder must be parallel, bilstm, bigru or none')
        if not isinstance(rotary, bool):
            raise ValueError('rotary must be boolean')
        if not isinstance(cudnn_recurrent, bool):
            raise ValueError('cudnn_recurrent must be boolean')
        self.cudnn_recurrent = cudnn_recurrent
        self.horizon, self.hidden_dim, self.decoder_dim = horizon, hidden_dim, decoder_dim
        self.recurrent_decoder, self.rotary = recurrent_decoder, rotary
        self.temporal_projection = nn.Sequential(nn.Linear(20, hidden_dim), nn.LayerNorm(hidden_dim))
        self.v1_blocks = nn.ModuleList([SpatioTemporalEncoderBlockV1(hidden_dim, heads, dropout) for _ in range(layers)])
        # Latest V1 state + source static12 + position2/ball-offset2/velocity2/orientation2.
        self.spatio_projection = nn.Sequential(nn.Linear(hidden_dim + 20, hidden_dim), nn.SiLU(), nn.LayerNorm(hidden_dim))
        self.final_spatial_blocks = nn.ModuleList([
            _FinalFrameSpatialBlock(hidden_dim, heads, dropout) for _ in range(final_spatial_layers)])
        self.future_projection = nn.Linear(hidden_dim, decoder_dim)
        self.phase_projection = nn.Sequential(nn.Linear(decoder_dim + 3, decoder_dim), nn.SiLU(), nn.LayerNorm(decoder_dim))
        rnn_dropout = dropout if recurrent_layers > 1 else 0.0
        self.bilstm = nn.LSTM(decoder_dim, decoder_dim, num_layers=recurrent_layers,
                             bidirectional=True, batch_first=True, dropout=rnn_dropout) if recurrent_decoder in ('parallel', 'bilstm') else None
        self.bigru = nn.GRU(decoder_dim, decoder_dim, num_layers=recurrent_layers,
                           bidirectional=True, batch_first=True, dropout=rnn_dropout) if recurrent_decoder in ('parallel', 'bigru') else None
        branch_width = decoder_dim * (4 if recurrent_decoder == 'parallel' else 2)
        if recurrent_decoder == 'none':
            branch_width = decoder_dim
        self.recurrent_projection = nn.Linear(branch_width, hidden_dim)
        self.skip_projection = nn.Linear(decoder_dim, hidden_dim, bias=False)
        self.future_norm = nn.LayerNorm(hidden_dim)
        self.v2_blocks = nn.ModuleList([SpatioTemporalEncoderBlockV2(hidden_dim, heads, dropout) for _ in range(future_layers)])
        self.dropout = nn.Dropout(dropout)
        self.increment_head = nn.Linear(hidden_dim, 2)
        self.raw_variance_head = nn.Linear(hidden_dim, 2)
        self.auxiliary_mean_head = nn.Linear(hidden_dim, 4)
        self.auxiliary_raw_variance_head = nn.Linear(hidden_dim, 4)

    def _inputs(self, batch):
        dynamic = batch['dynamic']
        if dynamic.ndim != 4 or dynamic.shape[2:] != (20, 10) or min(dynamic.shape[:2]) < 1:
            raise ValueError('dynamic must have shape [B,P,20,10] with B,P positive')
        b, p = dynamic.shape[:2]
        shapes = dict(static=(b, p, 12), player_mask=(b, p), history_mask=(b, 20),
                      positions=(b, p, 20, 2), velocities=(b, p, 20, 2),
                      orientation=(b, p, 20, 2), ball=(b, 2), target_mean=(2,), target_std=(2,))
        for name, shape in shapes.items():
            if batch[name].shape != shape:
                raise ValueError(f'{name} must have shape {shape}')
        for name in ('player_mask', 'history_mask'):
            if batch[name].dtype != torch.bool or batch[name].device != dynamic.device:
                raise ValueError(f'{name} must be boolean on the dynamic device')
        active = batch['player_mask'] & batch['history_mask'].any(1, keepdim=True)
        observed = active[:, :, None] & batch['history_mask'][:, None, :]
        clean = {}
        for name in ('dynamic', 'positions', 'velocities', 'orientation', 'static', 'ball'):
            value = batch[name]
            if not value.is_floating_point() or value.device != dynamic.device:
                raise ValueError(f'{name} must be floating point on the dynamic device')
            mask = observed if name in ('dynamic', 'positions', 'velocities', 'orientation') else active if name == 'static' else active.any(1)
            clean[name] = value.masked_fill(~mask[..., None], 0.0)
        if 'raw_motion' in batch:
            raw = batch['raw_motion']
            if raw.shape != (b, p, 20, 6) or not raw.is_floating_point() or raw.device != dynamic.device:
                raise ValueError('raw_motion must be floating [B,P,20,6] on the input device')
            # Source raw a is not used; temporal acceleration needs signed x/y.
            raw = raw[..., (0, 1, 2, 4, 5)].masked_fill(~observed[..., None], 0.0)
            if not torch.isfinite(raw).all():
                raise ValueError('Nonfinite valid raw_motion')
            clean['positions'] = raw[..., :2]
            direction, facing = torch.deg2rad(raw[..., 3]), torch.deg2rad(raw[..., 4])
            clean['velocities'] = torch.stack((direction.cos(), direction.sin()), dim=-1) * raw[..., 2:3]
            clean['orientation'] = torch.stack((facing.cos(), facing.sin()), dim=-1).masked_fill(~observed[..., None], 0.0)
        for name, value in clean.items():
            if not torch.isfinite(value).all():
                raise ValueError(f'Nonfinite valid {name}')
        for name in ('target_mean', 'target_std'):
            value = batch[name]
            if not value.is_floating_point() or not torch.isfinite(value).all():
                raise ValueError(f'{name} must be finite floating point')
            clean[name] = value.to(device=dynamic.device, dtype=torch.float32)
        if not (clean['target_std'] > 0).all():
            raise ValueError('target_std must be positive')
        return clean, active, observed

    def forward(self, batch: Mapping[str, Tensor]) -> dict[str, Tensor]:
        clean, active, observed = self._inputs(batch)
        dynamic = clean['dynamic']
        b, p = dynamic.shape[:2]
        clock = torch.arange(20, device=dynamic.device)[None, :].expand(b, -1)
        last = clock.masked_fill(~batch['history_mask'], -1).amax(1).clamp_min(0)
        latest = {name: clean[name].gather(2, last[:, None, None, None].expand(b, p, 1, 2)).squeeze(2)
                  for name in ('positions', 'velocities', 'orientation')}
        phase = (clock - last[:, None]).to(dynamic.dtype) / 20.0
        phase = phase[:, None, :, None].expand(b, p, 20, 1)
        acceleration = masked_acceleration(clean['velocities'], observed)
        physical = torch.cat(((clean['positions'] - latest['positions'][:, :, None]) / 25.0,
                              clean['velocities'] / 10.0, acceleration / 20.0,
                              clean['orientation'], phase, phase.exp()), dim=-1)
        features = self.temporal_projection(torch.cat((dynamic, physical), dim=-1))
        features = features.masked_fill(~observed[..., None], 0.0)
        for block in self.v1_blocks:
            features = block(features, observed)
        pooled = features.gather(2, last[:, None, None, None].expand(b, p, 1, self.hidden_dim)).squeeze(2)
        center = dynamic.new_tensor([60.0, 26.65])
        last_geometry = torch.cat(((latest['positions'] - center) / 25.0,
                                   (clean['ball'][:, None] - latest['positions']) / 25.0,
                                   latest['velocities'] / 10.0, latest['orientation']), dim=-1)
        context = self.spatio_projection(torch.cat((pooled, clean['static'], last_geometry), dim=-1))
        context = context.masked_fill(~active[..., None], 0.0)
        for block in self.final_spatial_blocks:
            context = block(context, latest['positions'], active)
        future = self.future_projection(context)[:, :, None].expand(b, p, self.horizon, self.decoder_dim)
        numbers = torch.arange(1, self.horizon + 1, device=dynamic.device, dtype=torch.float32)
        if self.rotary:
            future = apply_future_rope(future, numbers)
        output_phase = torch.stack((numbers / 10.0, numbers / self.horizon, torch.exp(-numbers / 10.0)), dim=-1)
        output_phase = output_phase[None, None].expand(b, p, self.horizon, 3).to(future.dtype)
        recurrent_input = self.phase_projection(torch.cat((future, output_phase), dim=-1))
        recurrent_input = recurrent_input.reshape(b * p, self.horizon, self.decoder_dim)
        branches = []
        # cuDNN RNN dropout keeps a backend-specific opaque RNG state that is
        # not captured by torch.cuda.get_rng_state_all(). Explicit opt-out uses
        # ordinary Torch RNG for pass-boundary replay in separately named runs.
        with torch.backends.cudnn.flags(enabled=self.cudnn_recurrent):
            if self.bilstm is not None:
                branches.append(self.bilstm(recurrent_input)[0])
            if self.bigru is not None:
                branches.append(self.bigru(recurrent_input)[0])
        recurrent = torch.cat(branches, dim=-1) if branches else recurrent_input
        future = self.future_norm(self.recurrent_projection(recurrent)
                                  + self.skip_projection(recurrent_input))
        future = self.dropout(future).reshape(b, p, self.horizon, self.hidden_dim)
        future = future.masked_fill(~active[:, :, None, None], 0.0)
        for block in self.v2_blocks:
            future = block(future, active)
        # Head increments are uncentered std-unit previous-frame deltas. Even
        # under autocast, accumulation/affine normalization is FP32, once.
        displacement = self.increment_head(future).float().cumsum(2) * clean['target_std']
        output = {'mean': (displacement - clean['target_mean']) / clean['target_std'],
                  'raw_variance': self.raw_variance_head(future),
                  'auxiliary_mean': self.auxiliary_mean_head(future),
                  'auxiliary_raw_variance': self.auxiliary_raw_variance_head(future)}
        return {name: value.masked_fill(~active[:, :, None, None], 0.0) for name, value in output.items()}
