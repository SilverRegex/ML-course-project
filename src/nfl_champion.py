"""PyTorch adaptation of chack3's NFL 2026 first-place training model, v13.

The dynamic stem has seven unpadded kernel-3 convolutions: 20 input frames
become 18, 14, 10, then 6 frames across the stem and three residual blocks.
Only then is the last frame selected. Each residual skips the first four
frames, preserving the reference's alignment with the latest observation.

All player slots, including padding, pass through BatchNorm in both stems,
the merge layer, and the convolutional head. Consequently, training BatchNorm
statistics depend on padding, as in the reference. In evaluation, padded
players cannot affect valid players because attention masks their keys and
values. Outputs for padded players must be excluded by the caller's loss.
Variance outputs are raw; the caller applies softplus and any variance floor.
"""

from collections.abc import Mapping
from copy import deepcopy

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class _Block(nn.Module):
    """Two pre-activated convolutions with the reference's BatchNorm order."""

    def __init__(self, dim: int, kernel_size: int = 3,
                 groups: int = 1, padding: int = 0):
        super().__init__()
        self.block = nn.Sequential(
            nn.BatchNorm1d(dim),
            nn.SiLU(),
            nn.Conv1d(dim, dim, kernel_size, groups=groups,
                      padding=padding, bias=False),
            nn.BatchNorm1d(dim),
            nn.SiLU(),
            nn.Conv1d(dim, dim, kernel_size, groups=groups,
                      padding=padding, bias=False),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class _ResBlock(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 3):
        super().__init__()
        self.block = _Block(dim, kernel_size, padding=(kernel_size - 1) // 2)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.block(x)


class _SequenceStem(nn.Module):
    def __init__(self, input_dim: int, feature_multiplier: int):
        super().__init__()
        dim = input_dim * feature_multiplier
        self.stem = nn.Conv1d(input_dim, dim, kernel_size=3,
                              groups=input_dim, bias=False)
        self.blocks = nn.ModuleList([
            _Block(dim, groups=input_dim),
            _Block(dim, groups=input_dim),
            _Block(dim, groups=input_dim // 2),
        ])
        self.crop = 4

    def forward(self, x: Tensor) -> Tensor:
        x = self.stem(x)
        for block in self.blocks:
            x = x[:, :, self.crop:] + block(x)
        return x


class _PlayerAttentionLayer(nn.Module):
    """Pre-norm player attention followed by a SwiGLU feedforward residual."""

    def __init__(self, hidden_dim: int, heads: int, dropout: float):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            hidden_dim, heads, dropout=dropout, batch_first=True,
        )
        self.linear1_w1 = nn.Linear(hidden_dim, 4 * hidden_dim)
        self.linear1_w2 = nn.Linear(hidden_dim, 4 * hidden_dim)
        self.linear2 = nn.Linear(4 * hidden_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: Tensor, key_padding_mask: Tensor) -> Tensor:
        normalized = self.norm1(x)
        attended, _ = self.self_attn(
            normalized, normalized, normalized,
            key_padding_mask=key_padding_mask, need_weights=False,
        )
        x = x + self.dropout1(attended)
        normalized = self.norm2(x)
        gated = self.linear1_w1(normalized) * F.silu(self.linear1_w2(normalized))
        return x + self.dropout2(self.linear2(self.dropout(gated)))


class _PlayerEncoder(nn.Module):
    def __init__(self, layer: _PlayerAttentionLayer, layers: int):
        super().__init__()
        # The reference clones one initialized layer rather than initializing
        # each layer separately. Parameters remain independently trainable.
        self.layers = nn.ModuleList([deepcopy(layer) for _ in range(layers)])

    def forward(self, x: Tensor, key_padding_mask: Tensor) -> Tensor:
        for layer in self.layers:
            x = layer(x, key_padding_mask)
        return x


class _Head(nn.Module):
    def __init__(self, decoder_dim: int):
        super().__init__()
        self.model = nn.Sequential(_ResBlock(decoder_dim), _ResBlock(decoder_dim))
        self.head_mu = nn.Sequential(nn.Conv1d(decoder_dim, 2, kernel_size=1))
        self.head_var = nn.Sequential(nn.Conv1d(decoder_dim, 2, kernel_size=1))
        self.head_aux_mu = nn.Sequential(nn.Conv1d(decoder_dim, 4, kernel_size=1))
        self.head_aux_var = nn.Sequential(nn.Conv1d(decoder_dim, 4, kernel_size=1))

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        x = self.model(x)
        return (self.head_mu(x), self.head_var(x),
                self.head_aux_mu(x), self.head_aux_var(x))


class ChampionModel(nn.Module):
    """Predict per-player future trajectories and four auxiliary quantities.

    ``forward`` accepts a mapping with floating-point ``dynamic`` of shape
    ``[B, P, 20, dynamic_dim]``, floating-point ``static`` of shape ``[B, P, 12]``,
    and boolean ``player_mask`` of shape ``[B, P]`` (True means valid).
    Every sample must contain at least one valid player.

    The returned dictionary contains ``mean`` and ``raw_variance``, each of
    shape ``[B, P, horizon, 2]``, plus ``auxiliary_mean`` and
    ``auxiliary_raw_variance``, each of shape ``[B, P, horizon, 4]``.
    Defaults reproduce the reference's 640-channel dynamic stem, 64-channel
    static stem, 256-channel merge, three attention layers with 1024-wide
    feedforward projections, and 32-channel, 48-frame convolutional decoder.
    """

    def __init__(self, dynamic_dim: int = 10, horizon: int = 48,
                 hidden_dim: int = 256, feature_multiplier: int = 64,
                 decoder_dim: int = 32, layers: int = 3, heads: int = 8,
                 dropout: float = 0.05):
        super().__init__()
        dimensions = dict(dynamic_dim=dynamic_dim, horizon=horizon,
                          hidden_dim=hidden_dim, feature_multiplier=feature_multiplier,
                          decoder_dim=decoder_dim, layers=layers, heads=heads)
        for name, value in dimensions.items():
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f'{name} must be a positive integer')
        if dynamic_dim < 2 or (dynamic_dim * feature_multiplier) % (dynamic_dim // 2):
            raise ValueError('dynamic_dim // 2 must be positive and divide the stem width')
        if hidden_dim % heads:
            raise ValueError('hidden_dim must be divisible by heads')
        if not 0.0 <= dropout <= 1.0:
            raise ValueError('dropout must be between zero and one')

        self.dynamic_dim = dynamic_dim
        self.horizon = horizon
        self.hidden_dim = hidden_dim
        self.decoder_dim = decoder_dim
        self.sequence_stem = _SequenceStem(dynamic_dim, feature_multiplier)
        self.feature_stem = nn.Sequential(
            nn.Conv1d(12, feature_multiplier, kernel_size=1, bias=False),
            nn.BatchNorm1d(feature_multiplier),
            nn.SiLU(),
        )
        self.merge_layer = nn.Sequential(
            nn.Conv1d((dynamic_dim + 1) * feature_multiplier, hidden_dim,
                      kernel_size=1, bias=False),
            nn.BatchNorm1d(hidden_dim),
            _ResBlock(hidden_dim, kernel_size=1),
            _ResBlock(hidden_dim, kernel_size=1),
            nn.BatchNorm1d(hidden_dim),
        )
        encoder_layer = _PlayerAttentionLayer(hidden_dim, heads, dropout)
        self.encoder = _PlayerEncoder(encoder_layer, layers)
        self.pred_sequence_layer = nn.Sequential(
            nn.Conv1d(hidden_dim, horizon * decoder_dim, kernel_size=1),
        )
        self.head = _Head(decoder_dim)

    def forward(self, batch: Mapping[str, Tensor]) -> dict[str, Tensor]:
        dynamic = batch['dynamic']
        static = batch['static']
        player_mask = batch['player_mask']
        if dynamic.ndim != 4 or dynamic.shape[2:] != (20, self.dynamic_dim):
            raise ValueError(f'dynamic must have shape [B, P, 20, {self.dynamic_dim}]')
        batch_size, players = dynamic.shape[:2]
        if static.shape != (batch_size, players, 12):
            raise ValueError('static must have shape [B, P, 12]')
        if player_mask.shape != (batch_size, players):
            raise ValueError('player_mask must have shape [B, P]')
        if player_mask.dtype != torch.bool:
            raise TypeError('player_mask must have boolean dtype')
        if batch_size == 0 or players == 0 or not player_mask.any(dim=1).all():
            raise ValueError('Each sample must contain at least one valid player')

        dynamic = dynamic.permute(0, 1, 3, 2).reshape(
            batch_size * players, self.dynamic_dim, 20,
        )
        static = static.reshape(batch_size * players, 12, 1)
        dynamic = self.sequence_stem(dynamic)[:, :, -1:]
        static = self.feature_stem(static)
        x = self.merge_layer(torch.cat((dynamic, static), dim=1))
        x = x.reshape(batch_size, players, self.hidden_dim).contiguous()
        x = self.encoder(x, key_padding_mask=~player_mask)
        x = x.reshape(batch_size * players, self.hidden_dim, 1)
        x = self.pred_sequence_layer(x)
        x = x.reshape(batch_size * players, self.decoder_dim, self.horizon)
        outputs = self.head(x)
        names = ('mean', 'raw_variance', 'auxiliary_mean', 'auxiliary_raw_variance')
        return {
            name: output.reshape(batch_size, players, -1, self.horizon)
                        .permute(0, 1, 3, 2).contiguous()
            for name, output in zip(names, outputs)
        }
