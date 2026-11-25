"""Controlled GRU/attention alternative inspired by the 2nd/4th place writeups.

This is a compact reimplementation of architectural ideas, not a numerical
reproduction of a complete competition solution. Feature construction and
normalization belong to the shared dataset, not this module.
"""

from collections.abc import Mapping

import torch
from torch import Tensor, nn


class GRUInteractionModel(nn.Module):
    """Encode each player's history, attend within a play, and decode motion.

    ``forward(batch)`` consumes ``dynamic[B, P, 20, dynamic_dim]``,
    ``static[B, P, 12]`` and boolean ``player_mask[B, P]`` (True means real).
    The default dynamic channels are x/y, orientation sine/cosine, ball dx/dy,
    receiver dx/dy and velocity sine/cosine in the math angle convention.
    Inputs already use the dataset's fixed physical scales; static features
    encode scaled field coordinates, role, horizon and shift information.

    The returned dictionary contains ``mean`` and ``raw_variance`` of shape
    ``[B, P, horizon, 2]`` and ``auxiliary_mean`` and
    ``auxiliary_raw_variance`` of shape ``[B, P, horizon, 4]``. Mean is
    displacement from release, formed by summing predicted frame increments
    in normalized coordinates: yards / 4.0, with zero mean. No additional
    scaling, release-position offset or constant-velocity path is added here.

    Auxiliary channels separately predict future framewise dx, dy, ddx, ddy,
    normalized by the shared dataset's [0.4, 0.4, 0.04, 0.04] yard scales.
    These are predictions supervised against target finite differences, NOT
    numerical derivatives of ``mean`` or per-second physical quantities.
    Both raw-variance outputs are unconstrained per-horizon predictions, not
    accumulated increment variances. The loss must apply its positive
    variance transform and player/horizon masks.

    Padded inputs are excluded before encoding; padded outputs are zero.
    ``interaction=False`` disables all communication between players while
    retaining each target player's temporal and static representation.
    """

    def __init__(
        self,
        dynamic_dim: int = 10,
        horizon: int = 48,
        hidden_dim: int = 128,
        layers: int = 2,
        heads: int = 4,
        dropout: float = 0.05,
        interaction: bool = True,
    ) -> None:
        super().__init__()
        for name, value in (
            ("dynamic_dim", dynamic_dim), ("horizon", horizon),
            ("hidden_dim", hidden_dim), ("layers", layers), ("heads", heads),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if interaction and hidden_dim % heads:
            raise ValueError("hidden_dim must be divisible by heads for attention")

        self.dynamic_dim = dynamic_dim
        self.horizon = horizon
        self.interaction = interaction
        self.temporal_encoder = nn.GRU(
            dynamic_dim, hidden_dim, num_layers=layers, batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.static_encoder = nn.Sequential(
            nn.Linear(12, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim),
        )
        self.target_encoder = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim), nn.GELU(),
            nn.LayerNorm(hidden_dim), nn.Dropout(dropout),
        )
        self.spatial_attention = (
            nn.MultiheadAttention(
                hidden_dim, heads, dropout=dropout, batch_first=True,
            )
            if interaction else None
        )
        # Keep the target state explicitly alongside its attended context.
        self.decoder_input = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim), nn.GELU(),
            nn.LayerNorm(hidden_dim), nn.Dropout(dropout),
        )
        self.forecast_embedding = nn.Embedding(horizon, hidden_dim)
        # Convolution is over forecast time, never over the unordered players.
        self.temporal_decoder = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(), nn.Dropout(dropout),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
        )
        self.decoder_mlp = nn.Sequential(
            nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(), nn.Dropout(dropout),
        )
        self.mean_increment_head = nn.Linear(hidden_dim, 2)
        self.raw_variance_head = nn.Linear(hidden_dim, 2)
        self.auxiliary_mean_head = nn.Linear(hidden_dim, 4)
        self.auxiliary_raw_variance_head = nn.Linear(hidden_dim, 4)

    def forward(self, batch: Mapping[str, Tensor]) -> dict[str, Tensor]:
        dynamic = batch["dynamic"]
        static = batch["static"]
        player_mask = batch["player_mask"]
        if (
            dynamic.ndim != 4 or dynamic.shape[2:] != (20, self.dynamic_dim)
            or dynamic.shape[0] == 0 or dynamic.shape[1] == 0
        ):
            raise ValueError(
                f"dynamic must have shape [B, P, 20, {self.dynamic_dim}] with B, P > 0"
            )
        batch_size, players = dynamic.shape[:2]
        if static.shape != (batch_size, players, 12):
            raise ValueError("static must have shape [B, P, 12]")
        if player_mask.shape != (batch_size, players) or player_mask.dtype != torch.bool:
            raise ValueError("player_mask must be boolean with shape [B, P]")

        # Mask before any arithmetic: even NaN/Inf padding must not contaminate
        # valid players or parameter gradients. Real input values stay intact.
        dynamic = dynamic.masked_fill(~player_mask[:, :, None, None], 0.0)
        static = static.masked_fill(~player_mask[:, :, None], 0.0)
        _, hidden = self.temporal_encoder(
            dynamic.reshape(batch_size * players, 20, self.dynamic_dim)
        )
        temporal = hidden[-1].reshape(batch_size, players, -1)
        target = self.target_encoder(
            torch.cat((temporal, self.static_encoder(static)), dim=-1)
        ).masked_fill(~player_mask[:, :, None], 0.0)

        if self.spatial_attention is not None:
            # Attention over an entirely padded play otherwise has no finite
            # softmax. Expose one zero dummy key for such rows, then mask every
            # padded query's result. No real player ever attends to a dummy.
            attention_mask = player_mask.clone()
            attention_mask[:, 0] |= ~player_mask.any(dim=1)
            context, _ = self.spatial_attention(
                target, target, target, key_padding_mask=~attention_mask,
                need_weights=False,
            )
            context = context.masked_fill(~player_mask[:, :, None], 0.0)
        else:
            context = torch.zeros_like(target)

        state = self.decoder_input(torch.cat((target, context), dim=-1))
        forecast = state.reshape(batch_size * players, 1, -1)
        forecast = forecast + self.forecast_embedding.weight[None, :, :]
        decoded = forecast + self.temporal_decoder(
            forecast.transpose(1, 2)
        ).transpose(1, 2)
        decoded = self.decoder_mlp(decoded).reshape(
            batch_size, players, self.horizon, -1
        )
        output = {
            "mean": self.mean_increment_head(decoded).cumsum(dim=2),
            "raw_variance": self.raw_variance_head(decoded),
            "auxiliary_mean": self.auxiliary_mean_head(decoded),
            "auxiliary_raw_variance": self.auxiliary_raw_variance_head(decoded),
        }
        return {
            name: value.masked_fill(~player_mask[:, :, None, None], 0.0)
            for name, value in output.items()
        }
