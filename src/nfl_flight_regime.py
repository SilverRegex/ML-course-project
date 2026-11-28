"""Two residual trajectory decoders with a fixed play-level pass-flight gate."""
import torch
from torch import nn


def flight_weight(horizon, shift, routed):
    if (horizon.ndim != 1 or shift.shape != horizon.shape or shift.device != horizon.device
            or horizon.dtype not in (torch.int32, torch.int64) or shift.dtype not in (torch.int32, torch.int64)
            or (horizon > 48).any() or (shift < 0).any() or (shift >= horizon).any()):
        raise ValueError('Expected 0 <= origin shift < forecast horizon <= 48')
    duration = (horizon - shift).float()
    return torch.sigmoid((duration - 15.) / 3.) if routed else torch.full_like(duration, .5)


class FlightRegimeExperts(nn.Module):
    def __init__(self, routed):
        super().__init__()
        self.routed = routed
        self.experts = nn.ModuleList(nn.Sequential(nn.Conv1d(32, 64, 3, padding=1), nn.SiLU(),
                                                   nn.Conv1d(64, 32, 1)) for _ in range(2))
        for expert in self.experts:
            nn.init.zeros_(expert[-1].weight)
            nn.init.zeros_(expert[-1].bias)

    def forward(self, states, horizon, shift):
        if states.ndim != 4 or states.shape[0] != len(horizon) or states.shape[2:] != (32, 48):
            raise ValueError('Expected native decoder states shaped [plays, players, 32, 48]')
        weight = flight_weight(horizon, shift, self.routed)[:, None, None, None]
        short, long = (expert(states.flatten(0, 1)).reshape_as(states) for expert in self.experts)
        return states + (1 - weight) * short + weight * long


def native_states(parent, observations):
    active = observations['player_mask']
    count, players = active.shape
    dynamic = observations['dynamic'].permute(0, 1, 3, 2).reshape(-1, 10, 20)
    dynamic = parent.sequence_stem(dynamic)[..., -1:]
    static = parent.feature_stem(observations['static'].reshape(-1, 12, 1))
    merged = parent.merge_layer(torch.cat((dynamic, static), dim=1)).reshape(count, players, -1).contiguous()
    context = parent.encoder(merged, key_padding_mask=~active)
    projected = parent.pred_sequence_layer(context.reshape(-1, parent.hidden_dim, 1)).reshape(-1, 32, 48)
    return parent.head.model(projected).reshape(count, players, 32, 48)


def native_outputs(parent, states):
    heads = (parent.head.head_mu, parent.head.head_var, parent.head.head_aux_mu, parent.head.head_aux_var)
    names = ('mean', 'raw_variance', 'auxiliary_mean', 'auxiliary_raw_variance')
    return {name: head(states.flatten(0, 1)).reshape(*states.shape[:2], -1, 48).transpose(-1, -2).contiguous()
            for name, head in zip(names, heads, strict=True)}
