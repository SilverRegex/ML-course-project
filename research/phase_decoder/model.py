"""A shared trajectory-level residual in canonical physical yards."""
from pathlib import Path
import sys

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from nfl_path_models import cubic_bspline_basis


def spline_table(clock):
    if clock not in ('physical', 'arrival'):
        raise ValueError('Unknown spline clock')
    horizons = torch.arange(1, 49, dtype=torch.float64)[:, None]
    frames = torch.arange(1, 49, dtype=torch.float64)[None, :].expand(48, -1)
    duration = horizons * .1 if clock == 'arrival' else 4.8
    # Omit the coefficient fixed at zero at the forecast origin.
    return cubic_bspline_basis(frames * .1, 10, duration)[..., 1:].float()


class PhaseDecoder(nn.Module):
    def __init__(self, clock):
        super().__init__()
        self.clock = clock
        self.register_buffer('basis', spline_table(clock), persistent=False)
        self.hidden = nn.Linear(269, 128)
        self.output = nn.Linear(128, 18)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, features, horizon):
        controls = self.output(torch.nn.functional.silu(self.hidden(features))).reshape(-1, 9, 2)
        return self.basis[horizon - 1].bmm(controls), controls


@torch.no_grad()
def champion_features(model, batch):
    dynamic, static, mask = (batch[k] for k in ('dynamic', 'static', 'player_mask'))
    requested = batch['requested_player_mask']
    b, p = mask.shape
    d = model.sequence_stem(dynamic.permute(0, 1, 3, 2).reshape(b*p, 10, 20))
    s = model.feature_stem(static.reshape(b*p, 12, 1))
    m = model.merge_layer(torch.cat((d[:, :, -1:], s), 1))
    context = model.encoder(m.reshape(b, p, 256).contiguous(), key_padding_mask=~mask)[requested]
    projection = model.pred_sequence_layer(context[:, :, None]).reshape(-1, 32, 48)
    mean = model.head.head_mu(model.head.model(projection)).transpose(1, 2).contiguous()
    length = batch['forecast_horizon'][:, None].expand_as(mask)[requested]
    arrival = mean[torch.arange(len(length)), length-1]
    features = torch.cat((context, mean[:, [0, 7, 15, 31, 47]].flatten(1), arrival,
                          length[:, None].float()/48), 1)
    return features, mean, length
