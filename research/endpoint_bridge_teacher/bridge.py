"""Endpoint and conditional path models. The release-only prediction API takes no labels."""
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'research/flight_corridor'))
from features import anchor, load_split, sha, require, EXTRACT, RAW, KEY


def release_inputs(split):
    idx = np.arange(len(split.horizons))
    xy = split.path[:, 0]
    end = split.path[idx, split.horizons]
    knots = anchor(split.path, split.horizons)[:, 1:]
    signed = split.axes
    blocks = [split.receiver[:, None], split.horizons[:, None] / 20,
              (xy - [60, 26.65]) * signed / [60, 26.65],
              (split.landing - xy) * signed / 20, (split.passer - xy) * signed / 20,
              ((knots - xy[:, None]) * signed[:, None] / 10).reshape(len(xy), -1),
              (split.path[:, 1] - xy) * signed,
              (end - split.path[idx, split.horizons - 1]) * signed,
              (split.landing - end) * signed / 10]
    context = np.concatenate(blocks, axis=1).astype('float32')
    require(context.shape == (len(xy), 22) and np.isfinite(context).all(), 'Invalid release context')
    u = np.minimum(np.arange(1, split.mask.shape[1] + 1) / split.horizons[:, None], 1.)
    return torch.from_numpy(context), torch.from_numpy(u.astype('float32'))


def signed_residual(split, xy):
    residual = np.zeros((*split.mask.shape, 2), dtype='float32')
    base = split.rows[['pred_x', 'pred_y']].to_numpy()
    residual[split.track, split.step-1] = (xy - base) * split.axes[split.track]
    return torch.from_numpy(residual)


class EndpointLaw(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(22, 32), nn.SiLU(), nn.Linear(32, 5))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        raw = self.net(x)
        sx, sy = (.05 + F.softplus(raw[:, 2:4])).unbind(-1)
        rho = .95 * raw[:, 4].tanh()
        factor = torch.stack((sx, torch.zeros_like(sx), sy*rho, sy*torch.sqrt(1-rho.square())), -1)
        return raw[:, :2], factor.reshape(-1, 2, 2)

    def objective(self, x, endpoint):
        mean, factor = self(x)
        white = torch.linalg.solve_triangular(factor, (endpoint-mean).unsqueeze(-1), upper=False)
        return (.5 * white.square().sum((1, 2)) + factor.diagonal(dim1=1, dim2=2).log().sum(1)).mean()


class ConditionalBridge(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(27, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 6))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def coefficients(self, x, e):
        s = torch.tanh(e / 2.)
        pair = s[..., :1] * s[..., 1:]
        x = torch.cat((x, s, s[..., :1].square(), pair, s[..., 1:].square()), -1)
        return self.net(x).unflatten(-1, (3, 2))

    @staticmethod
    def path(u, e, coeff):
        b = torch.stack(((1-u).square(), 2*u*(1-u), u.square()), -1)
        gate = 16 * (u*(1-u)).square()
        return u.square().unsqueeze(-1)*e[:, None] + gate.unsqueeze(-1)*torch.bmm(b, coeff)

    def forward(self, x, u, e):
        return self.path(u, e, self.coefficients(x, e))


def sigma_points(mean, chol):
    columns = chol.transpose(1, 2) * np.sqrt(2.)
    return torch.cat((mean[:, None]+columns, mean[:, None]-columns), 1)


@torch.inference_mode()
def predict_release(split, law, point_bridge, teacher):
    x, u = release_inputs(split)
    mean, chol = law(x)
    spread = sigma_points(mean, chol)
    centered = (spread - mean[:, None]).double()
    torch.testing.assert_close(spread.mean(1), mean, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(centered.transpose(1,2) @ centered / 4, chol.double() @ chol.double().transpose(1,2), atol=1e-5, rtol=2e-6)
    results = {}
    for name, model, points in [('point', point_bridge, mean[:, None].expand(-1,4,-1)),
                                ('teacher_mean', teacher, mean[:, None].expand(-1,4,-1)),
                                ('marginal', teacher, spread)]:
        # The endpoint ramp is linear. Average the conditional coefficients once
        # and use the common analytic endpoint mean to keep terminal anchors exact.
        coeff = model.coefficients(x[:,None].expand(-1,4,-1), points)
        delta = model.path(u, mean, coeff.mean(1))
        sample = slice(0, min(64,len(x)))
        explicit = torch.stack([model(x[sample], u[sample], points[sample,j]) for j in range(4)]).mean(0)
        torch.testing.assert_close(delta[sample],explicit,atol=4e-6,rtol=2e-6)
        if name != 'marginal':
            torch.testing.assert_close(delta,model(x,u,mean),atol=3e-6,rtol=2e-6)
        assert torch.equal(delta[np.arange(len(x)),split.horizons-1],mean)
        results[name] = original_xy(split,delta)
    return results, mean, chol


def original_xy(split, delta):
    return split.rows[['pred_x','pred_y']].to_numpy() + delta.detach().numpy()[split.track,split.step-1] * split.axes[split.track]
