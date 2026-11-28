"""A per-player continuous pushforward with an exact, sample-free mean."""
import math

import torch
from torch import nn


class PathLaw(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(269, 64), nn.SiLU())
        self.controls = nn.Linear(64, 32)
        nn.init.zeros_(self.controls.weight)
        nn.init.zeros_(self.controls.bias)
        self.register_buffer('velocity', torch.tensor([[0., 0.], [.35, 0.], [0., .35], [0., 0.]]))

    def forward(self, features, lengths, steps):
        hidden = self.embed(features.masked_fill(lengths[..., None] == 0, 0.))
        controls = self.controls(hidden).reshape(*lengths.shape, 4, 4, 2) + self.velocity[:, None, :]
        time = torch.arange(1, steps + 1, device=features.device)
        phase = (time / lengths.clamp_min(1)[..., None]).clamp_max(1.)
        basis = torch.stack(((1-phase)**3, 3*phase*(1-phase)**2, 3*phase**2*(1-phase), phase**3), -1)
        curves = torch.einsum('...ht,...ktc->...hkc', basis, controls) * (time / 10.)[:, None, None]
        return curves.masked_fill((time > lengths[..., None])[..., None, None], 0.)


def expected_offset(curves):
    return curves[..., 0, :]


def latent_basis(uniforms):
    first, second = (math.sqrt(3.) * uniforms).unbind(-1)
    return torch.stack((first, second, first * second), -1)


def draws(curves, uniforms):
    return expected_offset(curves).unsqueeze(-3) + torch.einsum(
        '...hkc,...sk->...shc', curves[..., 1:, :], latent_basis(uniforms))


def loss_for(arm, curves, target, lengths, uniforms=None):
    mask = torch.arange(1, target.shape[-2]+1, device=target.device) <= lengths[..., None]
    target = target.double().masked_fill(~mask[..., None], 0.)
    curves = curves.double().masked_fill(~mask[..., None, None], 0.)
    if arm == 'mean_only':
        return (expected_offset(curves)-target).square().sum() / (2*lengths.sum())
    if arm != 'continuous' or uniforms is None or uniforms.shape[-1] != 4:
        raise ValueError('Expected two independent 2D draws per Monte Carlo pair')
    first = draws(curves, uniforms[..., :2].double())
    second = draws(curves, uniforms[..., 2:].double())
    norm = lambda value: torch.linalg.vector_norm(value.flatten(-2), dim=-1)
    distance = (norm(first - target.unsqueeze(-3)) + norm(second - target.unsqueeze(-3)) - norm(first - second)) / 2
    return (distance.mean(-1) * (lengths.double()/2).sqrt()).sum() / lengths.sum()
