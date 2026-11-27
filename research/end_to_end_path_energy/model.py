"""A native role point forecast and an optional centered four-path player distribution."""
from dataclasses import dataclass
import math
from pathlib import Path
import sys

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
from nfl_exploration_common import request_mask
from nfl_primary_path_scores import joint_scene_energy
from nfl_role_decomposition import RoleDecompositionModel


def require(ok, message):
    if not ok:
        raise ValueError(message)


def integrate(velocity, horizon, frames):
    """Integral of four cubic Bernstein velocity controls, in physical seconds."""
    u = (frames.double()[None, :] / horizon[:, None]).clamp(0., 1.)
    quartic = torch.stack([math.comb(4,j)*u**j*(1-u)**(4-j) for j in range(1,5)], -1)
    basis = quartic.flip([-1]).cumsum(-1).flip([-1]) * (horizon.double()[:,None,None]/40.)
    return torch.einsum('ntj,nkjc->nktc', basis, velocity.double())


@dataclass
class Marginal:
    center: torch.Tensor      # [requested tracks, frames, xy], canonical yards from own release
    offsets: torch.Tensor     # [tracks, 4, frames, xy]
    logits: torch.Tensor      # [tracks, 4], shared across that player's requested frames
    velocity: torch.Tensor    # [tracks, 4, 4 knots, xy], centered yards per second
    mask: torch.Tensor
    requested: torch.Tensor   # [plays, player slots]

    @property
    def paths(self):
        return self.center[:, None] + self.offsets

    @property
    def probabilities(self):
        return self.logits.double().softmax(dim=-1)


class PathHead(nn.Module):
    def __init__(self):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(37)
            self.hidden = nn.Sequential(nn.Linear(30,64),nn.SiLU())
            self.velocities = nn.Linear(64,32)
            self.logits = nn.Linear(64,4)
            nn.init.zeros_(self.velocities.weight); nn.init.zeros_(self.logits.weight); nn.init.zeros_(self.logits.bias)
            corners = torch.tensor([[-1.,-1.],[-1.,1.],[1.,-1.],[1.,1.]])
            with torch.no_grad():
                self.velocities.bias.copy_((corners[:,None,:]*math.atanh(.35/4)).expand(4,4,2).reshape(-1))

    def forward(self, mean, batch):
        support = request_mask(batch, mean.shape[2]); requested = support.any(-1)
        mask = support[requested]; horizon = mask.sum(-1)
        native = mean[requested]
        indices = ((horizon[:,None]*torch.arange(1,5,device=mean.device)+3)//4)-1
        anchors = native.gather(1,indices[...,None].expand(-1,-1,2)).flatten(1)
        fields = torch.cat([batch['static'][requested],batch['dynamic'][:,:,-1][requested],anchors],dim=-1)
        hidden = self.hidden(fields); logits = self.logits(hidden)
        uncentered = 4*self.velocities(hidden).double().tanh().reshape(-1,4,4,2)
        p = logits.double().softmax(-1)
        centered = uncentered - (p[:,:,None,None]*uncentered).sum(1,keepdim=True)
        offsets = integrate(centered,horizon,torch.arange(1,native.shape[1]+1,device=mean.device))
        center = native.double()*batch['target_std'] + batch['target_mean']
        return Marginal(center.masked_fill(~mask[...,None],0),offsets.masked_fill(~mask[:,None,:,None],0),
                        logits,centered,mask,requested)


class RolePathModel(nn.Module):
    def __init__(self, role=None):
        super().__init__()
        self.role = RoleDecompositionModel(mode='role') if role is None else role
        self.head = PathHead()

    def forward(self, observations):
        """Ordinary serving: original role-specialized model, normalized xy mean."""
        return self.role(observations)

    def distribution(self, observations):
        return self.head(self(observations)['mean'],observations)


def player_energy(paths, logits, target, mask):
    """Reuse the exact joint primitive with one player per scoring unit."""
    return joint_scene_energy(paths.unsqueeze(2), logits, target.unsqueeze(1), mask.unsqueeze(1))


def objective(output, target, mask, kind):
    require(torch.equal(mask.any(-1),output.requested) and torch.equal(mask[output.requested],output.mask),
            'Training label support must equal the known request')
    y = target[output.requested]
    if kind=='mean_mse':return (output.center[output.mask]-y[output.mask]).square().mean()
    require(kind in ('energy_frozen','energy_end_to_end'), 'Unknown training arm')
    return player_energy(output.paths,output.logits,y,output.mask)
