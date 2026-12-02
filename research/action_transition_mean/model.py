"""Release-conditioned categorical actions and their exact physical mean."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

K = 6
BLOCK = 3
DT = 0.1
ARMS = ('rank_one', 'state_dependent')


def measured_actions(path, initial_velocity, horizon):
    """Average velocity change over each observed block of a packed local path."""
    first = np.r_[0, horizon.cumsum()[:-1]]
    starts = np.arange(0, horizon.max(), BLOCK)
    length = (horizon[:, None] - starts).clip(0, BLOCK)
    track, block = np.nonzero(length)

    def velocity_at(t):
        last = first[track] + t - 1
        current = path[last.clip(min=0)]
        before = np.where((t > 1)[:, None], path[(last-1).clip(min=0)], 0.)
        return np.where((t == 0)[:, None], initial_velocity[track], (current-before)/DT)

    start = starts[block]
    duration = length[track, block]
    action = np.zeros((*length.shape, 2), dtype=np.float64)
    action[track, block] = (velocity_at(start+duration)-velocity_at(start))/(DT*duration[:, None])
    return action, length


def occupancy_change(initial, transition, prior):
    """Compute p - q, centering each transition row to give exact zero at identity."""
    change = [initial - prior[:, 0]]
    for b in range(transition.shape[1]):
        previous = prior[:, b] + change[-1]
        rows = transition[:, b] - prior[:, b+1, None, :]
        change.append(torch.bmm(previous[:, None, :], rows).squeeze(1))
    return torch.stack(change, dim=1)


def displacement(change, centers, horizon):
    acceleration = torch.bmm(change, centers).repeat_interleave(BLOCK, dim=1)
    valid = torch.arange(acceleration.shape[1])[None, :] < horizon[:, None]
    acceleration = acceleration.masked_fill(~valid[..., None], 0.)
    path = acceleration.cumsum(dim=1).cumsum(dim=1) * DT**2
    return path.masked_fill(~valid[..., None], 0.)


class ActionHead(nn.Module):
    def __init__(self, mean, scale, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError('Unknown transition family')
        self.arm = arm
        self.register_buffer('mean', mean)
        self.register_buffer('scale', scale)
        self.release = nn.Linear(mean.numel(), 64)
        self.block = nn.Linear(64 + 3 + K, 64)
        self.initial = nn.Linear(64, K)
        self.transition = nn.Linear(64, K*K)
        for projection in (self.initial, self.transition):
            nn.init.zeros_(projection.weight)
            nn.init.zeros_(projection.bias)

    def forward(self, x, horizon, logprior, centers):
        start = torch.arange(logprior.shape[1]) * BLOCK
        length = (horizon[:, None] - start).clamp(0, BLOCK)
        prior_input = logprior.masked_fill((length == 0)[..., None], 0.)
        timing = torch.stack(((start/48).expand_as(length), (start+length)/horizon[:, None], length/BLOCK), -1)
        context = F.silu(self.release((x-self.mean)/self.scale))
        joined = torch.cat((context[:, None].expand(-1, len(start), -1), timing, prior_input), dim=-1)
        hidden = F.silu(self.block(joined))
        initial = prior_input[:, 0] + self.initial(hidden[:, 0])
        offset = self.transition(hidden[:, 1:]).unflatten(-1, (K, K))
        if self.arm == 'rank_one':
            offset = offset.mean(dim=-2, keepdim=True).expand_as(offset)
        transition = prior_input[:, 1:, None, :] + offset
        change = occupancy_change(initial.softmax(-1), transition.softmax(-1), prior_input.softmax(-1))
        return displacement(change, centers, horizon), initial, transition


def sequence_nll(initial, transition, labels, horizon):
    """Sum the observed joint log loss across tracks, excluding every padding label."""
    first = F.cross_entropy(initial, labels[:, 0], reduction='sum')
    counts = (horizon + BLOCK - 1) // BLOCK
    track, b = torch.where(torch.arange(1, labels.shape[1])[None, :] < counts[:, None])
    following = transition[track, b, labels[track, b]]
    return first + F.cross_entropy(following, labels[track, b+1], reduction='sum')
