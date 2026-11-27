"""One release-only rollout; observed in-flight states are accepted only by the training loss."""
import torch
from torch import nn


class FlightTransition(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(21, 24), nn.SiLU(), nn.Linear(24, 6))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def coefficients(self, context):
        gain, momentum, innovation = self.net(context).tanh().chunk(3, dim=-1)
        return .90 + .08*gain, .35 + .30*momentum, .16*innovation

    def rollout(self, a, b, u):
        previous = older = torch.zeros_like(u[:, 0])
        path = []
        for at, bt, ut in zip(a.unbind(1), b.unbind(1), u.unbind(1)):
            current = at*previous + bt*(previous-older) + ut
            path.append(current)
            older, previous = previous, current
        return torch.stack(path, dim=1)

    def forward(self, context):
        return self.rollout(*self.coefficients(context))

    def objective(self, context, target, valid, observed_state):
        a, b, u = self.coefficients(context)
        path = self.rollout(a, b, u)
        free_loss = (path[valid] - target[valid]).square().mean()
        if not observed_state:
            return free_loss, free_loss.detach(), target.new_zeros(())
        # Frame 2 starts at the real frame 1, with release as the preceding state.
        previous = target[:, :-1]
        older = torch.cat((torch.zeros_like(target[:, :1]), previous[:, :-1]), dim=1)
        active = valid[:, 1:]
        one_step = a[:, 1:]*previous + b[:, 1:]*(previous-older) + u[:, 1:]
        step_loss = (one_step[active] - target[:, 1:][active]).square().mean()
        return free_loss + step_loss, free_loss.detach(), step_loss.detach()
