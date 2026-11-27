"""Champion temporal Huber with a single training-only kinematic proxy.

``proxy`` selects none, turn, brake, receiver_gap or ball_gap. Every control has
the same four heads, initialized after the champion with an isolated CPU RNG.
``forward`` delegates to the champion and can run on its three observation keys.
``training_objective(batch, generator=None)`` returns the exact position Huber
plus ``proxy_weight`` times the selected auxiliary loss (default 0.1).

All four proxy losses supervise requested Defensive Coverage players only, on
true-release plays with a known forecast horizon strictly greater than 10 frames.
The primary Huber loss uses all labeled requests, including shifted and short
plays and other roles. True release means forecast_shift == 0. A chord at frame t is the displacement
from t-3 to t divided by 0.3 seconds, including history for early future frames.
Turn/brake hazards model the first onset for each labeled, release-eligible
player. Two adjacent qualifying chords at t,t+1 confirm onset at t. A missing
frame censors the remaining event history. Discrete-time Bernoulli hazard NLL
is averaged over at-risk player-frames. A single future frame confirms no bins.

The gap heads regress actual minus constant-velocity separation at frame 10
using mean squared error in yards squared. Receiver gap uses labeled defender
and targeted receiver positions and both release velocities. Ball gap uses the
supplied stationary landing point and the labeled defender. Both endpoints of
a gap share the same observation coordinates. An intermediate missing future
frame does not invalidate labeled frame-10 positions. Proxy labels, eligibility
and censoring exist only on the training path.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from nfl_champion import ChampionModel
from nfl_exploration_common import request_mask
from nfl_leading_objectives import leading_objective


PROXIES = ('none', 'turn', 'brake', 'receiver_gap', 'ball_gap')


@torch.no_grad()
def proxy_targets(batch, proxy):
    """Return (target, eligible) [B,P,H-1] for hazards or [B,P] for gaps."""
    if proxy not in PROXIES[1:]:
        raise ValueError('A named kinematic proxy is required')
    labels, mask = batch['target'], batch['target_mask']
    b, p, h, _ = labels.shape
    requested = request_mask(batch, h)
    if mask.dtype != torch.bool or mask.shape != requested.shape or mask.device != requested.device or (mask & ~requested).any():
        raise ValueError('Future label mask must be a subset of forecast requests')
    shift = batch['forecast_shift']
    if (shift.shape != (b,) or shift.dtype not in (torch.int32, torch.int64)
            or shift.device != labels.device or (shift < 0).any()):
        raise ValueError('Expected explicit nonnegative forecast_shift frames [B]')
    positions = batch['positions']
    if positions.shape != (b, p, 20, 2) or not positions.is_floating_point() or positions.device != labels.device:
        raise ValueError('Expected physical history positions [B,P,20,2]')
    history_mask = batch['history_mask'][:, None, -4:] & batch['player_mask'][..., None]
    history = positions[:, :, -4:].masked_fill(~history_mask[..., None], 0.).double()
    if not torch.isfinite(history).all():
        raise ValueError('Nonfinite observed release history')
    origin = history[:, :, -1]
    release = (origin - history[:, :, 0]) / .3
    eligible = history_mask.all(-1) & ((shift == 0) & (batch['forecast_horizon'] > 10))[:, None]
    roles = batch['static'][..., :4]
    defender = roles[..., 0] == 1
    observed = labels.masked_fill(~mask[..., None], 0.).double()
    displacement = observed * batch['target_std'].double() + batch['target_mean'].double()
    if not torch.isfinite(displacement[mask]).all():
        raise ValueError('Nonfinite labeled displacement')

    if proxy in ('turn', 'brake'):
        # Displacements are relative to the release origin, including for t=1,2.
        path = torch.cat((history - origin[:, :, None], displacement), 2)
        chords = (path[:, :, 4:] - path[:, :, 1:-3]) / .3
        speed = torch.linalg.vector_norm(chords, dim=-1)
        release_speed = torch.linalg.vector_norm(release, dim=-1)
        if proxy == 'turn':
            eligible &= release_speed >= 2.
            dot = (chords * release[:, :, None]).sum(-1)
            qualifies = (speed >= 2.) & (dot <= math.cos(math.radians(35)) * speed * release_speed[..., None])
        else:
            eligible &= release_speed >= 3.
            qualifies = speed <= release_speed[..., None] - 2.
        # Ordered survival stops at the first gap or confirmed event. At H-1
        # the final valid frame can still confirm onset; H itself is censored.
        observable = mask.to(torch.int64).cumprod(2)[:, :, 1:].bool() & (eligible & defender)[..., None]
        hit = qualifies[:, :, :-1] & qualifies[:, :, 1:] & observable
        previous_hits = hit.long().cumsum(2) - hit.long()
        risk = observable & (previous_hits == 0)
        return hit & risk, risk

    if h < 10:
        return torch.zeros_like(origin[..., 0]), torch.zeros_like(eligible)
    endpoint = origin + displacement[:, :, 9]
    extrapolated = origin + release  # physical yards after exactly one second
    labeled = eligible & mask[:, :, 9]
    valid = labeled & defender
    if proxy == 'receiver_gap':
        receiver = batch['player_mask'] & (roles[..., 1] == 1)
        if (receiver.sum(1) > 1).any():
            raise ValueError('Ambiguous targeted receiver role')
        player = receiver.long().argmax(1)
        rows = torch.arange(b, device=labels.device)
        valid &= (receiver & labeled).any(1, keepdim=True)
        actual_other = endpoint[rows, player][:, None]
        extrapolated_other = extrapolated[rows, player][:, None]
    else:
        ball = batch['ball']
        if ball.shape != (b, 2) or ball.device != labels.device or not torch.isfinite(ball[valid.any(1)]).all():
            raise ValueError('Expected finite physical landing point for eligible defenders')
        actual_other = extrapolated_other = ball[:, None].double()
    residual = (torch.linalg.vector_norm(endpoint - actual_other, dim=-1)
                - torch.linalg.vector_norm(extrapolated - extrapolated_other, dim=-1))
    return residual.masked_fill(~valid, 0.), valid


class ChampionProxyModel(nn.Module):
    def __init__(self, hidden_dim=256, horizon=48, *, proxy='none', proxy_weight=.1,
                 feature_multiplier=64, decoder_dim=32, layers=3, heads=8, dropout=.05):
        super().__init__()
        if proxy not in PROXIES:
            raise ValueError(f'proxy must be one of {PROXIES}')
        if type(proxy_weight) not in (int, float) or not math.isfinite(proxy_weight) or proxy_weight < 0:
            raise ValueError('proxy_weight must be a finite nonnegative number')
        self.horizon, self.proxy, self.proxy_weight = horizon, proxy, proxy_weight
        self.backbone = ChampionModel(hidden_dim=hidden_dim, horizon=horizon, feature_multiplier=feature_multiplier,
                                     decoder_dim=decoder_dim, layers=layers, heads=heads, dropout=dropout)
        with torch.random.fork_rng(devices=[]):
            hazard_bins = max(1, horizon - 1)
            self.proxy_heads = nn.ModuleDict({name: nn.Linear(hidden_dim, hazard_bins if name in ('turn', 'brake') else 1)
                                              for name in PROXIES[1:]})

    def forward(self, batch):
        return self.backbone({key: batch[key] for key in ('dynamic', 'static', 'player_mask')})

    def training_objective(self, batch, generator=None):
        active = self.proxy != 'none' and self.proxy_weight > 0
        if active:
            # A scoped identity hook observes the output of player attention
            # before the decoder reshape. Use the champion's own forward once,
            # preserving BatchNorm updates, dropout draws and evaluation numerics.
            features = []

            def capture(module, inputs, output):
                features.append(output)

            with self.backbone.encoder.register_forward_hook(capture):
                output = self(batch)
        else:
            output = self(batch)
        main = leading_objective(output, batch, kind='temporal_huber', delta_yards=.5, time_decay=.03)
        aux = main['loss'].new_zeros(())
        count = aux.new_zeros(())
        if active:
            target, mask = proxy_targets(batch, self.proxy)
            prediction = self.proxy_heads[self.proxy](features[0]).float()
            if self.proxy in ('turn', 'brake'):
                logits = prediction[..., :self.horizon - 1][mask]
                total = F.binary_cross_entropy_with_logits(logits, target[mask].float(), reduction='sum')
            else:
                total = (prediction.squeeze(-1)[mask] - target[mask].float()).square().sum()
            count = mask.sum()
            aux = total / count.clamp_min(1)
        loss = main['loss'] + self.proxy_weight * aux if active else main['loss']
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite champion proxy loss')
        return dict(loss=loss, position_loss=main['position_loss'], proxy_loss=aux,
                    proxy_count=count, proxy_weight=loss.new_tensor(self.proxy_weight if active else 0.))
