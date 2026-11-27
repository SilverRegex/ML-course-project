"""Condition defender forecasts on alternative paths of the targeted receiver.

ReceiverResponseModel uses the champion's normalized mean as its proposal. Two
learned endpoint velocities per alternative describe a smooth deviation from
the receiver proposal in yards. Centering under the observation-conditioned
prior preserves the receiver point forecast. One shared response network reads
receiver/defender separation and motion along each path. Only requested defender
means change. The ``mean_only`` control sends the champion receiver path through
the same network once and retains the same receiver likelihood and parameters.

One latent route spans a receiver's entire labeled trajectory. Receiver NLL is
the negative log of its Gaussian mixture density in yards, divided by the total
number of observed receiver coordinates. Likelihood arithmetic uses FP64 from
target denormalization through the final reduction. An empty set of receiver
labels contributes zero loss and zero likelihood gradients. The objective is pooled physical
defender MSE plus receiver_nll_weight (default 0.1) times receiver NLL. Dedicated
route heads learn exclusively from that likelihood. The backbone is shared.
Raw variance and auxiliary outputs are the proposal heads, unsupervised here.

Scene-intent mixtures fit all players jointly under one latent scene. Here the
mixture likelihood sees only receiver coordinates and defenders learn from the
prior-weighted response mean. A single predicted-scene correction evaluates one
geometry. This prototype explicitly evaluates multiple receiver geometries.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from nfl_champion import ChampionModel
from nfl_exploration_common import observation_inputs, request_mask, validate_observations


class ReceiverResponseModel(nn.Module):
    def __init__(self, hidden_dim=256, horizon=48, *, routes=4, response_width=32,
                 response_mode='alternatives', receiver_nll_weight=0.1,
                 feature_multiplier=64, decoder_dim=32, layers=3, heads=8, dropout=.05):
        super().__init__()
        if type(routes) is not int or not 2 <= routes <= 16:
            raise ValueError('routes must be an integer in 2..16')
        if response_mode not in ('alternatives', 'mean_only'):
            raise ValueError('Unknown receiver response mode')
        if type(response_width) is not int or response_width < 1:
            raise ValueError('response_width must be a positive integer')
        if (type(receiver_nll_weight) not in (float, int) or not math.isfinite(receiver_nll_weight)
                or receiver_nll_weight <= 0):
            raise ValueError('receiver_nll_weight must be finite and positive')
        self.horizon, self.routes = horizon, routes
        self.response_mode, self.receiver_nll_weight = response_mode, receiver_nll_weight
        self.backbone = ChampionModel(hidden_dim=hidden_dim, horizon=horizon, heads=heads,
                                     feature_multiplier=feature_multiplier, decoder_dim=decoder_dim,
                                     layers=layers, dropout=dropout)
        self.route_context = nn.Sequential(nn.Linear(7, response_width), nn.SiLU())
        self.route_logits = nn.Linear(response_width, routes)
        self.route_velocity = nn.Linear(response_width, routes * 4)
        self.route_scale = nn.Linear(response_width, routes * 2)
        self.response = nn.Sequential(nn.Linear(8, response_width), nn.SiLU(),
                                      nn.Linear(response_width, 2))

    def _receiver_paths(self, base_path, velocity, ball_offset, lengths, time):
        count = len(base_path)
        duration = lengths.float()[:, None] * .1
        endpoint = base_path[torch.arange(count, device=lengths.device), lengths - 1]
        context = self.route_context(torch.cat((velocity / 10., ball_offset / 25.,
                                                endpoint / 25., duration / 5.), -1))
        logits = self.route_logits(context).float()
        weights = logits.softmax(-1)
        # Linear interpolation of velocity in physical time integrates to a
        # quadratic displacement. Both endpoints have zero prior-weighted offset.
        velocities = 2. * self.route_velocity(context).float().reshape(count, self.routes, 2, 2).tanh()
        velocities = velocities - (weights[:, :, None, None] * velocities).sum(1, keepdim=True)
        start, end = velocities.unbind(2)
        t = time[None, None, :, None]
        offset = t * (start[:, :, None] + .5 * (end - start)[:, :, None] * (t / duration[:, None, :, None]))
        paths = base_path[:, None] + offset
        scale = F.softplus(self.route_scale(context).float().reshape(count, self.routes, 1, 2))
        return paths, .15 + t.sqrt() * scale, logits, weights

    def _defender_response(self, paths, defender_proposal, origin_gap, relative_velocity, time):
        # [play, player, route, frame, xy]. The shared network has no route ID.
        gap = origin_gap[:, :, None, None] + paths[:, None] - defender_proposal[:, :, None]
        first_gap = origin_gap[:, :, None, None].expand_as(gap[..., :1, :])
        gap_velocity = (gap - torch.cat((first_gap, gap[..., :-1, :]), -2)) / .1
        clock = time[None, None, None, :, None].expand_as(gap[..., :1])
        features = torch.cat((gap / 25., gap_velocity / 10.,
                              relative_velocity[:, :, None, None].expand_as(gap) / 10.,
                              torch.linalg.vector_norm(gap, dim=-1, keepdim=True) / 25., clock / 5.), -1)
        return 2. * clock * self.response(features).float().tanh()

    def forward(self, batch):
        obs = observation_inputs(batch)
        clean, active, _ = validate_observations(obs)
        requested = request_mask(obs, self.horizon)
        rows = torch.arange(active.shape[0], device=active.device)
        # The source broadcasts channels 4:10 to every slot. Recover those
        # constants from a real player, even if all supplied padding is poisoned.
        static = clean['static']
        first = active.long().argmax(1)
        padding = torch.zeros_like(static)
        padding[..., 4:10] = static[rows, first, 4:10][:, None]
        proposal = self.backbone(dict(dynamic=clean['dynamic'], player_mask=active,
                                      static=torch.where(active[..., None], static, padding)))
        receiver = active & (static[..., 1] == 1)
        defender = active & (static[..., 0] == 1)
        if (receiver.sum(1) > 1).any() or (receiver & defender).any():
            raise ValueError('Ambiguous targeted receiver role')
        present = receiver.any(1)
        receiver_index = receiver.long().argmax(1)
        last = torch.arange(20, device=active.device).masked_fill(~obs['history_mask'], -1).amax(1)
        position = clean['positions'][rows, :, last].float()
        velocity = clean['velocities'][rows, :, last].float()
        std = obs['target_std'].float()
        physical = proposal['mean'].float() * std + obs['target_mean'].float()
        base_path = physical[rows, receiver_index]
        origin = position[rows, receiver_index]
        motion = velocity[rows, receiver_index]
        time = .1 * torch.arange(1, self.horizon + 1, device=active.device, dtype=torch.float32)
        lengths = obs['forecast_horizon']
        paths, scale, logits, weights = self._receiver_paths(base_path, motion, clean['ball'].float() - origin, lengths, time)

        # Stop defender gradients at the receiver distribution in both controls.
        # Its prior remains available when the observed receiver has no future label.
        if self.response_mode == 'mean_only':
            paths_for_response = base_path[:, None].detach()
            averaging_weights = torch.ones_like(weights[:, :1])
        else:
            paths_for_response = paths.detach()
            averaging_weights = weights.detach()
        adjustments = self._defender_response(paths_for_response, physical, origin[:, None] - position,
                                               motion[:, None] - velocity, time)
        correction = (adjustments * averaging_weights[:, None, :, None, None]).sum(2)
        adjust = requested & defender[..., None] & present[:, None, None]
        mean = torch.where(adjust[..., None], proposal['mean'] + correction / std, proposal['mean'])
        valid_route = present[:, None] & (torch.arange(self.horizon, device=active.device) < lengths[:, None])
        return dict(proposal, mean=mean, forecast_mask=requested, receiver_mask=receiver, defender_mask=defender,
                    route_paths_yards=paths.masked_fill(~valid_route[:, None, :, None], 0.),
                    route_std_yards=scale.masked_fill(~valid_route[:, None, :, None], 0.),
                    route_logits=logits.masked_fill(~present[:, None], 0.),
                    route_weights=weights.masked_fill(~present[:, None], 0.))

    def training_objective(self, batch, generator=None):
        output = self(observation_inputs(batch))
        labels, valid = batch['target'], batch['target_mask']
        requested = output['forecast_mask']
        if (valid.dtype != torch.bool or valid.shape != requested.shape or valid.device != requested.device
                or (valid & ~requested).any()):
            raise ValueError('Label mask must be a subset of forecast requests')
        if (labels.shape != output['mean'].shape or labels.device != requested.device
                or not labels.is_floating_point()):
            raise ValueError('Expected floating trajectory labels [B,P,H,2] on the observation device')
        defenders = valid & output['defender_mask'][..., None]
        receivers = valid & output['receiver_mask'][..., None]
        if not torch.isfinite(labels[defenders | receivers]).all():
            raise ValueError('Nonfinite supervised coordinate')
        std, center = batch['target_std'], batch['target_mean']
        errors = (output['mean'][defenders].float() - labels[defenders].float()) * std.float()
        defender_mse = errors.square().sum() / max(1, errors.numel())

        # At most one supervised receiver per play. Keeping its frame axis
        # allows a dense trajectory sum without scatter-add into repeated indices.
        play, player = receivers.any(-1).nonzero(as_tuple=True)
        frames = receivers[play, player]
        valid_coord = frames[:, None, :, None]
        target = labels[play, player].masked_fill(~frames[..., None], 0.).double() * std.double() + center.double()
        scale = output['route_std_yards'][play].double().masked_fill(~valid_coord, 1.)
        residual = (output['route_paths_yards'][play].double() - target[:, None]) / scale
        log_density = -.5 * (math.log(2. * math.pi) + 2. * scale.log() + residual.square())
        trajectory_log_density = log_density.masked_fill(~valid_coord, 0.).sum(dim=(-2, -1))
        log_prior = output['route_logits'][play].double().log_softmax(-1)
        log_mixture = torch.logsumexp(log_prior + trajectory_log_density, -1)
        receiver_coordinates = frames.sum() * 2
        receiver_nll = -log_mixture.sum() / receiver_coordinates.clamp_min(1)
        loss = defender_mse + self.receiver_nll_weight * receiver_nll
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite receiver-response objective')
        return dict(loss=loss, defender_mse=defender_mse, receiver_nll=receiver_nll,
                    receiver_nll_weight=loss.new_tensor(self.receiver_nll_weight),
                    defender_coordinates=loss.new_tensor(errors.numel()), receiver_coordinates=receiver_coordinates)
