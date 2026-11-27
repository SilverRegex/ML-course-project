"""Joint forecasting and actual all-player observed-history supervision.

Directions 15/16 are auxiliary tasks, distinct from the three historical encoder
experiments. The strong champion CNN/player-attention encoder remains. A small
shared geometry GRU contributes to the main forecast and is also trained on:

* masked_history: hide every position/velocity/orientation channel at sampled
  historical slots and reconstruct their positions from causal visible history.
* multiorigin_history: forecast later observed positions from several strictly
  earlier prefixes. No source dynamic/static/ball/boundary features enter this
  auxiliary route, because rebuilding those features at a cut could leak labels.

loss = position_mse_yards2 + auxiliary_weight * history_mse_yards2; default .1.
Both terms average coordinate squared error over their own valid labels. All
real players contribute history labels, including players without future labels.
No dense post-pass context-player targets are invented. Forward accepts labels
absent and uses only observation_inputs. Compatibility variances/auxiliary heads
are zero placeholders, never likelihood predictions. No accuracy/novelty claim.

Small CPU/CUDA preflight: hidden_dim=16,horizon=8,feature_multiplier=2,layers=1,
heads=4,dropout=0,history_width=16,num_origins=2,history_horizon=3. Histories are
bounded at20, players22, forecast48, origins4; auxiliary future capacity<=19.
"""
import math

import torch
from torch import nn

from nfl_champion_context import ChampionObservationEncoder
from nfl_exploration_common import observation_inputs, request_mask, displacement_to_mean


class DiscoveryHistoryModel(nn.Module):
    directions = ('masked_history', 'multiorigin_history')

    def __init__(self, hidden_dim=256, horizon=48, direction='masked_history', *,
                 feature_multiplier=64, layers=3, heads=8, dropout=.05,
                 history_width=64, auxiliary_weight=.1, mask_probability=.25,
                 num_origins=3, history_horizon=5, seed=0):
        super().__init__()
        if direction not in self.directions:
            raise ValueError('Unknown history supervision direction')
        for name, value, upper in [('horizon', horizon, 48), ('history_width', history_width, 1024),
                                   ('num_origins', num_origins, 4), ('history_horizon', history_horizon, 19)]:
            if type(value) is not int or not 1 <= value <= upper:
                raise ValueError(f'{name} must be integer in1..{upper}')
        if (not math.isfinite(auxiliary_weight) or auxiliary_weight < 0
                or not math.isfinite(mask_probability) or not 0 < mask_probability < 1):
            raise ValueError('Finite nonnegative auxiliary_weight and mask_probability in(0,1) required')
        if type(seed) is not int or seed < 0:
            raise ValueError('seed must be a nonnegative integer')
        self.hidden_dim, self.horizon, self.direction = hidden_dim, horizon, direction
        self.history_width, self.auxiliary_weight = history_width, float(auxiliary_weight)
        self.mask_probability, self.num_origins = float(mask_probability), num_origins
        self.history_horizon = history_horizon
        self.encoder = ChampionObservationEncoder(hidden_dim, heads=heads,
                                                 feature_multiplier=feature_multiplier,
                                                 layers=layers, dropout=dropout)
        # Shared between main and auxiliary routes: history gradients improve a
        # representation actually used for forecasting, rather than an orphan task.
        self.history_projection = nn.Sequential(nn.Linear(8, history_width), nn.SiLU())
        self.history_cell = nn.GRUCell(history_width, history_width)
        self.history_to_context = nn.Linear(history_width, hidden_dim)
        self.history_gate = nn.Parameter(torch.tensor(-2.))
        self.history_head = nn.Sequential(nn.Linear(history_width + 1, history_width),
                                          nn.SiLU(), nn.Linear(history_width, 2))
        self.forecast_head = nn.Linear(hidden_dim, horizon * 2)
        self.register_buffer('geometry_center', torch.tensor([60., 26.65]))
        self.register_buffer('geometry_scale', torch.tensor([60., 26.65]))
        self._generator = torch.Generator(device='cpu').manual_seed(seed)

    def get_extra_state(self):
        return {'history_generator_state': self._generator.get_state().clone()}

    def set_extra_state(self, state):
        self._generator.set_state(state['history_generator_state'].cpu())

    @staticmethod
    def _layout(data):
        players, history = data['player_mask'], data['history_mask']
        if (players.dtype != torch.bool or players.ndim != 2 or not 1 <= players.shape[1] <= 22
                or players.shape[0] < 1 or history.dtype != torch.bool
                or history.shape != (players.shape[0], 20) or history.device != players.device):
            raise ValueError('Expected player_mask bool[B,P<=22], history_mask bool[B,20]')
        observed = players[..., None] & history[:, None]
        for name in ('positions', 'velocities', 'orientation'):
            value = data[name]
            if (value.shape != (*players.shape, 20, 2) or not value.is_floating_point()
                    or value.device != players.device):
                raise ValueError(f'{name} must be floating[B,P,20,2] on observation device')
        return observed

    def _encode_history(self, data, observed, visible):
        """Mask ALL geometric channels before any transform, difference or pool.

        Hidden slots have only a visibility flag and a fixed chronological clock.
        Masked labels cannot leak through dynamic features, static last positions,
        velocities derived from those labels, or champion context. No BatchNorm
        couples prefixes and future slots inside this auxiliary route.
        """
        geometry = []
        for name in ('positions', 'velocities', 'orientation'):
            clean = data[name].masked_fill(~visible[..., None], 0.)
            if not torch.isfinite(clean).all():
                raise ValueError('Nonfinite visible historical geometry')
            geometry.append(clean)
        pos = ((geometry[0] - self.geometry_center) / self.geometry_scale).masked_fill(~visible[..., None], 0.)
        clock = torch.arange(20, device=pos.device, dtype=pos.dtype).view(1, 1, 20, 1) / 19.
        features = torch.cat((pos, geometry[1] / 10., geometry[2],
                              visible[..., None].to(pos.dtype), clock.expand(*pos.shape[:3], 1)), -1)
        embedded = self.history_projection(features)
        b, p = visible.shape[:2]
        state = embedded.new_zeros(b * p, self.history_width)
        states = []
        for time in range(20):
            update = self.history_cell(embedded[:, :, time].reshape(b * p, self.history_width), state)
            state = torch.where(observed[:, :, time].reshape(b * p, 1), update, state)
            states.append(state.reshape(b, p, self.history_width))
        return torch.stack(states, 2), state.reshape(b, p, self.history_width)

    def forward(self, batch):
        data = observation_inputs(batch)
        observed = self._layout(data)
        mask = request_mask(data, self.horizon)
        context = self.encoder(data)['context']
        _, history = self._encode_history(data, observed, observed)
        context = context + self.history_gate.sigmoid() * self.history_to_context(history)
        physical = self.forecast_head(context).reshape(*context.shape[:2], self.horizon, 2).float()
        physical = physical.masked_fill(~mask[..., None], 0.)
        mean = displacement_to_mean(physical, data)
        auxiliary = mean.new_zeros(*mean.shape[:-1], 4)
        return dict(mean=mean, physical_displacement=physical, forecast_mask=mask,
                    raw_variance=torch.zeros_like(mean), auxiliary_mean=auxiliary,
                    auxiliary_raw_variance=torch.zeros_like(auxiliary))

    def masked_history_prediction(self, batch, hidden):
        """Predict absolute historical xy[B,P,20,2] with explicit bool hidden mask.

        Every supervised hidden slot must have an earlier visible observation.
        Targets are NOT read here. All source-derived inputs are ignored.
        """
        data = observation_inputs(batch)
        observed = self._layout(data)
        if hidden.shape != observed.shape or hidden.dtype != torch.bool or hidden.device != observed.device:
            raise ValueError('hidden must be bool[B,P,20] on observation device')
        if (hidden & ~observed).any():
            raise ValueError('Cannot hide unobserved slots')
        visible = observed & ~hidden
        time = torch.arange(20, device=observed.device).view(1, 1, 20).expand_as(observed)
        latest = time.masked_fill(~visible, -1).cummax(-1).values
        if (hidden & (latest < 0)).any():
            raise ValueError('Hidden slots need an earlier visible origin')
        states, _ = self._encode_history(data, observed, visible)
        clean_position = data['positions'].masked_fill(~visible[..., None], 0.)
        origin = clean_position.gather(2, latest.clamp_min(0)[..., None].expand(*latest.shape, 2))
        elapsed = (time - latest.clamp_min(0)).to(states.dtype)[..., None] * .1
        residual = self.history_head(torch.cat((states, elapsed), -1)).float()
        return origin.float() + residual

    def predict_from_origins(self, batch, origins):
        """Strict prefix-only absolute xy[B,O,P,K,2], K=history_horizon.

        origins is integer[B,O] in observed slot coordinates; -1 disables an
        origin. Slot offsets are actual .1-second frame offsets, never pass shift.
        Even NaNs in excluded later geometry or arbitrary dynamic/static values
        cannot affect these predictions. No original-boundary context is read.
        """
        data = observation_inputs(batch)
        observed = self._layout(data)
        b, p = observed.shape[:2]
        if (origins.ndim != 2 or origins.shape[0] != b or not 1 <= origins.shape[1] <= 4
                or origins.dtype not in (torch.int32, torch.int64) or origins.device != observed.device
                or ((origins < -1) | (origins >= 20)).any()):
            raise ValueError('origins must be integer[B,O<=4] in-1..19')
        time = torch.arange(20, device=observed.device)
        outputs = []
        for index in range(origins.shape[1]):
            cut = origins[:, index]
            if ((cut >= 0) & ~data['history_mask'].gather(1, cut.clamp_min(0)[:, None]).squeeze(1)).any():
                raise ValueError('Each enabled origin must be an observed historical slot')
            prefix = observed & (time[None, None] <= cut[:, None, None])
            _, state = self._encode_history(data, prefix, prefix)
            # Only the visible prefix exists from this point onward.
            position = data['positions'].masked_fill(~prefix[..., None], 0.)
            origin = position.gather(2, cut.clamp_min(0)[:, None, None, None].expand(b, p, 1, 2)).squeeze(2)
            elapsed = torch.arange(1, self.history_horizon + 1, device=state.device, dtype=state.dtype) * .1
            inputs = torch.cat((state[:, :, None].expand(b, p, self.history_horizon, self.history_width),
                                elapsed[None, None, :, None].expand(b, p, -1, 1)), -1)
            outputs.append(origin[:, :, None].float() + self.history_head(inputs).float())
        return torch.stack(outputs, 1)

    def _sample_hidden(self, observed, generator):
        if str(generator.device) != 'cpu':
            raise ValueError('History mask generator must be a CPU generator')
        random = torch.rand(observed.shape, generator=generator, device='cpu').to(observed.device)
        rank = observed.long().cumsum(-1)
        eligible = observed & (rank > 1)
        hidden = (random < self.mask_probability) & eligible
        # Guarantee at least one actual auxiliary label for every eligible player.
        last = torch.arange(20, device=observed.device).view(1, 1, 20).expand_as(observed)
        last = last.masked_fill(~eligible, -1).amax(-1)
        fallback = torch.arange(20, device=observed.device)[None, None] == last[..., None]
        return hidden | (fallback & ~hidden.any(-1, keepdim=True))

    def _origins(self, data):
        history = data['history_mask']
        times = torch.arange(20, device=history.device)[None].expand_as(history)
        order = times.masked_fill(~history, 20).sort(-1).values
        length = history.sum(-1)
        origins = []
        for index in range(self.num_origins):
            rank = (length * (index + 1) // (self.num_origins + 1)).clamp_min(1) - 1
            cut = order.gather(1, rank[:, None]).squeeze(1)
            origins.append(cut.masked_fill(length < 2, -1))
        result = torch.stack(origins, -1)
        # Short histories otherwise repeat the same origin and overweight it.
        for index in range(1, self.num_origins):
            duplicate = (result[:, index:index + 1] == result[:, :index]).any(-1)
            result[:, index] = result[:, index].masked_fill(duplicate, -1)
        return result

    @staticmethod
    def _mse(prediction, truth, mask):
        clean = truth.masked_fill(~mask[..., None], 0.)
        if not torch.isfinite(clean).all():
            raise ValueError('Nonfinite supervised historical/future positions')
        error = (prediction - clean).masked_fill(~mask[..., None], 0.)
        return error.square().sum() / (2 * mask.sum()).clamp_min(1)

    def training_objective(self, batch, generator=None):
        output = self(batch)
        mask, target = batch['target_mask'], batch['target']
        if (mask.dtype != torch.bool or mask.device != output['forecast_mask'].device
                or mask.shape != output['forecast_mask'].shape or not torch.equal(mask, output['forecast_mask'])):
            raise ValueError('target_mask must exactly match the explicit forecast request')
        if target.shape != output['mean'].shape or not target.is_floating_point() or target.device != mask.device:
            raise ValueError('target must be floating[B,P,H,2] on observation device')
        truth = target.masked_fill(~mask[..., None], 0.).float() * batch['target_std'].float() + batch['target_mean'].float()
        position = self._mse(output['physical_displacement'], truth, mask)
        data = observation_inputs(batch)
        observed = self._layout(data)
        if self.direction == 'masked_history':
            hidden = self._sample_hidden(observed, self._generator if generator is None else generator)
            prediction = self.masked_history_prediction(data, hidden)
            auxiliary = self._mse(prediction, data['positions'].detach().float(), hidden)
            count = hidden.sum()
        else:
            origins = self._origins(data)
            prediction = self.predict_from_origins(data, origins)
            steps = torch.arange(1, self.history_horizon + 1, device=mask.device)
            indices = origins[..., None] + steps[None, None]
            b, o, k = indices.shape
            p = mask.shape[1]
            index = indices.clamp(0, 19)[:, :, None, :, None].expand(b, o, p, k, 2)
            positions = data['positions'].detach().float()[:, None].expand(b, o, p, 20, 2)
            truth = positions.gather(3, index)
            valid_history = observed[:, None].expand(b, o, p, 20)
            valid = valid_history.gather(3, indices.clamp(0, 19)[:, :, None].expand(b, o, p, k))
            valid &= (origins[:, :, None, None] >= 0) & (indices[:, :, None] < 20)
            auxiliary = self._mse(prediction, truth, valid)
            count = valid.sum()
        loss = position + self.auxiliary_weight * auxiliary
        result = dict(loss=loss, position_mse_yards2=position, history_mse_yards2=auxiliary,
                      auxiliary_coefficient=loss.new_tensor(self.auxiliary_weight),
                      history_supervised_player_frames=count.to(loss.dtype))
        if any(value.ndim != 0 or not torch.isfinite(value) for value in result.values()):
            raise ValueError('Nonfinite historical supervision objective')
        return result


def training_objective(model, batch, generator=None):
    return model.training_objective(batch, generator=generator)
