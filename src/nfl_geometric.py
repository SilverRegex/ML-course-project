"""O(2)-equivariant physical means from invariant scalar interaction gates.

This is an untrained research implementation, not score evidence. Field and
attacking-direction context are deliberately excluded. Source-normalized
dynamic features and static columns 6:12 never enter a learned computation.
Variance and four auxiliary channels are zero compatibility placeholders.
"""

import math

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from nfl_exploration_common import displacement_to_mean, observation_inputs


def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be finite and positive')
    return float(value)


def _dot(a, b):
    return (a * b).sum(-1)


def _clean_tensor(value, shape, reference, mask, name):
    if (value.shape != shape or value.device != reference.device
            or value.dtype != reference.dtype or not value.is_floating_point()):
        raise ValueError(f'{name} must be floating {shape} with the observation dtype/device')
    clean = value.masked_fill(~mask[..., None], 0.)
    if not torch.isfinite(clean).all():
        raise ValueError(f'Nonfinite valid {name}')
    return clean


def _observations(batch, horizon):
    """Whitelist, then sanitize only consumed physical/scalar observations.

    Unlike the shared encoder, this does not project absolute source features.
    forecast_shift is the known source boundary shift before the pass, in
    nonnegative frames. Displacements start at the supplied latest observation.
    Empty plays accept an empty requested_player_mask and yield zero outputs.
    """
    data = observation_inputs(batch)
    dynamic = data['dynamic']
    if (dynamic.ndim != 4 or dynamic.shape[2:] != (20, 10)
            or min(dynamic.shape[:2]) < 1 or not dynamic.is_floating_point()):
        raise ValueError('dynamic must be floating [B,P,20,10]')
    b, p = dynamic.shape[:2]
    for name, shape in (('player_mask', (b, p)), ('history_mask', (b, 20)),
                        ('requested_player_mask', (b, p))):
        value = data[name]
        if value.shape != shape or value.dtype != torch.bool or value.device != dynamic.device:
            raise ValueError(f'{name} must be boolean {shape} on the observation device')
    active = data['player_mask'] & data['history_mask'].any(1, keepdim=True)
    observed = active[..., None] & data['history_mask'][:, None, :]
    clean = {name: _clean_tensor(data[name], (b, p, 20, 2), dynamic, observed, name)
             for name in ('positions', 'velocities', 'orientation')}
    static = data['static']
    if static.shape != (b, p, 12):
        raise ValueError('static must be [B,P,12]')
    clean['roles'] = _clean_tensor(static[..., :6], (b, p, 6), dynamic, active, 'roles')
    raw = data['raw_motion']
    if raw.shape != (b, p, 20, 6):
        raise ValueError('raw_motion must be [B,P,20,6] in x,y,s,a,mathdir,matho order')
    # Actual raw speed and signed scalar acceleration: never dynamic channel
    # guesses, finite differences of speed, or acceleration times facing angle.
    clean['speed_acceleration'] = _clean_tensor(raw[..., 2:4], (b, p, 20, 2),
                                                dynamic, observed, 'raw speed/acceleration')
    if (clean['speed_acceleration'][..., 0] < 0).any():
        raise ValueError('Raw speed must be nonnegative')
    clean['ball'] = _clean_tensor(data['ball'], (b, 2), dynamic, active.any(1), 'ball')
    for name in ('target_mean', 'target_std'):
        value = data[name]
        if (value.shape != (2,) or value.device != dynamic.device or not value.is_floating_point()
                or value.requires_grad or not torch.isfinite(value).all()):
            raise ValueError(f'{name} must be fixed finite floating [2] metadata')
    if not (data['target_std'] > 0).all():
        raise ValueError('target_std must be positive')
    lengths = data['forecast_horizon']
    if (lengths.shape != (b,) or lengths.device != dynamic.device
            or lengths.dtype not in (torch.int32, torch.int64)
            or (lengths < 1).any() or (lengths > horizon).any()):
        raise ValueError('forecast_horizon must be integer [B] in 1..capacity')
    shift = batch.get('forecast_shift', torch.zeros_like(lengths))
    if (shift.shape != (b,) or shift.device != dynamic.device
            or shift.dtype not in (torch.int32, torch.int64) or (shift < 0).any()):
        raise ValueError('forecast_shift must be nonnegative integer [B] request metadata')
    requested = data['requested_player_mask']
    if (requested & ~active).any() or (active.any(1) & ~requested.any(1)).any():
        raise ValueError('Nonempty plays must request observed real players; empty plays request none')
    index = torch.arange(20, device=dynamic.device)[None].expand(b, -1)
    index = index.masked_fill(~data['history_mask'], -1).amax(1).clamp_min(0)
    clean['latest'] = {name: clean[name].gather(2, index[:, None, None, None].expand(b, p, 1, 2)).squeeze(2)
                       for name in ('positions', 'velocities', 'orientation')}
    clean.update(active=active, observed=observed, history_mask=data['history_mask'],
                 lengths=lengths, shift=shift, requested=requested, metadata=data)
    clean['request_mask'] = requested[..., None] & (
        torch.arange(horizon, device=dynamic.device)[None, None, :] < lengths[:, None, None])
    return clean


class EquivariantInteraction(nn.Module):
    """Reusable invariant weights times physical vector bases.

    Inputs: context[B,P,D] containing ONLY invariant scalars, physical positions
    and velocities/orientation[B,P,2], ball[B,2], player_mask[B,P], and optional
    invariant clock[B,P,3]. Passing an absolute-coordinate encoder context
    violates the caller contract. The trajectory model constructs its own.

    Output correction has velocity units (yards/second), with scalar_weights
    [B,P,P+2] in player, ball, null order. Self edges are excluded; the null
    vector is exactly zero. interaction=False removes player edges, keeping
    identical self/ball computations and parameter layout for matched controls.
    """

    def __init__(self, hidden_dim=128, interaction=True, geometry_scale=20., velocity_scale=10.):
        super().__init__()
        if type(hidden_dim) is not int or hidden_dim < 1:
            raise ValueError('hidden_dim must be a positive integer')
        if type(interaction) is not bool:
            raise ValueError('interaction must be boolean')
        self.hidden_dim = hidden_dim
        self.interaction = interaction
        self.geometry_scale = _positive(geometry_scale, 'geometry_scale')
        self.velocity_scale = _positive(velocity_scale, 'velocity_scale')
        self.self_net = nn.Sequential(nn.Linear(hidden_dim + 9, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 4))
        self.null_net = nn.Linear(hidden_dim + 9, 1)
        self.relation_net = nn.Sequential(nn.Linear(2 * hidden_dim + 13, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 3))

    def forward(self, context, positions, velocities, orientation, ball, player_mask, clock=None):
        if context.ndim != 3 or context.shape[-1] != self.hidden_dim:
            raise ValueError('context must be [B,P,hidden_dim] invariant scalars')
        b, p, _ = context.shape
        if min(b, p) < 1 or not context.is_floating_point():
            raise ValueError('context requires nonempty floating batch/slot dimensions')
        if (player_mask.shape != (b, p) or player_mask.dtype != torch.bool
                or player_mask.device != context.device):
            raise ValueError('player_mask must be bool [B,P]')
        context = _clean_tensor(context, (b, p, self.hidden_dim), context, player_mask, 'context')
        positions = _clean_tensor(positions, (b, p, 2), context, player_mask, 'positions')
        velocities = _clean_tensor(velocities, (b, p, 2), context, player_mask, 'velocities')
        orientation = _clean_tensor(orientation, (b, p, 2), context, player_mask, 'orientation')
        ball = _clean_tensor(ball, (b, 2), context, player_mask.any(1), 'ball')
        if clock is None:
            clock = context.new_zeros(b, p, 3)
        clock = _clean_tensor(clock, (b, p, 3), context, player_mask, 'clock')
        v, o = velocities / self.velocity_scale, orientation
        rb = (ball[:, None] - positions) / self.geometry_scale
        self_geometry = torch.stack((_dot(v, v), _dot(o, o), _dot(v, o),
                                     _dot(rb, rb), _dot(rb, v), _dot(rb, o)), -1)
        self_input = torch.cat((context, self_geometry, clock), -1)
        self_raw = self.self_net(self_input)
        self_coefficients, gate = self_raw[..., :3].tanh(), self_raw[..., 3:].sigmoid()
        self_vectors = torch.stack((velocities, orientation * self.velocity_scale,
                                    rb * self.velocity_scale), -2)
        correction = (self_coefficients[..., None] * self_vectors).sum(-2)

        # Nodes are real players followed by the true ball. No absolute scalar
        # coordinates, pseudoscalar cross products, or field-boundary features.
        node_positions = torch.cat((positions, ball[:, None]), 1)
        node_velocities = torch.cat((velocities, velocities.new_zeros(b, 1, 2)), 1)
        node_orientation = torch.cat((orientation, orientation.new_zeros(b, 1, 2)), 1)
        node_context = torch.cat((context, context.new_zeros(b, 1, self.hidden_dim)), 1)
        r = (node_positions[:, None] - positions[:, :, None]) / self.geometry_scale
        dv = (node_velocities[:, None] - velocities[:, :, None]) / self.velocity_scale
        vi, oi = v[:, :, None], o[:, :, None]
        vj, oj = node_velocities[:, None] / self.velocity_scale, node_orientation[:, None]
        ball_type = context.new_zeros(b, p, p + 1)
        ball_type[..., -1] = 1.
        geometry = torch.stack((_dot(r, r), _dot(dv, dv), _dot(r, dv),
                                _dot(r, vi), _dot(r, oi), _dot(dv, vi), _dot(dv, oi),
                                _dot(vi, vj), _dot(oi, oj), ball_type), -1)
        edge_input = torch.cat((context[:, :, None].expand(b, p, p + 1, self.hidden_dim),
                                node_context[:, None].expand(b, p, p + 1, self.hidden_dim),
                                geometry, clock[:, :, None].expand(b, p, p + 1, 3)), -1)
        edge_raw = self.relation_net(edge_input)
        edge_coefficients = edge_raw[..., 1:].tanh()
        node_mask = torch.cat((player_mask, player_mask.any(1, keepdim=True)), 1)
        edge_mask = player_mask[:, :, None] & node_mask[:, None]
        diagonal = torch.eye(p, device=context.device, dtype=torch.bool)
        edge_mask = edge_mask & ~torch.cat((diagonal, diagonal.new_zeros(p, 1)), 1)[None]
        if not self.interaction:
            edge_mask = edge_mask & (ball_type.bool())
        scores = edge_raw[..., 0].masked_fill(~edge_mask, -torch.inf)
        weights = torch.cat((scores, self.null_net(self_input)), -1).softmax(-1)
        weights = weights.masked_fill(~player_mask[..., None], 0.)
        edge_vectors = torch.stack((r * self.velocity_scale, dv * self.velocity_scale), -2)
        edge_correction = (edge_coefficients[..., None] * edge_vectors).sum(-2)
        correction = gate * (correction + (weights[..., :-1, None] * edge_correction).sum(-2))
        correction = correction.masked_fill(~player_mask[..., None], 0.)
        return {'correction': correction, 'scalar_weights': weights,
                'self_coefficients': self_coefficients.masked_fill(~player_mask[..., None], 0.),
                'edge_coefficients': edge_coefficients.masked_fill(~edge_mask[..., None], 0.),
                'gate': gate.masked_fill(~player_mask[..., None], 0.)}


class GeometricTrajectoryModel(nn.Module):
    """Invariant-history encoder and physical equivariant trajectory decoder.

    Default 20-frame history and 48-frame capacity, dt=0.1 seconds. Mean is
    normalized exactly once after physical decoding. Optional forecast_shift
    is the source boundary shift: the supplied latest observation is that many
    frames before the original pass boundary. It enters scalar timing context,
    never added displacement time. Roles static[...,0:6] are scalars.
    Temporal invariants use raw speed/actual scalar acceleration, vector norms
    and dot products, role codes, request horizon/shift/requested-player flag.

    No ObservedPlayEncoder is used: its projection includes absolute features.
    Guarantee: physical mean O(2) equivariance and translation invariance,
    including reflections, for transformed data geometry and fixed request
    metadata. Source normalization with anisotropic scales is a coordinate
    conversion, not itself an ordinary vector representation. Uncertainty and
    auxiliary fields are dummy zeros; the guarantee concerns the mean only.
    """

    def __init__(self, hidden_dim=128, horizon=48, interaction=True, decoder='increments',
                 temporal=True, dt=.1, geometry_scale=20., velocity_scale=10., acceleration_scale=10.):
        super().__init__()
        if type(hidden_dim) is not int or hidden_dim < 1:
            raise ValueError('hidden_dim must be a positive integer')
        if type(horizon) is not int or horizon < 1:
            raise ValueError('horizon must be a positive integer')
        if decoder not in ('increments', 'direct'):
            raise ValueError("decoder must be 'increments' or 'direct'")
        if type(temporal) is not bool:
            raise ValueError('temporal must be boolean')
        self.hidden_dim, self.horizon, self.decoder = hidden_dim, horizon, decoder
        self.dt = _positive(dt, 'dt')
        self.geometry_scale = _positive(geometry_scale, 'geometry_scale')
        self.velocity_scale = _positive(velocity_scale, 'velocity_scale')
        self.acceleration_scale = _positive(acceleration_scale, 'acceleration_scale')
        self.invariant_projection = nn.Sequential(nn.Linear(17, hidden_dim), nn.SiLU())
        self.temporal_gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True) if temporal else None
        self.context_norm = nn.LayerNorm(hidden_dim)
        self.interaction = EquivariantInteraction(hidden_dim, interaction, geometry_scale, velocity_scale)

    def _history_invariants(self, clean):
        v, o = clean['velocities'] / self.velocity_scale, clean['orientation']
        r = (clean['ball'][:, None, None] - clean['positions']) / self.geometry_scale
        s, a = clean['speed_acceleration'].unbind(-1)
        geometry = torch.stack((s / self.velocity_scale, a / self.acceleration_scale,
                                _dot(v, v), _dot(o, o), _dot(v, o),
                                _dot(r, r), _dot(r, v), _dot(r, o)), -1)
        b, p, t = clean['observed'].shape
        request = torch.stack((clean['lengths'].to(v.dtype) * self.dt / 10.,
                               clean['shift'].to(v.dtype) * self.dt / 10.), -1)
        request = torch.cat((request[:, None].expand(b, p, 2),
                             clean['requested'][..., None].to(v.dtype)), -1)
        features = torch.cat((geometry, clean['roles'][:, :, None].expand(b, p, t, 6),
                               request[:, :, None].expand(b, p, t, 3)), -1)
        return features.masked_fill(~clean['observed'][..., None], 0.)

    def _context(self, clean):
        features = self._history_invariants(clean)
        encoded = self.invariant_projection(features).masked_fill(~clean['observed'][..., None], 0.)
        b, p, t, d = encoded.shape
        if self.temporal_gru is not None:
            order = (~clean['history_mask']).long().argsort(dim=1, stable=True)
            compact = encoded.gather(2, order[:, None, :, None].expand(b, p, t, d))
            lengths = clean['history_mask'].sum(1).clamp_min(1).repeat_interleave(p).cpu()
            packed = pack_padded_sequence(compact.reshape(b * p, t, d), lengths,
                                          batch_first=True, enforce_sorted=False)
            _, state = self.temporal_gru(packed)
            context = state[0].reshape(b, p, d)
        else:
            context = encoded.sum(2) / clean['observed'].sum(2).clamp_min(1)[..., None]
        return self.context_norm(context).masked_fill(~clean['active'][..., None], 0.)

    def _clock(self, clean, step):
        dtype = clean['positions'].dtype
        clock = torch.stack(((step + 1 - clean['shift'].to(dtype)) * self.dt / 10.,
                              clean['lengths'].to(dtype) * self.dt / 10.,
                              clean['shift'].to(dtype) * self.dt / 10.), -1)
        return clock[:, None].expand(-1, clean['active'].shape[1], -1)

    def forward(self, batch):
        clean = _observations(batch, self.horizon)
        context = self._context(clean)
        latest = clean['latest']
        positions, velocity, orientation = (latest[name] for name in ('positions', 'velocities', 'orientation'))
        current = positions
        paths, weights, coefficients, gates = [], [], [], []
        for step in range(self.horizon):
            # Stop unused geometry before it can overflow and reject a short
            # valid request or contaminate its backward computation.
            step_active = clean['active'] & (step < clean['lengths'])[:, None]
            update = self.interaction(context, current, velocity, orientation, clean['ball'],
                                      step_active, self._clock(clean, step))
            if self.decoder == 'increments':
                current = current + (velocity + update['correction']) * self.dt
            else:
                time = (step + 1) * self.dt
                current = positions + (velocity + update['correction']) * time
            current = current.masked_fill(~step_active[..., None], 0.)
            paths.append(current - positions)
            weights.append(update['scalar_weights'])
            coefficients.append(update['self_coefficients'])
            gates.append(update['gate'])
        physical = torch.stack(paths, 2)
        mask = clean['request_mask']
        mean = displacement_to_mean(physical, clean['metadata']).masked_fill(~mask[..., None], 0.)
        return {'mean': mean, 'raw_variance': torch.zeros_like(mean),
                'auxiliary_mean': mean.new_zeros(*mean.shape[:-1], 4),
                'auxiliary_raw_variance': mean.new_zeros(*mean.shape[:-1], 4),
                'physical_displacement': physical.masked_fill(~mask[..., None], 0.),
                'request_mask': mask,
                'scalar_weights': torch.stack(weights, 2).masked_fill(~mask[..., None], 0.),
                'self_coefficients': torch.stack(coefficients, 2).masked_fill(~mask[..., None], 0.),
                'gate': torch.stack(gates, 2).masked_fill(~mask[..., None], 0.)}

    def geometric_residual(self, batch, predicted_paths, *, return_diagnostics=False):
        """Additive physical displacement residual conditional on supplied paths.

        predicted_paths[B,P,H,2] are yard displacements from latest observations
        for ALL observed context players, including unrequested ones. Invalid
        players and frames beyond forecast_horizon may be poisoned padding.
        Inputs and output are physical, never normalized. Increment residuals
        integrate the velocity corrections; direct residuals scale by elapsed
        time from the supplied latest observation, without adding forecast_shift.
        This conditional operation is distinct from recursive forward.
        """
        clean = _observations(batch, self.horizon)
        valid = clean['active'][..., None] & (
            torch.arange(self.horizon, device=clean['active'].device)[None, None] < clean['lengths'][:, None, None])
        b, p = clean['active'].shape
        paths = _clean_tensor(predicted_paths, (b, p, self.horizon, 2), clean['positions'], valid, 'predicted_paths')
        context, latest = self._context(clean), clean['latest']
        residuals, weights = [], []
        for step in range(self.horizon):
            step_active = clean['active'] & (step < clean['lengths'])[:, None]
            update = self.interaction(context, latest['positions'] + paths[:, :, step],
                                      latest['velocities'], latest['orientation'], clean['ball'],
                                      step_active, self._clock(clean, step))
            factor = self.dt if self.decoder == 'increments' else (step + 1) * self.dt
            residuals.append(update['correction'] * factor)
            weights.append(update['scalar_weights'])
        residual = torch.stack(residuals, 2)
        if self.decoder == 'increments':
            residual = residual.cumsum(2)
        residual = residual.masked_fill(~clean['request_mask'][..., None], 0.)
        if return_diagnostics:
            return {'physical_residual': residual,
                    'scalar_weights': torch.stack(weights, 2).masked_fill(~clean['request_mask'][..., None], 0.)}
        return residual


def geometric_objective(output, batch):
    """Separate masked physical-coordinate MSE; forward never reads labels.

    This coordinate-pooled objective uses no dummy uncertainty/auxiliary fields.
    Supervision must match the explicit request layout. Poisoned masked target
    values are sanitized before subtraction, giving exactly zero masked grads.
    """
    mean, target, mask = output['mean'], batch['target'], batch['target_mask']
    if target.shape != mean.shape or target.device != mean.device or target.dtype != mean.dtype:
        raise ValueError('target must match mean shape, dtype and device')
    if (mask.shape != mean.shape[:-1] or mask.dtype != torch.bool or mask.device != mean.device
            or not torch.equal(mask, output['request_mask'])):
        raise ValueError('target_mask must match explicit request_mask')
    prediction = mean.masked_fill(~mask[..., None], 0.)
    target = target.masked_fill(~mask[..., None], 0.)
    if not torch.isfinite(target).all() or not torch.isfinite(prediction).all():
        raise ValueError('Nonfinite valid supervision/prediction')
    error = (prediction - target) * batch['target_std'].to(mean.dtype)
    loss = error.square().sum() / (2 * mask.sum()).clamp_min(1)
    return {'loss': loss, 'physical_mse': loss}
