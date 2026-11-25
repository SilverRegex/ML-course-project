"""Observation-only path hypotheses, with physical-yard decoders.

No score or novelty claim: the shared encoder is a comparison scaffold. The
variance and four-dimensional auxiliary outputs are untrained compatibility
zeros. Training uses the separately exported physical MSE, with no hidden loss.
"""

import math

import torch
from torch import nn

from nfl_exploration_common import (
    ObservedPlayEncoder, displacement_to_mean, latest_geometry,
    observation_inputs, request_mask,
)


def cubic_bspline_basis(time, num_controls, duration=4.8, derivative=0):
    """Clamped uniform cubic basis; time/duration are physical seconds.

    K includes the release control. Partition of unity holds on [0,duration];
    Greville abscissae reproduce linear time. Beyond duration the path holds
    its endpoint (derivatives zero). Duration broadcasts against time, e.g.
    time[1,H] and duration[B,1]. Derivatives have second**(-order) units.
    No knots or basis values are learned from any labels.
    """
    if type(num_controls) is not int or num_controls < 4:
        raise ValueError('A cubic spline requires at least four controls')
    if derivative not in (0, 1, 2):
        raise ValueError('derivative must be 0, 1 or 2')
    if not torch.is_tensor(time) or not time.is_floating_point():
        raise ValueError('time must be a floating point tensor')
    duration = torch.as_tensor(duration, device=time.device, dtype=time.dtype)
    if not torch.isfinite(time).all() or (time < 0).any():
        raise ValueError('time must be finite and nonnegative')
    if not torch.isfinite(duration).all() or (duration <= 0).any():
        raise ValueError('duration must be finite and positive')
    unbounded = time / duration
    u = unbounded.clamp(0., 1.)[..., None]
    knots = torch.cat((time.new_zeros(4),
                       torch.arange(1, num_controls - 3, device=time.device,
                                    dtype=time.dtype) / (num_controls - 3),
                       time.new_ones(4)))
    # Include the final nonempty interval at u=1: exact left endpoint limit.
    base = (((u >= knots[:-1]) & (u < knots[1:])) |
            ((u == 1) & (knots[:-1] < 1) & (knots[1:] == 1))).to(time.dtype)
    values = [base]
    for degree in range(1, 4):
        count = len(knots) - degree - 1
        left = knots[degree:degree + count] - knots[:count]
        right = knots[degree + 1:degree + 1 + count] - knots[1:1 + count]
        inv_left = torch.where(left > 0, 1 / left.clamp_min(torch.finfo(time.dtype).tiny), 0.)
        inv_right = torch.where(right > 0, 1 / right.clamp_min(torch.finfo(time.dtype).tiny), 0.)
        current = [((u - knots[:count]) * inv_left * values[0][..., :count] +
                    (knots[degree + 1:degree + 1 + count] - u) * inv_right * values[0][..., 1:count + 1])]
        for order in range(1, min(degree, derivative) + 1):
            current.append(degree * (inv_left * values[order - 1][..., :count] -
                                     inv_right * values[order - 1][..., 1:count + 1]))
        values = current
    result = values[derivative] / duration[..., None] ** derivative
    if derivative:
        result = result.masked_fill((unbounded > 1)[..., None], 0.)
    return result


def decode_bspline(controls, basis):
    """Linear physical decoder: controls[B,P,K,2], basis[H,K] or [B,H,K]."""
    if controls.ndim != 4 or controls.shape[-1] != 2 or basis.ndim not in (2, 3):
        raise ValueError('Expected controls[B,P,K,2] and basis[H,K] or [B,H,K]')
    if basis.shape[-1] != controls.shape[-2] or (basis.ndim == 3 and basis.shape[0] != controls.shape[0]):
        raise ValueError('Control and basis dimensions disagree')
    return (torch.einsum('hk,bpkd->bphd', basis, controls) if basis.ndim == 2 else
            torch.einsum('bhk,bpkd->bphd', basis, controls))


def decode_endpoint_bridge(endpoint, shape_controls, time, duration):
    """Physical endpoint ramp plus cubic shape with two exact zero anchors.

    endpoint[B,P,2], shape_controls[B,P,K-2,2], time[B,H], duration[B,1]
    are yard displacements and elapsed physical seconds from the latest input.
    K includes both zero shape controls. Beyond arrival the endpoint is held.
    No endpoint is obtained from the ball, labels, or future coordinates.
    """
    if (endpoint.ndim != 3 or endpoint.shape[-1] != 2 or
            shape_controls.ndim != 4 or shape_controls.shape[:2] != endpoint.shape[:2] or
            shape_controls.shape[-1] != 2 or shape_controls.shape[-2] < 2 or
            time.ndim != 2 or time.shape[0] != endpoint.shape[0] or
            duration.shape != (endpoint.shape[0], 1)):
        raise ValueError('Bridge requires endpoint[B,P,2], shape[B,P,K-2,2], time[B,H], duration[B,1]')
    for value in (shape_controls, time, duration):
        if value.device != endpoint.device or value.dtype != endpoint.dtype:
            raise ValueError('Bridge inputs must share floating dtype and device')
    if not endpoint.is_floating_point() or not torch.isfinite(endpoint).all() or not torch.isfinite(shape_controls).all():
        raise ValueError('Bridge endpoint and shape controls must be finite floating tensors')
    zero = shape_controls.new_zeros(*endpoint.shape[:2], 1, 2)
    controls = torch.cat((zero, shape_controls, zero), -2)
    basis = cubic_bspline_basis(time, controls.shape[-2], duration)
    progress = (time / duration).clamp(0., 1.)
    shape = decode_bspline(controls, basis)
    physical = progress[:, None, :, None] * endpoint[:, :, None] + shape
    return {'physical_displacement': physical, 'shape_displacement': shape,
            'shape_controls_physical': controls, 'basis': basis, 'arrival_progress': progress}


def integrate_accelerations(initial_velocity, accelerations, dt=0.1):
    """Exact piecewise-constant acceleration steps, from displacement zero.

    Velocity is yards/second, acceleration yards/second**2, dt seconds. Return
    physical displacement and end-of-step velocity; time is never phase time.
    """
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError('dt must be positive finite seconds')
    if (accelerations.ndim < 2 or accelerations.shape[-1] != 2 or
            initial_velocity.shape != accelerations.shape[:-2] + (2,)):
        raise ValueError('Initial velocity and acceleration shapes disagree')
    if not torch.isfinite(initial_velocity).all() or not torch.isfinite(accelerations).all():
        raise ValueError('Integration requires finite physical inputs')
    velocity = initial_velocity[..., None, :] + dt * accelerations.cumsum(-2)
    before = torch.cat((initial_velocity[..., None, :], velocity[..., :-1, :]), -2)
    displacement = (dt * before + 0.5 * dt ** 2 * accelerations).cumsum(-2)
    return displacement, velocity


class PathTrajectoryModel(nn.Module):
    """Direct, cubic spline, endpoint bridge, or soft switching acceleration.

    Defaults: H=48, physical 0.1-second frames, K=10 including one exact zero
    control, three latent modes. These modes are not observed tactic labels.
    Arrival-progress t/H requires known_forecast_horizon=True. Otherwise even
    phase conditioning cannot read the requested length (only output masking
    reads it). Spline local_residual=0 is the capacity-matched default; a positive
    value enables a full direct residual head, an explicitly larger model.
    Endpoint bridge always requires explicit known arrival; its shape and
    optional direct residual vanish at origin/arrival. GRU remains the default.
    Champion encoding supplies context only (history=None), with its own
    optional player attention; no second spatial layer is added here.
    """
    dummy_compatibility_fields = ('raw_variance', 'auxiliary_mean', 'auxiliary_raw_variance')

    def __init__(self, hidden_dim=128, horizon=48, representation='direct', *,
                 num_controls=10, num_modes=3, phase='physical_time',
                 known_forecast_horizon=False, local_residual=0.,
                 max_acceleration=12., spatial=True, heads=4, encoder_kind='gru'):
        super().__init__()
        if type(horizon) is not int or not 1 <= horizon <= 48:
            raise ValueError('horizon must be an integer in 1..48')
        if representation not in ('direct', 'bspline', 'switching', 'endpoint_bridge'):
            raise ValueError('Unknown path representation')
        if phase not in ('physical_time', 'arrival_progress'):
            raise ValueError('Unknown forecast phase')
        if type(known_forecast_horizon) is not bool:
            raise ValueError('known_forecast_horizon must be boolean')
        if phase == 'arrival_progress' and not known_forecast_horizon:
            raise ValueError('arrival_progress requires an explicitly known forecast horizon')
        if representation == 'endpoint_bridge' and not known_forecast_horizon:
            raise ValueError('endpoint_bridge requires an explicitly known forecast horizon')
        if encoder_kind not in ('gru', 'champion'):
            raise ValueError('encoder_kind must be gru or champion')
        if type(num_controls) is not int or num_controls < 4:
            raise ValueError('num_controls must be at least four')
        if type(num_modes) is not int or not 1 <= num_modes <= 8:
            raise ValueError('num_modes must be an integer in 1..8')
        if not math.isfinite(local_residual) or local_residual < 0 or (local_residual and representation not in ('bspline', 'endpoint_bridge')):
            raise ValueError('Nonnegative local residual is available only for bspline or endpoint_bridge')
        if not math.isfinite(max_acceleration) or max_acceleration <= 0:
            raise ValueError('max_acceleration must be positive finite yards/second**2')
        self.horizon, self.representation = horizon, representation
        self.num_controls, self.num_modes, self.phase = num_controls, num_modes, phase
        self.known_forecast_horizon, self.local_residual = known_forecast_horizon, local_residual
        self.max_acceleration, self.dt = max_acceleration, 0.1
        self.encoder_kind = encoder_kind
        if encoder_kind == 'champion':
            from nfl_champion_context import ChampionObservationEncoder
            self.encoder = ChampionObservationEncoder(hidden_dim=hidden_dim, spatial=spatial, heads=heads)
        else:
            self.encoder = ObservedPlayEncoder(hidden_dim, spatial=spatial, heads=heads)
        self.horizon_conditioner = nn.Linear(hidden_dim + 1, hidden_dim) if known_forecast_horizon else None
        # Preserve frame indices across .float()/.double(): upcasting a rounded
        # float32 clock would move arrival endpoints and derivative evaluation.
        self.register_buffer('frame_indices', torch.arange(1, horizon + 1))
        if representation == 'direct':
            self.path_head = nn.Linear(hidden_dim, horizon * 2)
        elif representation in ('bspline', 'endpoint_bridge'):
            # Bridge: two endpoint outputs plus 2*(K-2) shape outputs. Same
            # schema/capacity as the spline's 2*(K-1) free coordinates.
            self.path_head = nn.Linear(hidden_dim, (num_controls - 1) * 2)
            self.residual_head = nn.Linear(hidden_dim, horizon * 2) if local_residual else None
        else:
            self.acceleration_head = nn.Linear(hidden_dim, num_modes * 2)
            self.mode_head = nn.Sequential(nn.Linear(hidden_dim + 1, hidden_dim), nn.Tanh(),
                                           nn.Linear(hidden_dim, num_modes))

    def parameter_counts(self):
        """Report capacity rather than assuming matched encoders imply matched heads."""
        encoder = sum(p.numel() for p in self.encoder.parameters())
        conditioner = (sum(p.numel() for p in self.horizon_conditioner.parameters())
                       if self.horizon_conditioner is not None else 0)
        total = sum(p.numel() for p in self.parameters())
        residual = (sum(p.numel() for p in self.residual_head.parameters())
                    if getattr(self, 'residual_head', None) is not None else 0)
        return {'encoder': encoder, 'horizon_conditioner': conditioner,
                'representation_head': total - encoder - conditioner - residual,
                'optional_direct_residual': residual, 'total': total}

    def forward(self, batch):
        observations = observation_inputs(batch)
        encoded = self.encoder(observations)
        mask = request_mask(observations, self.horizon)
        context = encoded['context']
        b, p = context.shape[:2]
        clock_dtype = (torch.float32 if self.representation == 'endpoint_bridge' and
                       context.dtype != torch.float64 else context.dtype)
        time = (self.frame_indices.to(clock_dtype) * self.dt)[None].expand(b, -1)
        duration = time.new_full((b, 1), 4.8)
        if self.known_forecast_horizon:
            length = observations['forecast_horizon'].to(context.dtype)
            feature = (length / self.horizon)[:, None, None].expand(b, p, 1)
            context = self.horizon_conditioner(torch.cat((context, feature), -1))
            if self.phase == 'arrival_progress':
                duration = observations['forecast_horizon'].to(clock_dtype)[:, None] * self.dt
        phase = time / duration if self.phase == 'arrival_progress' else time
        diagnostics = {'phase_values': phase, 'physical_time': time, 'forecast_mask': mask}
        if 'forecast_shift' in observations:
            shift = observations['forecast_shift']
            if (shift.shape != (b,) or shift.device != time.device or
                    shift.dtype not in (torch.int32, torch.int64) or (shift < 0).any()):
                raise ValueError('forecast_shift must be nonnegative integer [B] on the observation device')
            diagnostics['time_relative_to_pass'] = time - shift.to(time.dtype)[:, None] * self.dt
        if self.representation == 'direct':
            physical = self.path_head(context).reshape(b, p, self.horizon, 2)
        elif self.representation == 'bspline':
            free = self.path_head(context).reshape(b, p, self.num_controls - 1, 2)
            controls = torch.cat((free.new_zeros(b, p, 1, 2), free), -2)
            controls = controls.masked_fill(~encoded['active'][..., None, None], 0.)
            basis = cubic_bspline_basis(time, self.num_controls, duration)
            physical = decode_bspline(controls, basis)
            if self.residual_head is not None:
                physical = physical + self.local_residual * self.residual_head(context).reshape(b, p, self.horizon, 2)
            diagnostics.update(controls_physical=controls, basis=basis)
        elif self.representation == 'endpoint_bridge':
            # Use FP32 physical bridge algebra even under encoder autocast;
            # preserve FP64 callers. Frame time never gains forecast_shift.
            dtype = torch.float64 if context.dtype == torch.float64 else torch.float32
            parameters = self.path_head(context).to(dtype).reshape(b, p, self.num_controls - 1, 2)
            parameters = parameters.masked_fill(~encoded['active'][..., None, None], 0.)
            endpoint, shape_controls = parameters[..., 0, :], parameters[..., 1:, :]
            bridge_time = (self.frame_indices.to(dtype) * self.dt)[None].expand(b, -1)
            arrival_duration = observations['forecast_horizon'].to(dtype)[:, None] * self.dt
            with torch.autocast(device_type=context.device.type, enabled=False):
                bridge = decode_endpoint_bridge(endpoint, shape_controls, bridge_time, arrival_duration)
                physical = bridge.pop('physical_displacement')
            if self.residual_head is not None:
                # Additional direct capacity is explicitly weighted and remains
                # zero at both anchors, rather than moving the predicted endpoint.
                progress = bridge['arrival_progress']
                envelope = 4 * progress * (1 - progress)
                residual = (self.local_residual * envelope[:, None, :, None] *
                            self.residual_head(context).to(dtype).reshape(b, p, self.horizon, 2))
                physical = physical + residual
                diagnostics['direct_residual_physical'] = residual.masked_fill(~mask[..., None], 0.)
            diagnostics.update(bridge, endpoint_physical=endpoint,
                               arrival_duration=arrival_duration)
        else:
            mode_acc = self.max_acceleration * self.acceleration_head(context).reshape(b, p, self.num_modes, 2).tanh()
            time_features = phase[:, None, :, None].expand(b, p, self.horizon, 1)
            state = context[:, :, None].expand(b, p, self.horizon, context.shape[-1])
            probabilities = self.mode_head(torch.cat((state, time_features), -1)).softmax(-1)
            acceleration = torch.einsum('bphm,bpmd->bphd', probabilities, mode_acc)
            geometry, _, _ = latest_geometry(observations)
            physical, velocity = integrate_accelerations(geometry['velocities'], acceleration, self.dt)
            diagnostics.update(mode_probabilities=probabilities, mode_accelerations=mode_acc,
                               accelerations=acceleration.masked_fill(~mask[..., None], 0.),
                               velocities=velocity.masked_fill(~mask[..., None], 0.))
        physical = physical.masked_fill(~mask[..., None], 0.)
        mean = displacement_to_mean(physical, observations)
        # Padded means encode physical zero, which need not be normalized zero.
        return dict(mean=mean, raw_variance=torch.zeros_like(mean),
                    auxiliary_mean=mean.new_zeros(b, p, self.horizon, 4),
                    auxiliary_raw_variance=mean.new_zeros(b, p, self.horizon, 4),
                    physical_displacement=physical, **diagnostics)


def path_objective(output, batch):
    """Explicit pooled coordinate MSE in yards squared; no auxiliary objective.

    Target_mask may omit supervision within the request (including gaps), but
    cannot supervise an unrequested context player or frame. Poisoned padding
    is discarded before arithmetic and has exactly zero gradient.
    """
    mean, target, mask = output['mean'], batch['target'], batch['target_mask']
    if (mean.ndim != 4 or mean.shape[-1] != 2 or not mean.is_floating_point() or
            not target.is_floating_point() or target.shape != mean.shape or
            mask.shape != mean.shape[:-1] or mask.dtype != torch.bool):
        raise ValueError('Target and supervision mask shapes disagree')
    forecast = output['forecast_mask']
    if (forecast.shape != mask.shape or forecast.dtype != torch.bool or
            forecast.device != mean.device):
        raise ValueError('Forecast mask must be boolean with the exact supervision shape and device')
    if mask.device != mean.device or target.device != mean.device or not mask.any():
        raise ValueError('Require nonempty supervision on the prediction device')
    if (mask & ~forecast).any():
        raise ValueError('Supervision must lie within the explicit inference request')
    clean_mean = mean.masked_fill(~mask[..., None], 0.)
    clean_target = target.masked_fill(~mask[..., None], 0.)
    if not torch.isfinite(clean_mean).all() or not torch.isfinite(clean_target).all():
        raise ValueError('Nonfinite supervised predictions or targets')
    scale = batch['target_std']
    if not scale.is_floating_point():
        raise ValueError('Target standard deviation must be floating point')
    if scale.shape != (2,) or not torch.isfinite(scale).all() or (scale <= 0).any() or scale.requires_grad:
        raise ValueError('Target standard deviation must be fixed, finite and positive')
    # Accumulate mixed/half precision heads in float32 while retaining float64
    # analytic callers; a finite residual can otherwise overflow on reduction.
    dtype = torch.float64 if torch.float64 in (mean.dtype, target.dtype) else torch.float32
    error = (clean_mean.to(dtype) - clean_target.to(dtype)) * scale.to(device=mean.device, dtype=dtype)
    loss = error.square().sum() / (2 * mask.sum())
    if not torch.isfinite(loss):
        raise FloatingPointError('Physical path objective overflow')
    return {'loss': loss, 'position_mse_yards2': loss}
