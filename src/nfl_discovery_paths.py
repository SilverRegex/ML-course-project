"""Strong-encoder discovery paths; physical decoders, observation-only forward.

Directions are hypotheses, not accuracy/novelty claims. Earlier compact spline
RMSE 0.544568 beat direct 0.555202, while arrival spline 0.562007 and switching
0.579471 did not help (same development split, seed 0, 120 passes). Here the
source champion CNN and player attention replace that compact encoder.

All heads learn yard displacements or yards/second, and source centering/scaling
is applied exactly once, after physical decoding. Time is frame * 0.1 seconds
from the last observation; forecast_shift never adds displacement time.
Untrained variance/auxiliary compatibility outputs are explicitly dummy zeros.

Training: pooled physical coordinate MSE + auxiliary_weight (default 0.1) *
the declared direction auxiliary, also in yards squared. Adaptive segments and
endpoint shape use consecutive-displacement MSE, including the known zero
origin. Multiscale uses half the sum of coarse and fine physical MSE; coarse
labels are request-masked local averages, fine labels are their exact residual.
No likelihood, endpoint-to-ball constraint, oracle choice, or extra hidden loss.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from nfl_champion_context import ChampionObservationEncoder
from nfl_exploration_common import displacement_to_mean, observation_inputs, request_mask
from nfl_path_models import cubic_bspline_basis, decode_bspline, decode_endpoint_bridge


__all__ = ['DiscoveryPathModel', 'decode_adaptive_segments', 'masked_temporal_average',
           'training_objective']


def decode_adaptive_segments(time, duration_logits, segment_velocities, duration, turn_width=0.08):
    """Integrate smoothly changing velocities with learned ordered turn times.

    time[H] is elapsed seconds (zero allowed); logits[B,P,K] partition duration
    seconds, and velocities[B,P,K,2] are yards/second. Cumulative softmax
    durations give ordered change points, not fixed knots. Integrating sigmoid
    velocity transitions analytically anchors displacement exactly at zero.
    turn_width is a fixed positive transition width in seconds, not a learned
    turn time. Tiny/underflowed durations may collapse; diagnostics expose this
    without a minimum-duration regularizer hiding that failure mode.
    """
    if (time.ndim != 1 or not time.is_floating_point() or not 1 <= time.numel() <= 49
            or duration_logits.ndim != 3 or not 2 <= duration_logits.shape[-1] <= 16
            or segment_velocities.shape != (*duration_logits.shape, 2)):
        raise ValueError('Require time[H<=49], logits[B,P,2<=K<=16], velocities[B,P,K,2]')
    if not math.isfinite(duration) or duration <= 0 or not math.isfinite(turn_width) or turn_width <= 0:
        raise ValueError('duration and turn_width must be positive finite seconds')
    for value in (duration_logits, segment_velocities):
        if value.device != time.device or value.dtype != time.dtype:
            raise ValueError('Adaptive inputs must share floating dtype and device')
    if any(not torch.isfinite(value).all() for value in (time, duration_logits, segment_velocities)) or (time < 0).any():
        raise ValueError('Adaptive inputs must be finite; time must be nonnegative')
    fractions = duration_logits.softmax(-1)
    durations = duration * fractions
    change_times = durations.cumsum(-1)[..., :-1]
    z = (time[None, None, :, None] - change_times[..., None, :]) / turn_width
    # Integral from 0 to t of sigmoid((s - change_time) / turn_width).
    integral = turn_width * (F.softplus(z) - F.softplus(-change_times[..., None, :] / turn_width))
    changes = segment_velocities[..., 1:, :] - segment_velocities[..., :-1, :]
    physical = (time[None, None, :, None] * segment_velocities[..., :1, :]
                + torch.einsum('bphk,bpkd->bphd', integral, changes))
    return dict(physical_displacement=physical, change_times_seconds=change_times,
                segment_durations_seconds=durations, segment_velocities=segment_velocities,
                transition_probabilities=z.sigmoid(),
                duration_entropy=-(fractions * fractions.clamp_min(torch.finfo(time.dtype).tiny).log()).sum(-1))


def masked_temporal_average(physical, mask, window=5):
    """Supervision-only local average, excluding padding BEFORE arithmetic.

    physical[B,P,H,2], boolean mask[B,P,H]. No missing player/frame becomes a
    zero label; the denominator counts only actual labels. Never used forward.
    """
    if (physical.ndim != 4 or physical.shape[-1] != 2 or mask.shape != physical.shape[:-1]
            or mask.dtype != torch.bool or mask.device != physical.device):
        raise ValueError('Require physical[B,P,H,2] and boolean mask[B,P,H]')
    if type(window) is not int or not 1 <= window <= 15 or window % 2 != 1:
        raise ValueError('window must be an odd integer in 1..15')
    clean = physical.masked_fill(~mask[..., None], 0.)
    values = F.pad(clean.transpose(-1, -2), (window // 2, window // 2)).unfold(-1, window, 1).sum(-1)
    count = F.pad(mask.to(physical.dtype), (window // 2, window // 2)).unfold(-1, window, 1).sum(-1)
    return (values.transpose(-1, -2) / count.clamp_min(1)[..., None]).masked_fill(~mask[..., None], 0.)


class DiscoveryPathModel(nn.Module):
    """Three physical path heads on the full champion observation encoder.

    Controls: K=num_segments (2..16), num_controls (4..32), turn_width in
    seconds, supervision averaging_window (odd 1..15), auxiliary_weight>=0.
    Encoder controls retain source defaults: feature_multiplier=64, layers=3,
    heads=8, dropout=.05. A deliberately small preflight config is hidden_dim=16,
    horizon=8, feature_multiplier=2, layers=1, heads=4, dropout=0,
    num_segments=3, num_controls=4; this is not the discovery training recipe.

    adaptive_segments uses learned ordered velocity changes over horizon*.1.
    endpoint_shape learns each player's endpoint at the explicitly requested
    forecast_horizon*.1 and conditions on that known duration. Cubic shape and
    a full framewise residual vanish at both anchors, retaining sharp turns.
    multiscale_path couples a zero-origin cubic coarse path into the fine head
    as an input; fine has unrestricted per-frame sharp-turn capacity. Adaptive
    and multiscale predictions are prefix-invariant to shorter output requests.
    Endpoint duration is a request, never inferred from labels or ball arrival.

    Forward requires the shared observation contract and returns mean[B,P,H,2],
    forecast_mask, physical_displacement, compatibility fields and diagnostics.
    Padded physical outputs are zero; their normalized means encode physical
    zero, which need not be normalized zero. All stochasticity is encoder
    dropout; generator is unused by the deterministic training objective.
    """

    directions = ('adaptive_segments', 'endpoint_shape', 'multiscale_path')
    dummy_compatibility_fields = ('raw_variance', 'auxiliary_mean', 'auxiliary_raw_variance')

    def __init__(self, hidden_dim=256, horizon=48, direction='adaptive_segments', *,
                 num_segments=5, num_controls=8, turn_width=0.08, auxiliary_weight=0.1,
                 averaging_window=5, feature_multiplier=64, layers=3, heads=8,
                 dropout=0.05):
        super().__init__()
        if direction not in self.directions:
            raise ValueError(f'direction must be one of {self.directions}')
        if type(horizon) is not int or not 1 <= horizon <= 48:
            raise ValueError('horizon must be an integer in 1..48')
        if type(num_segments) is not int or not 2 <= num_segments <= 16:
            raise ValueError('num_segments must be an integer in 2..16')
        if type(num_controls) is not int or not 4 <= num_controls <= 32:
            raise ValueError('num_controls must be an integer in 4..32')
        if not math.isfinite(turn_width) or turn_width <= 0:
            raise ValueError('turn_width must be positive finite seconds')
        if not math.isfinite(auxiliary_weight) or auxiliary_weight < 0:
            raise ValueError('auxiliary_weight must be finite and nonnegative')
        if type(averaging_window) is not int or not 1 <= averaging_window <= 15 or averaging_window % 2 != 1:
            raise ValueError('averaging_window must be an odd integer in 1..15')
        self.hidden_dim, self.horizon, self.direction = hidden_dim, horizon, direction
        self.num_segments, self.num_controls = num_segments, num_controls
        self.turn_width, self.auxiliary_weight = turn_width, auxiliary_weight
        self.averaging_window = averaging_window
        self.encoder = ChampionObservationEncoder(hidden_dim, heads=heads,
                                                  feature_multiplier=feature_multiplier,
                                                  layers=layers, dropout=dropout)
        self.register_buffer('frame_indices', torch.arange(1, horizon + 1))
        if direction == 'adaptive_segments':
            self.duration_head = nn.Linear(hidden_dim, num_segments)
            self.velocity_head = nn.Linear(hidden_dim, num_segments * 2)
        elif direction == 'endpoint_shape':
            self.horizon_conditioner = nn.Sequential(nn.Linear(hidden_dim + 1, hidden_dim), nn.SiLU())
            self.endpoint_head = nn.Linear(hidden_dim, 2)
            self.shape_head = nn.Linear(hidden_dim, (num_controls - 2) * 2)
            self.turn_residual_head = nn.Linear(hidden_dim, horizon * 2)
        else:
            self.coarse_head = nn.Linear(hidden_dim, (num_controls - 1) * 2)
            self.fine_head = nn.Sequential(nn.Linear(hidden_dim + horizon * 2, hidden_dim),
                                           nn.SiLU(), nn.Linear(hidden_dim, horizon * 2))

    def forward(self, batch):
        observations = observation_inputs(batch)
        context = self.encoder(observations)['context']
        mask = request_mask(observations, self.horizon)
        b, p = context.shape[:2]
        dtype = torch.float64 if context.dtype == torch.float64 else torch.float32
        time = self.frame_indices.to(dtype) * 0.1
        diagnostics = {}
        if self.direction == 'adaptive_segments':
            logits = self.duration_head(context).to(dtype)
            velocities = self.velocity_head(context).to(dtype).reshape(b, p, self.num_segments, 2)
            with torch.autocast(device_type=context.device.type, enabled=False):
                diagnostics = decode_adaptive_segments(time, logits, velocities, self.horizon * 0.1, self.turn_width)
                physical = diagnostics.pop('physical_displacement')
        elif self.direction == 'endpoint_shape':
            length = observations['forecast_horizon']
            feature = (length.to(context.dtype) / self.horizon)[:, None, None].expand(b, p, 1)
            conditioned = self.horizon_conditioner(torch.cat((context, feature), -1))
            endpoint = self.endpoint_head(conditioned).to(dtype)
            shape = self.shape_head(conditioned).to(dtype).reshape(b, p, self.num_controls - 2, 2)
            raw_residual = self.turn_residual_head(conditioned).to(dtype).reshape(b, p, self.horizon, 2)
            duration = length.to(dtype)[:, None] * 0.1
            with torch.autocast(device_type=context.device.type, enabled=False):
                diagnostics = decode_endpoint_bridge(endpoint, shape, time[None].expand(b, -1), duration)
                progress = diagnostics['arrival_progress']
                residual = 4 * progress[:, None, :, None] * (1 - progress[:, None, :, None]) * raw_residual
                physical = diagnostics.pop('physical_displacement') + residual
                diagnostics.update(endpoint_physical=endpoint, arrival_duration_seconds=duration,
                                   turn_residual_physical=residual.masked_fill(~mask[..., None], 0.))
        else:
            free = self.coarse_head(context).to(dtype).reshape(b, p, self.num_controls - 1, 2)
            controls = torch.cat((free.new_zeros(b, p, 1, 2), free), -2)
            with torch.autocast(device_type=context.device.type, enabled=False):
                basis = cubic_bspline_basis(time, self.num_controls, self.horizon * 0.1)
                coarse = decode_bspline(controls, basis)
            # Do not detach: mean and scale supervision train the coupled path.
            fine = self.fine_head(torch.cat((context, coarse.flatten(-2).to(context.dtype)), -1))
            fine = fine.to(dtype).reshape(b, p, self.horizon, 2)
            physical = coarse + fine
            diagnostics.update(coarse_displacement=coarse.masked_fill(~mask[..., None], 0.),
                               fine_displacement=fine.masked_fill(~mask[..., None], 0.),
                               controls_physical=controls, basis=basis)
        physical = physical.masked_fill(~mask[..., None], 0.)
        mean = displacement_to_mean(physical, observations)
        return dict(mean=mean, raw_variance=torch.zeros_like(mean),
                    auxiliary_mean=mean.new_zeros(b, p, self.horizon, 4),
                    auxiliary_raw_variance=mean.new_zeros(b, p, self.horizon, 4),
                    forecast_mask=mask, physical_displacement=physical, physical_time=time, **diagnostics)

    def training_objective(self, batch, generator=None):
        """Finite scalar losses; exact request/label masks, no random sampling.

        Returns loss, position_mse_yards2, auxiliary_loss_yards2,
        auxiliary_coefficient and the named mechanism loss(es). Coefficients
        are also scalar tensors for direct logging. No auxiliary dataset labels
        are required. generator is accepted without consuming its state.
        """
        output = self(batch)
        mask, target = batch['target_mask'], batch['target']
        expected = output['forecast_mask']
        if (mask.dtype != torch.bool or mask.shape != expected.shape or mask.device != expected.device
                or not torch.equal(mask, expected)):
            raise ValueError('target_mask must exactly match the explicit inference request')
        if (target.shape != output['mean'].shape or not target.is_floating_point()
                or target.device != expected.device):
            raise ValueError('target must be floating [B,P,H,2] on the observation device')
        clean = target.masked_fill(~mask[..., None], 0.)
        if not torch.isfinite(clean).all():
            raise ValueError('Nonfinite supervised targets')
        dtype = output['physical_displacement'].dtype
        truth = (clean.to(dtype) * batch['target_std'].to(dtype) + batch['target_mean'].to(dtype))
        truth = truth.masked_fill(~mask[..., None], 0.)
        prediction = output['physical_displacement']

        def mse(predicted, actual, valid):
            error = (predicted - actual).masked_fill(~valid[..., None], 0.)
            return error.square().sum() / (2 * valid.sum()).clamp_min(1)

        position = mse(prediction, truth, mask)
        components = {}
        if self.direction == 'multiscale_path':
            coarse_truth = masked_temporal_average(truth, mask, self.averaging_window)
            coarse_loss = mse(output['coarse_displacement'], coarse_truth, mask)
            fine_loss = mse(output['fine_displacement'], truth - coarse_truth, mask)
            auxiliary = 0.5 * (coarse_loss + fine_loss)
            components.update(coarse_mse_yards2=coarse_loss, fine_mse_yards2=fine_loss)
        else:
            origin = prediction.new_zeros(*prediction.shape[:2], 1, 2)
            previous_valid = torch.cat((torch.ones_like(mask[..., :1]), mask[..., :-1]), -1)
            valid = mask & previous_valid
            predicted_increment = prediction - torch.cat((origin, prediction[..., :-1, :]), -2)
            true_increment = truth - torch.cat((origin, truth[..., :-1, :]), -2)
            auxiliary = mse(predicted_increment, true_increment, valid)
            components['increment_mse_yards2'] = auxiliary
        loss = position + self.auxiliary_weight * auxiliary
        result = dict(loss=loss, position_mse_yards2=position, auxiliary_loss_yards2=auxiliary,
                      auxiliary_coefficient=loss.new_tensor(self.auxiliary_weight), **components)
        if any(value.ndim != 0 or not torch.isfinite(value) for value in result.values()):
            raise ValueError('Nonfinite physical path objective')
        return result


def training_objective(model, batch, generator=None):
    """Functional adapter for trainer dispatch; identical to the model method."""
    return model.training_objective(batch, generator=generator)
