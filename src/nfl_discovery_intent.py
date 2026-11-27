"""Scene-conditioned route alternatives with explicit conditional-mean risk.

Direction 13 only. A single latent intent is shared by all observed players in a
play. Its prior and route conditioning use the Champion observation encoder and
masked scene pooling; this is not an independent per-player mixture head.
Conditional coordinates have diagonal Gaussian variance, but marginal players
are coupled by the shared scene latent. No intent labels, identifiability,
calibration, diversity guarantee, or accuracy improvement are asserted.

Trainer dispatch: construct DiscoveryIntentModel(direction='scene_intents'),
call model.training_objective(batch, generator=cpu_generator)['loss']; evaluate
model(observation_inputs(batch))['mean']. Do not apply a second external loss.
Default loss = physical coordinate MSE + 0.1 * joint scene NLL / valid coordinate
count (both reduced globally, no temporal weighting). Auxiliary compatibility
heads are untrained zeros, coefficient zero. No sampling or sampler state.

Small preflight config: hidden_dim=16, horizon=4, heads=4,
feature_multiplier=2, layers=1, dropout=0., intents=3. CUDA is not tested here.
"""

import math
from collections.abc import Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from nfl_champion_context import ChampionObservationEncoder
from nfl_exploration_common import displacement_to_mean, observation_inputs, request_mask


DIRECTIONS = ('scene_intents',)


def _nonnegative(value, name, *, positive=False):
    if (isinstance(value, bool) or not isinstance(value, (float, int))
            or not math.isfinite(value) or value < 0 or positive and value == 0):
        raise ValueError(f'{name} must be a finite {"positive" if positive else "nonnegative"} number')


class DiscoveryIntentModel(nn.Module):
    """Strong encoder, scene latent routes, deterministic weighted-mean output.

    ``mean[B,P,H,2]`` and ``component_mean[B,P,K,H,2]`` use source-normalized
    displacement. ``scene_weights[B,K]`` apply once per entire scene, independent
    of future labels. Variances are actual marginal/component variances in the
    same normalized units; ``softplus(raw_variance)+min_variance == variance``
    on requested coordinates. ``physical_variance_floor`` is in yards squared;
    the compatibility ``min_variance`` is zero, since physical scale floors
    become coordinate-specific after normalization.

    Each route is t * decoded velocity, t=frame*0.1 seconds, hence zero at the
    observation origin. Optional forecast_shift is integer frames until pass,
    a conditioning variable only; it is never added to t. Conditional intent
    and coordinate variances are not identifiable behavior/measurement noise.
    All components may collapse; scene_entropy and intent_spread report that
    possibility without forcing arbitrary diversity. Source BatchNorm retains
    its original finite-padding dependence during training.
    """

    def __init__(self, hidden_dim=256, horizon=48, direction='scene_intents', *,
                 intents=4, heads=8, feature_multiplier=64, layers=3, dropout=0.05,
                 physical_variance_floor=0.01, mean_mse_weight=1.0,
                 scene_nll_weight=0.1):
        super().__init__()
        if direction not in DIRECTIONS:
            raise ValueError('Only scene_intents is implemented; mean_scale_separation is deferred')
        if type(horizon) is not int or not 1 <= horizon <= 256:
            raise ValueError('horizon must be an integer in 1..256')
        if type(intents) is not int or not 2 <= intents <= 16:
            raise ValueError('intents must be an integer in 2..16')
        _nonnegative(physical_variance_floor, 'physical_variance_floor', positive=True)
        _nonnegative(mean_mse_weight, 'mean_mse_weight', positive=True)
        _nonnegative(scene_nll_weight, 'scene_nll_weight')
        self.horizon, self.direction, self.intents = horizon, direction, intents
        self.physical_variance_floor = physical_variance_floor
        self.mean_mse_weight, self.scene_nll_weight = mean_mse_weight, scene_nll_weight
        self.encoder = ChampionObservationEncoder(
            hidden_dim, heads=heads, feature_multiplier=feature_multiplier,
            layers=layers, dropout=dropout)
        self.intent_embedding = nn.Parameter(torch.randn(intents, hidden_dim) / math.sqrt(hidden_dim))
        self.scene_conditioner = nn.Sequential(nn.Linear(2 * hidden_dim + 1, hidden_dim),
                                              nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
        self.scene_logits = nn.Sequential(nn.Linear(hidden_dim + 1, hidden_dim), nn.SiLU(),
                                          nn.Linear(hidden_dim, intents))
        self.route_decoder = nn.Sequential(nn.Linear(2 * hidden_dim + 2, hidden_dim),
                                           nn.SiLU(), nn.Linear(hidden_dim, hidden_dim), nn.SiLU())
        self.route_velocity = nn.Linear(hidden_dim, 2)
        self.route_raw_variance = nn.Linear(hidden_dim, 2)

    def forward(self, batch: Mapping[str, Tensor]):
        obs = observation_inputs(batch)
        encoded = self.encoder(obs)
        context, active = encoded['context'], encoded['active']
        b, p, width = context.shape
        mask = request_mask(obs, self.horizon)
        shift = obs.get('forecast_shift')
        if shift is None:
            shift_seconds = context.new_zeros(b, 1)
        else:
            if (shift.shape != (b,) or shift.device != context.device
                    or shift.dtype not in (torch.int32, torch.int64) or (shift < 0).any()):
                raise ValueError('forecast_shift must be nonnegative integer frames [B] on input device')
            shift_seconds = shift.to(context.dtype)[:, None] * 0.1
        scene = context.sum(1) / active.sum(1, keepdim=True).clamp_min(1)
        logits = self.scene_logits(torch.cat((scene, shift_seconds), -1))
        weights = logits.float().softmax(-1)
        intent_context = self.scene_conditioner(torch.cat((
            scene[:, None].expand(b, self.intents, width),
            self.intent_embedding[None].expand(b, self.intents, width),
            shift_seconds[:, None].expand(b, self.intents, 1)), -1))
        clock = (torch.arange(1, self.horizon + 1, device=context.device,
                              dtype=context.dtype) * 0.1)
        shape = (b, p, self.intents, self.horizon)
        decoded = self.route_decoder(torch.cat((
            context[:, :, None, None].expand(*shape, width),
            intent_context[:, None, :, None].expand(*shape, width),
            clock.view(1, 1, 1, -1, 1).expand(*shape, 1),
            shift_seconds[:, None, None, None].expand(*shape, 1)), -1))
        displacement = self.route_velocity(decoded).float() * clock.float()[None, None, None, :, None]
        component_mean = displacement_to_mean(displacement, obs)
        component_variance = (F.softplus(self.route_raw_variance(decoded).float())
                              + self.physical_variance_floor) / obs['target_std'].float().square()
        mean = (weights[:, None, :, None, None] * component_mean).sum(2)
        variance = (weights[:, None, :, None, None] * (
            component_variance + (component_mean - mean[:, :, None]).square())).sum(2)
        # Stable inverse softplus; no exponentiation of potentially large v.
        raw_variance = variance + torch.log(-torch.expm1(-variance))
        component_mask = mask[:, :, None, :, None]
        return dict(
            mean=mean.masked_fill(~mask[..., None], 0),
            variance=variance.masked_fill(~mask[..., None], 0),
            raw_variance=raw_variance.masked_fill(~mask[..., None], 0),
            component_mean=component_mean.masked_fill(~component_mask, 0),
            component_variance=component_variance.masked_fill(~component_mask, 0),
            scene_logits=logits, scene_weights=weights, forecast_mask=mask,
            auxiliary_mean=mean.new_zeros(b, p, self.horizon, 4),
            auxiliary_raw_variance=mean.new_zeros(b, p, self.horizon, 4),
            auxiliary_placeholders=True, min_variance=0.0,
            distribution='scene_intents', covariance_scope='joint_scene_latent',
            distribution_units='source_normalized_displacement')

    def training_objective(self, batch, generator=None):
        """Physical mean risk plus joint scene mixture NLL, no oracle readout.

        A component log density sums exactly requested coordinates across all
        players/times before logsumexp over shared scene intents. The summed
        scene NLL divides by total valid scalar coordinates. Mean MSE has the
        same global denominator in yards squared, with no variance attenuation.
        generator is accepted for dispatch compatibility and never consumed.
        With scene_nll_weight=0, likelihood gradients are disabled completely.
        Returned scalars include unweighted losses, every coefficient, count,
        scene entropy and physical intent spread. No auxiliary labels are read.
        """
        output = self(batch)
        mask, target = batch['target_mask'], batch['target']
        mean = output['mean']
        if (mask.dtype != torch.bool or mask.shape != mean.shape[:-1]
                or mask.device != mean.device or not torch.equal(mask, output['forecast_mask'])):
            raise ValueError('target_mask must exactly match inference requests')
        if (target.shape != mean.shape or target.device != mean.device
                or not target.is_floating_point()):
            raise ValueError('target must be floating [B,P,H,2] on prediction device')
        selected = target[mask].float()
        if not torch.isfinite(selected).all():
            raise ValueError('Nonfinite requested target')
        std = batch['target_std'].float()
        count = mean.new_tensor(selected.numel())
        mean_mse = ((mean[mask].float() - selected) * std).square().sum() / count
        nll = mean_mse.new_zeros(())
        if self.scene_nll_weight:
            # Select before arithmetic: missing futures can contain NaN/Inf.
            component_mean = output['component_mean'].permute(0, 1, 3, 2, 4)[mask].float()
            component_variance = output['component_variance'].permute(0, 1, 3, 2, 4)[mask].float()
            error = (component_mean - selected[:, None]) * std
            physical_variance = component_variance * std.square()
            terms = 0.5 * (math.log(2 * math.pi) + physical_variance.log()
                           + error.square() / physical_variance)
            # Bounded vectorized scatter, one scene prior per play.
            indices = mask.nonzero(as_tuple=False)[:, 0]
            scene_cost = terms.new_zeros(mean.shape[0], self.intents).index_add(
                0, indices, terms.sum(-1))
            nll = -torch.logsumexp(output['scene_logits'].float().log_softmax(-1)
                                  - scene_cost, -1).sum() / count
        weights = output['scene_weights']
        entropy = -(weights * output['scene_logits'].float().log_softmax(-1)).sum(-1).mean()
        deviations = (output['component_mean'] - mean[:, :, None]) * std
        spread = (weights[:, None, :, None, None] * deviations.square()).sum(2)[mask].mean()
        loss = self.mean_mse_weight * mean_mse + self.scene_nll_weight * nll
        result = dict(loss=loss, mean_mse=mean_mse, scene_nll=nll,
                      mean_mse_weight=loss.new_tensor(self.mean_mse_weight),
                      scene_nll_weight=loss.new_tensor(self.scene_nll_weight),
                      auxiliary_weight=loss.new_zeros(()), valid_coordinate_count=count,
                      scene_entropy=entropy.detach(), intent_spread=spread.detach())
        if any(value.ndim or not torch.isfinite(value) for value in result.values()):
            raise FloatingPointError('Nonfinite scene intent objective')
        return result
