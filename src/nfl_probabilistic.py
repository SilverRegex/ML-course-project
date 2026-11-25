"""Conditional distribution controls on the shared observation-only scaffold.

These are implemented hypotheses, not trained/calibrated forecasting results.
All means are analytic expectations in the existing source-normalized units.
Low-rank covariance and mixture assignments span one player's whole future;
players are conditionally independent in these likelihoods. See the control note.
"""

import math
from collections.abc import Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from nfl_exploration_common import (
    ObservedPlayEncoder, displacement_to_mean, observation_inputs, request_mask,
)


DISTRIBUTIONS = ('diagonal_gaussian', 'low_rank_gaussian', 'student_t', 'mixture')
DEFAULT_MIN_VARIANCE = 1e-3
LOG_TWO_PI = math.log(2 * math.pi)


def _positive(value, name):
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be finite and positive')


def _finite(value, name):
    if not value.is_floating_point() or not torch.isfinite(value).all():
        raise ValueError(f'{name} must be floating point and finite on valid coordinates')


def _inverse_softplus(value):
    # Stable both at tiny positive values and far above exp's overflow threshold.
    value = value.clamp_min(torch.finfo(value.dtype).tiny)
    return value + torch.log(-torch.expm1(-value))


def _layout(batch, active, horizon):
    present = ('forecast_horizon' in batch, 'requested_player_mask' in batch)
    if any(present) and not all(present):
        raise ValueError('Supply forecast_horizon and requested_player_mask together')
    if all(present):
        return request_mask(batch, horizon)
    return active[..., None].expand(*active.shape, horizon)


class ProbabilisticTrajectoryModel(nn.Module):
    """Shared encoder/decoder with four conditional distribution heads.

    Mean-head displacements are physical yards, centered/scaled exactly once.
    Variance parameters are in normalized coordinate units. ``raw_variance``
    always encodes the marginal variance as softplus(raw) + min_variance;
    structured likelihoods use the explicit distribution fields instead.
    Four-channel auxiliary outputs are untrained zero compatibility placeholders.
    Optional inference requests restrict returned coordinates; forward never
    accesses target/target_mask. Missing requests mean all active players/full H.
    ``encoder_kind='gru'`` preserves the compact scaffold. ``'champion'`` uses
    the shared source CNN/player Transformer without an extra attention block;
    paired champion runs explicitly set hidden_dim=256 and heads=8.
    """

    def __init__(self, hidden_dim=128, horizon=48, distribution='diagonal_gaussian',
                 *, rank=4, components=3, min_variance=DEFAULT_MIN_VARIANCE,
                 student_df_margin=0.01, heads=4, spatial=True, encoder_kind='gru'):
        super().__init__()
        if encoder_kind not in ('gru', 'champion'):
            raise ValueError("encoder_kind must be 'gru' or 'champion'")
        if distribution not in DISTRIBUTIONS:
            raise ValueError(f'Unknown distribution: {distribution!r}')
        if type(horizon) is not int or horizon < 1:
            raise ValueError('horizon must be a positive integer')
        if type(rank) is not int or not 1 <= rank <= 4:
            raise ValueError('rank must be an integer in 1..4')
        if type(components) is not int or components < 1:
            raise ValueError('components must be a positive integer')
        _positive(min_variance, 'min_variance')
        _positive(student_df_margin, 'student_df_margin')
        if 2.0 + student_df_margin == 2.0:
            raise ValueError('student_df_margin must give a representable gap above two')
        self.horizon, self.distribution = horizon, distribution
        self.rank, self.components = rank, components
        self.min_variance, self.student_df_margin = min_variance, student_df_margin
        self.encoder_kind = encoder_kind
        if encoder_kind == 'gru':
            self.encoder = ObservedPlayEncoder(hidden_dim, spatial=spatial, heads=heads)
        else:
            from nfl_champion_context import ChampionObservationEncoder
            self.encoder = ChampionObservationEncoder(hidden_dim, spatial=spatial, heads=heads)
        # Same physical future clock, decoder and base mean capacity in every family.
        self.decoder = nn.Sequential(nn.Linear(hidden_dim + 1, hidden_dim), nn.SiLU(),
                                     nn.Linear(hidden_dim, hidden_dim), nn.SiLU())
        self.mean_head = nn.Linear(hidden_dim, 2)
        if distribution in ('diagonal_gaussian', 'low_rank_gaussian'):
            self.raw_variance_head = nn.Linear(hidden_dim, 2)
        if distribution == 'low_rank_gaussian':
            self.factor_head = nn.Linear(hidden_dim, 2 * rank)
        elif distribution == 'student_t':
            self.raw_scale_squared_head = nn.Linear(hidden_dim, 2)
            self.df_head = nn.Linear(hidden_dim, 2)
        elif distribution == 'mixture':
            self.component_delta_head = nn.Linear(hidden_dim, 2 * components)
            self.component_raw_variance_head = nn.Linear(hidden_dim, 2 * components)
            self.component_logits_head = nn.Linear(hidden_dim, components)

    def parameter_counts(self):
        """Disjoint encoder/mean/distribution counts plus retained legacy totals.

        ``mean`` includes the decoder, base mean and mixture mean offsets.
        ``distribution`` includes variance/scale/factor/df/mixture-weight heads.
        Legacy ``distribution_heads`` also includes the mixture mean offsets.
        """
        encoder = sum(p.numel() for p in self.encoder.parameters())
        decoder = sum(p.numel() for p in self.decoder.parameters())
        base_mean = sum(p.numel() for p in self.mean_head.parameters())
        component_mean = (sum(p.numel() for p in self.component_delta_head.parameters())
                          if self.distribution == 'mixture' else 0)
        common = encoder + decoder + base_mean
        total = sum(p.numel() for p in self.parameters())
        return {'encoder': encoder, 'mean_decoder': decoder, 'base_mean_head': base_mean,
                'component_mean_head': component_mean,
                'mean': decoder + base_mean + component_mean,
                'distribution': total - common - component_mean,
                'common_encoder_decoder_mean': common, 'distribution_heads': total - common,
                'total': total}

    def forward(self, batch: Mapping[str, Tensor]):
        observations = observation_inputs(batch)
        encoded = self.encoder(observations)
        context = encoded['context']
        b, p, width = context.shape
        mask = _layout(observations, encoded['active'], self.horizon)
        clock = (torch.arange(1, self.horizon + 1, device=context.device,
                              dtype=context.dtype) / 10).view(1, 1, self.horizon, 1)
        decoded = self.decoder(torch.cat((context[:, :, None].expand(b, p, self.horizon, width),
                                         clock.expand(b, p, self.horizon, 1)), -1))
        physical_mean = self.mean_head(decoded)
        mean = displacement_to_mean(physical_mean, observations)
        fields = {}
        if self.distribution in ('diagonal_gaussian', 'low_rank_gaussian'):
            diagonal_raw = self.raw_variance_head(decoded)
            diagonal = F.softplus(diagonal_raw) + self.min_variance
            variance, raw_variance = diagonal, diagonal_raw
            if self.distribution == 'low_rank_gaussian':
                factor = self.factor_head(decoded).reshape(b, p, self.horizon, 2, self.rank)
                excess = F.softplus(diagonal_raw) + factor.square().sum(-1)
                variance = excess + self.min_variance
                raw_variance = _inverse_softplus(excess)
                fields['diagonal_raw_variance'] = diagonal_raw.masked_fill(~mask[..., None], 0)
                fields['covariance_factor'] = factor.masked_fill(~mask[..., None, None], 0).reshape(
                    b, p, 2 * self.horizon, self.rank)
        elif self.distribution == 'student_t':
            raw_scale = self.raw_scale_squared_head(decoded)
            scale_squared = F.softplus(raw_scale) + self.min_variance
            # Compute the strict >2 constraint in float64 even for float32 models.
            df = 2 + self.student_df_margin + F.softplus(self.df_head(decoded).double())
            variance = scale_squared.double() * (1 + 2 / (df - 2))
            excess = F.softplus(raw_scale).double() * (1 + 2 / (df - 2)) + (
                self.min_variance * 2 / (df - 2))
            raw_variance = _inverse_softplus(excess)
            fields['raw_scale_squared'] = raw_scale.masked_fill(~mask[..., None], 0)
            fields['degrees_of_freedom'] = df.masked_fill(~mask[..., None], 0)
            fields['scale_squared'] = scale_squared.masked_fill(~mask[..., None], 0)
        else:
            delta = self.component_delta_head(decoded).reshape(b, p, self.horizon, self.components, 2)
            component_mean = displacement_to_mean(physical_mean[..., None, :] + delta, observations)
            component_mean = component_mean.permute(0, 1, 3, 2, 4)
            component_raw = self.component_raw_variance_head(decoded).reshape(
                b, p, self.horizon, self.components, 2).permute(0, 1, 3, 2, 4)
            logits = self.component_logits_head(context)
            weights = logits.softmax(-1)
            mean = (weights[..., None, None] * component_mean).sum(2)
            component_variance = F.softplus(component_raw) + self.min_variance
            # Total variance = expected within-component variance + variance of means.
            variance = (weights[..., None, None] * (
                component_variance + (component_mean - mean[:, :, None]).square())).sum(2)
            excess = (weights[..., None, None] * (
                F.softplus(component_raw) + (component_mean - mean[:, :, None]).square())).sum(2)
            raw_variance = _inverse_softplus(excess)
            fields['component_mean'] = component_mean.masked_fill(~mask[:, :, None, :, None], 0)
            fields['component_raw_variance'] = component_raw.masked_fill(~mask[:, :, None, :, None], 0)
            fields['component_logits'] = logits.masked_fill(~mask.any(-1)[..., None], 0)
            fields['component_weights'] = weights.masked_fill(~mask.any(-1)[..., None], 0)

        fields.update(mean=mean.masked_fill(~mask[..., None], 0),
                      raw_variance=raw_variance.masked_fill(~mask[..., None], 0),
                      variance=variance.masked_fill(~mask[..., None], 0),
                      auxiliary_mean=mean.new_zeros(b, p, self.horizon, 4),
                      auxiliary_raw_variance=mean.new_zeros(b, p, self.horizon, 4),
                      forecast_mask=mask, distribution=self.distribution,
                      min_variance=self.min_variance, auxiliary_placeholders=True,
                      target_mean=observations['target_mean'].clone(),
                      target_std=observations['target_std'].clone(),
                      distribution_units='source_normalized_displacement',
                      covariance_scope='per_player_trajectory')
        return fields


def _coordinate_fixture(mean, target, coordinate_mask):
    if mean.ndim != 3 or target.shape != mean.shape:
        raise ValueError('Flattened mean and target must have identical [B,P,2H] shapes')
    if coordinate_mask.shape != mean.shape or coordinate_mask.dtype != torch.bool:
        raise ValueError('coordinate_mask must be boolean [B,P,2H]')
    if target.device != mean.device or coordinate_mask.device != mean.device:
        raise ValueError('Mean, target and coordinate mask must share a device')
    if not coordinate_mask.any():
        raise ValueError('No valid future coordinates')
    _finite(mean[coordinate_mask], 'mean')
    _finite(target[coordinate_mask], 'target')


def low_rank_gaussian_nll(mean, target, diagonal_variance, covariance_factor,
                          coordinate_mask, *, include_normalizing_constant=True):
    """Sum masked per-player joint NLLs, with covariance D + U U^T.

    Inputs are [B,P,2H] (time-major x,y), factors [B,P,2H,R], R<=4.
    Select coordinates BEFORE forming the capacitance matrix. This is a marginal
    density of the observed subvector, never conditioning on padded coordinates.
    The caller divides by the separate valid coordinate count, not player count.
    Float64 square-root Woodbury algebra avoids subtracting nearly equal large
    terms or losing the identity in I + U^T D^-1 U. Thin QR of [D^-1/2 U; I]
    supplies a rank-sized Cholesky factor without constructing a dense covariance.
    """
    _coordinate_fixture(mean, target, coordinate_mask)
    if diagonal_variance.shape != mean.shape or diagonal_variance.device != mean.device:
        raise ValueError('diagonal_variance must match mean shape/device')
    if (covariance_factor.shape[:-1] != mean.shape or covariance_factor.device != mean.device
            or not 1 <= covariance_factor.shape[-1] <= 4):
        raise ValueError('covariance_factor must be [B,P,2H,R], R in 1..4')
    _finite(diagonal_variance[coordinate_mask], 'diagonal_variance')
    _finite(covariance_factor[coordinate_mask], 'covariance_factor')
    if not (diagonal_variance[coordinate_mask] > 0).all():
        raise ValueError('Valid diagonal variances must be positive')
    totals = []
    rank = covariance_factor.shape[-1]
    for bi, pi in coordinate_mask.any(-1).nonzero().tolist():
        valid = coordinate_mask[bi, pi]
        error = target[bi, pi, valid].double() - mean[bi, pi, valid].double()
        diagonal = diagonal_variance[bi, pi, valid].double()
        factor = covariance_factor[bi, pi, valid].double()
        sqrt_diagonal = diagonal.sqrt()
        augmented_factor = torch.cat((factor / sqrt_diagonal[:, None],
                                      torch.eye(rank, dtype=torch.float64, device=mean.device)))
        q, triangular = torch.linalg.qr(augmented_factor, mode='reduced')
        # R^T R = I + U^T D^-1 U, including the identity when U has huge
        # collinear columns. Solve the equivalent augmented least-squares
        # problem through Q instead of forming a cancellation-prone RHS.
        rhs = q[:error.numel()].T @ (error / sqrt_diagonal)
        latent = torch.linalg.solve_triangular(triangular, rhs[:, None], upper=True).squeeze(-1)
        quadratic = ((error - factor @ latent).square() / diagonal).sum() + latent.square().sum()
        logdet = diagonal.log().sum() + 2 * triangular.diagonal().abs().log().sum()
        constant = error.numel() * LOG_TWO_PI if include_normalizing_constant else 0
        totals.append(0.5 * (quadratic + logdet + constant))
    return torch.stack(totals).sum()


def mixture_trajectory_nll(component_mean, target, component_variance, component_logits,
                           coordinate_mask, *, include_normalizing_constant=True):
    """Sum whole-player mixture NLLs; one component assignment spans 2H.

    Means/variances [B,P,K,2H], logits [B,P,K], target/mask [B,P,2H].
    Logsumexp is applied AFTER summing each component's valid coordinate density.
    Marginal per-coordinate mixtures would permit a different mode at every time.
    """
    if component_mean.ndim != 4 or component_mean.shape[2] < 1:
        raise ValueError('component_mean must be [B,P,K,2H], K>=1')
    _coordinate_fixture(component_mean[:, :, 0], target, coordinate_mask)
    if component_variance.shape != component_mean.shape or component_variance.device != target.device:
        raise ValueError('component_variance must match component means')
    if component_logits.shape != component_mean.shape[:3] or component_logits.device != target.device:
        raise ValueError('component_logits must be [B,P,K] on the target device')
    totals = []
    for bi, pi in coordinate_mask.any(-1).nonzero().tolist():
        valid = coordinate_mask[bi, pi]
        # Index rows first to preserve [K,N_valid] under advanced indexing.
        means = component_mean[bi, pi][:, valid].double()
        variances = component_variance[bi, pi][:, valid].double()
        logits = component_logits[bi, pi].double()
        _finite(means, 'component_mean')
        _finite(variances, 'component_variance')
        _finite(logits, 'component_logits')
        if not (variances > 0).all():
            raise ValueError('Valid component variances must be positive')
        error = target[bi, pi, valid].double()[None] - means
        joint_log_prob = -0.5 * (variances.log() + error.square() / variances).sum(-1)
        if include_normalizing_constant:
            joint_log_prob = joint_log_prob - 0.5 * error.shape[-1] * LOG_TWO_PI
        totals.append(-torch.logsumexp(logits.log_softmax(-1) + joint_log_prob, dim=-1))
    return torch.stack(totals).sum()


def _student_coordinate_nll(mean, target, scale_squared, df):
    _finite(scale_squared, 'Student t scale_squared')
    _finite(df, 'Student t degrees_of_freedom')
    if not (scale_squared > 0).all() or not (df > 2).all():
        raise ValueError('Student t requires positive scale_squared and df strictly above two')
    absolute_error = (target - mean).abs()
    # log1p(error^2 / (df*scale^2)) without squaring extreme heavy-tail residuals.
    # Replace exact zeros BEFORE log so their derivatives remain finite and zero.
    log_error = absolute_error.masked_fill(absolute_error == 0, 1).log()
    log_ratio = 2 * log_error - df.log() - scale_squared.log()
    tail = F.softplus(log_ratio).masked_fill(absolute_error == 0, 0)
    # Gamma subtraction loses precision for huge df. The asymptotic ratio has
    # error O(df^-3); use it only above one million degrees of freedom.
    gamma_ratio = torch.where(df >= 1e6, -0.5 * (df / 2).log() + 1 / (4 * df),
                              torch.lgamma(df / 2) - torch.lgamma((df + 1) / 2))
    return gamma_ratio + 0.5 * (df.log() + math.log(math.pi) + scale_squared.log()) + (
        0.5 * (df + 1) * tail)


def probabilistic_objective(output, batch, *, mean_mse_weight=0.0,
                            likelihood_space='normalized', mean_mse_space='normalized',
                            include_normalizing_constant=True, min_variance=None):
    """Named scalar likelihood and optional matched point-MSE objective.

    Default: full normalized likelihood only, explicit zero mean_mse/term/weight.
    Physical NLL = normalized NLL + average(log(source_std)) over valid
    coordinates, recorded even when optimizing normalized NLL. These differ by
    a fixed Jacobian, with identical parameter gradients. Target centers/scales
    are fixed metadata and never estimated here. Set include_normalizing_constant
    False ONLY for Gaussian-family parity with nfl_losses.trajectory_loss gnll.
    No auxiliary loss, time weighting, Huber or mode-selection objective is used.
    Arithmetic uses float64; all padded values are selected out before transforms.
    """
    if not math.isfinite(mean_mse_weight) or mean_mse_weight < 0:
        raise ValueError('mean_mse_weight must be finite and nonnegative')
    if likelihood_space not in ('normalized', 'physical') or mean_mse_space not in ('normalized', 'physical'):
        raise ValueError('Likelihood and MSE spaces must be normalized or physical')
    distribution = output['distribution']
    if distribution not in DISTRIBUTIONS:
        raise ValueError('Unknown output distribution')
    if distribution == 'student_t' and not include_normalizing_constant:
        raise ValueError('Student t requires its df-dependent normalizing constant')
    floor = output['min_variance'] if min_variance is None else min_variance
    _positive(floor, 'min_variance')
    if floor != output['min_variance']:
        raise ValueError('Objective variance floor must match the model output')
    mean, target, mask = output['mean'], batch['target'], batch['target_mask']
    if mean.ndim != 4 or mean.shape[-1] != 2 or target.shape != mean.shape:
        raise ValueError('mean and target must be identical [B,P,H,2] shapes')
    if mask.shape != mean.shape[:-1] or mask.dtype != torch.bool:
        raise ValueError('target_mask must be bool [B,P,H]')
    if mean.device != target.device or mask.device != mean.device:
        raise ValueError('Mean, target and mask must share a device')
    active = batch['player_mask'] & batch['history_mask'].any(1, keepdim=True)
    expected = _layout(batch, active, mean.shape[2])
    if not torch.equal(mask, expected) or not torch.equal(mask, output['forecast_mask']):
        raise ValueError('target_mask must exactly match the observation-derived inference request layout')
    if not mask.any():
        raise ValueError('No valid future coordinates')
    center, std = batch['target_mean'], batch['target_std']
    for name, value in (('target_mean', center), ('target_std', std)):
        if value.shape != (2,) or value.device != mean.device or value.requires_grad:
            raise ValueError(f'{name} must be fixed [2] metadata on the prediction device')
        _finite(value, name)
        if not torch.equal(output[name], value):
            raise ValueError(f'{name} changed between forward and objective')
    if not (std > 0).all():
        raise ValueError('Target standard deviations must be positive')
    selected_mean, selected_target = mean[mask].double(), target[mask].double()
    _finite(selected_mean, 'mean')
    _finite(selected_target, 'target')

    def selected(name, shape=mean.shape, selection=mask):
        value = output[name]
        if value.shape != shape or value.device != mean.device:
            raise ValueError(f'{name} has wrong shape/device')
        value = value[selection].double()
        _finite(value, name)
        return value

    coordinates = mask[..., None].expand_as(mean).reshape(*mean.shape[:2], -1)
    if distribution == 'diagonal_gaussian':
        variance = F.softplus(selected('raw_variance')) + floor
        terms = 0.5 * (variance.log() + (selected_target - selected_mean).square() / variance)
        if include_normalizing_constant:
            terms = terms + 0.5 * LOG_TWO_PI
        nll_sum = terms.sum()
    elif distribution == 'low_rank_gaussian':
        # Select BEFORE softplus: NaN padding in raw parameters has zero gradient.
        raw = selected('diagonal_raw_variance')
        diagonal = mean.new_zeros(mean.shape, dtype=torch.float64).masked_scatter(
            mask[..., None].expand_as(mean), (F.softplus(raw) + floor).reshape(-1))
        nll_sum = low_rank_gaussian_nll(mean.flatten(2), target.flatten(2), diagonal.flatten(2),
                                       output['covariance_factor'], coordinates,
                                       include_normalizing_constant=include_normalizing_constant)
    elif distribution == 'student_t':
        scale_squared = F.softplus(selected('raw_scale_squared')) + floor
        df = selected('degrees_of_freedom')
        nll_sum = _student_coordinate_nll(selected_mean, selected_target, scale_squared, df).sum()
    else:
        component_mean, component_raw = output['component_mean'], output['component_raw_variance']
        shape = (*mean.shape[:2], output['component_logits'].shape[-1], *mean.shape[2:])
        if component_mean.shape != shape or component_raw.shape != shape:
            raise ValueError('Mixture components must have shape [B,P,K,H,2]')
        if component_mean.device != mean.device or component_raw.device != mean.device:
            raise ValueError('Mixture components must share the prediction device')
        component_mask = mask[:, :, None, :, None].expand_as(component_raw)
        raw = component_raw[component_mask].double()
        _finite(raw, 'component_raw_variance')
        variance = torch.zeros_like(component_raw, dtype=torch.float64).masked_scatter(
            component_mask, F.softplus(raw) + floor)
        nll_sum = mixture_trajectory_nll(component_mean.flatten(3), target.flatten(2),
                                        variance.flatten(3), output['component_logits'], coordinates,
                                        include_normalizing_constant=include_normalizing_constant)

    count = selected_target.new_tensor(selected_target.numel())
    normalized_nll = nll_sum / count
    log_jacobian = std.double().log().mean()
    physical_nll = normalized_nll + log_jacobian
    likelihood_nll = normalized_nll if likelihood_space == 'normalized' else physical_nll
    mse = likelihood_nll.new_zeros(())
    if mean_mse_weight:
        error = selected_mean - selected_target
        if mean_mse_space == 'physical':
            error = error * std.double()
        mse = error.square().sum() / count
    mse_term = mean_mse_weight * mse
    result = {'loss': likelihood_nll + mse_term, 'likelihood_nll': likelihood_nll,
              'normalized_nll': normalized_nll, 'physical_nll': physical_nll,
              'log_jacobian': log_jacobian, 'mean_mse': mse, 'mean_mse_term': mse_term,
              'mean_mse_weight': count.new_tensor(mean_mse_weight),
              'valid_coordinate_count': count,
              'valid_player_trajectory_count': count.new_tensor(mask.any(-1).sum().item()),
              'includes_normalizing_constant': count.new_tensor(float(include_normalizing_constant))}
    if any(not torch.isfinite(value) for value in result.values()):
        raise ValueError('Nonfinite probabilistic objective; inspect valid inputs/parameters')
    return result
