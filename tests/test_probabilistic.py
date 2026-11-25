"""Bounded CPU implementation checks, never forecasting/calibration evidence."""

import math
import hashlib
import json
import os
import pickle
from copy import deepcopy
from pathlib import Path

import pytest
import torch
from torch.distributions import MultivariateNormal, Normal, StudentT
from torch.nn import functional as F

from nfl_losses import trajectory_loss
from nfl_probabilistic import (
    DISTRIBUTIONS, ProbabilisticTrajectoryModel, _inverse_softplus,
    low_rank_gaussian_nll, mixture_trajectory_nll, probabilistic_objective,
)


@pytest.fixture(scope='module', autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def cpu_rng():
    state = torch.random.get_rng_state()
    torch.random.default_generator.manual_seed(731)
    yield
    torch.random.set_rng_state(state)


def observations(b=2, p=3, horizon=4):
    generator = torch.Generator(device='cpu').manual_seed(912)
    def normal(*shape):
        return torch.randn(*shape, generator=generator)
    return {'dynamic': normal(b, p, 20, 10), 'static': normal(b, p, 12),
            'player_mask': torch.ones(b, p, dtype=torch.bool),
            'history_mask': torch.tensor([[False] * 3 + [True] * 17] * b),
            'positions': normal(b, p, 20, 2), 'velocities': normal(b, p, 20, 2),
            'orientation': normal(b, p, 20, 2), 'raw_motion': normal(b, p, 20, 6),
            'ball': normal(b, 2), 'target_mean': torch.tensor([2.5, -1.25]),
            'target_std': torch.tensor([4., 2.]),
            'requested_player_mask': torch.ones(b, p, dtype=torch.bool),
            'forecast_horizon': torch.full((b,), horizon, dtype=torch.int64)}


def small_model(distribution, horizon=4):
    return ProbabilisticTrajectoryModel(hidden_dim=8, horizon=horizon, heads=2,
                                       distribution=distribution, rank=2, components=2)


def objective_fixture(distribution='diagonal_gaussian', dtype=torch.float64):
    batch = observations(b=1, p=2, horizon=3)
    batch['forecast_horizon'][0] = 2
    batch['requested_player_mask'][0, 1] = False
    batch['target_mean'] = batch['target_mean'].to(dtype)
    batch['target_std'] = batch['target_std'].to(dtype)
    mask = torch.tensor([[[True, True, False], [False, False, False]]])
    mean = torch.tensor([[[[.2, -.4], [.6, .7], [9., 7.]],
                          [[9., 9.], [8., 8.], [7., 7.]]]], dtype=dtype)
    target = torch.tensor([[[[.5, -.8], [.1, 1.2], [4., 8.]],
                            [[8., 9.], [7., 8.], [9., 7.]]]], dtype=dtype)
    raw = torch.linspace(-1., 1., mean.numel(), dtype=dtype).reshape_as(mean)
    output = {'distribution': distribution, 'min_variance': 1e-3,
              'mean': mean, 'raw_variance': raw, 'forecast_mask': mask,
              'target_mean': batch['target_mean'], 'target_std': batch['target_std']}
    if distribution == 'low_rank_gaussian':
        output['diagonal_raw_variance'] = raw.clone()
        output['covariance_factor'] = torch.linspace(-.2, .3, 24, dtype=dtype).reshape(1, 2, 6, 2)
    elif distribution == 'student_t':
        output['raw_scale_squared'] = raw.clone()
        output['degrees_of_freedom'] = torch.full_like(mean, 4.5)
    elif distribution == 'mixture':
        output['component_mean'] = torch.stack((mean - .4, mean + .9), 2)
        output['component_raw_variance'] = torch.stack((raw - .2, raw + .5), 2)
        output['component_logits'] = torch.tensor([[[.2, -.7], [.4, .8]]], dtype=dtype)
        # This independently establishes the analytic evaluation expectation.
        weights = output['component_logits'].softmax(-1)
        output['mean'] = (weights[..., None, None] * output['component_mean']).sum(2)
    batch.update(target=target, target_mask=mask)
    return output, batch


def compare_outputs(left, right):
    assert left.keys() == right.keys()
    for name, value in left.items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(value, right[name], rtol=2e-5, atol=2e-6)
        else:
            assert value == right[name]


@pytest.mark.parametrize('distribution', DISTRIBUTIONS)
def test_default_encoder_is_explicit_gru_with_identical_initialization_and_outputs(distribution):
    model = small_model(distribution).eval()
    torch.random.default_generator.manual_seed(731)
    explicit = ProbabilisticTrajectoryModel(hidden_dim=8, horizon=4, heads=2,
                                            distribution=distribution, rank=2, components=2,
                                            encoder_kind='gru').eval()
    assert model.encoder_kind == explicit.encoder_kind == 'gru'
    assert model.state_dict().keys() == explicit.state_dict().keys()
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, explicit.state_dict()[name], rtol=0, atol=0)
    compare_outputs(model(observations(b=1)), explicit(observations(b=1)))


@pytest.mark.parametrize('encoder_kind', ['gru', 'champion'])
def test_copied_common_encoder_and_mean_parameters_match_across_distribution_heads(encoder_kind):
    dimensions = {'hidden_dim': 256, 'heads': 8} if encoder_kind == 'champion' else {'hidden_dim': 8, 'heads': 2}
    model_kwargs = dict(dimensions, horizon=3, encoder_kind=encoder_kind, rank=2, components=2)
    reference = ProbabilisticTrajectoryModel(distribution='diagonal_gaussian', **model_kwargs).eval()
    batch = observations(b=1, p=3, horizon=3)
    batch['requested_player_mask'][0, 1] = False
    batch['forecast_horizon'][0] = 2
    with torch.no_grad():
        expected = reference(batch)
    for distribution in DISTRIBUTIONS:
        model = ProbabilisticTrajectoryModel(distribution=distribution, **model_kwargs).eval()
        for name in ('encoder', 'decoder', 'mean_head'):
            getattr(model, name).load_state_dict(getattr(reference, name).state_dict(), strict=True)
        with torch.no_grad():
            if distribution == 'mixture':
                model.component_delta_head.weight.zero_()
                model.component_delta_head.bias.copy_(torch.tensor([-4., -2., 8., 6.]))
                model.component_logits_head.weight.zero_()
                model.component_logits_head.bias.copy_(torch.tensor([math.log(.25), math.log(.75)]))
            output = model(batch)
        if distribution == 'mixture':
            # Only the explicit component-mean addition changes the expectation.
            addition = (torch.tensor([5., 4.]) / batch['target_std']).expand_as(expected['mean'])
            addition = addition.masked_fill(~expected['forecast_mask'][..., None], 0)
            torch.testing.assert_close(output['mean'], expected['mean'] + addition)
            with torch.no_grad():
                model.component_delta_head.bias.zero_()
                zero_addition = model(batch)
            torch.testing.assert_close(zero_addition['mean'], expected['mean'])
        else:
            torch.testing.assert_close(output['mean'], expected['mean'], rtol=0, atol=0)
        assert torch.equal(output['forecast_mask'], expected['forecast_mask'])
        counts = model.parameter_counts()
        assert counts['encoder'] + counts['mean'] + counts['distribution'] == counts['total']
        assert counts['encoder'] == reference.parameter_counts()['encoder']
        assert counts['mean_decoder'] == reference.parameter_counts()['mean_decoder']
        assert counts['base_mean_head'] == reference.parameter_counts()['base_mean_head']
        assert counts['component_mean_head'] > 0 if distribution == 'mixture' else counts['component_mean_head'] == 0


@pytest.mark.parametrize('distribution', DISTRIBUTIONS)
def test_champion_encoder_keeps_source_modules_and_forward_reads_no_labels(distribution):
    from nfl_champion_context import ChampionObservationEncoder

    model = ProbabilisticTrajectoryModel(hidden_dim=256, heads=8, horizon=2,
                                         distribution=distribution, encoder_kind='champion').eval()
    assert isinstance(model.encoder, ChampionObservationEncoder)
    assert set(dict(model.encoder.named_children())) == {'sequence_stem', 'feature_stem', 'merge_layer', 'encoder'}
    assert len(model.encoder.encoder.layers) == 3
    assert model.encoder.sequence_stem.stem.out_channels == 640
    assert not any(isinstance(module, torch.nn.MultiheadAttention) for module in model.decoder.modules())
    batch = observations(b=1, p=2, horizon=2)
    class GuardedBatch(dict):
        def __getitem__(self, key):
            if key in ('target', 'target_mask', 'auxiliary_target', 'auxiliary_mask'):
                raise AssertionError(f'Forward read future field {key}')
            return super().__getitem__(key)
    with torch.no_grad():
        clean = model(batch)
        guarded = model(GuardedBatch(batch, target=object(), target_mask=object(), auxiliary_target=object()))
    compare_outputs(clean, guarded)
    assert clean['mean'].shape == (1, 2, 2, 2)
    assert clean['mean'].device.type == 'cpu'
    assert (clean['variance'] > 0).all()


@pytest.mark.parametrize('distribution', DISTRIBUTIONS)
def test_champion_distribution_tiny_cpu_optimizer_step(distribution):
    batch = observations(b=1, p=2, horizon=2)
    model = ProbabilisticTrajectoryModel(hidden_dim=256, heads=8, horizon=2,
                                         distribution=distribution, encoder_kind='champion').train()
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-4)
    output = model(batch)
    batch.update(target=torch.full_like(output['mean'], .35), target_mask=output['forecast_mask'])
    loss = probabilistic_objective(output, batch)['loss']
    loss.backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
               for parameter in model.parameters())
    before = model.mean_head.weight.detach().clone()
    optimizer.step()  # Exactly one synthetic step per family at B=1,P=2,H=2.
    assert not torch.equal(before, model.mean_head.weight)
    assert all(torch.isfinite(parameter).all() for parameter in model.parameters())


@pytest.mark.parametrize('rank', [1, 2, 4])
@pytest.mark.parametrize('selection', [[True, False, True, True, False, True],
                                     [False, True, False, False, False, False]])
def test_low_rank_masked_marginal_matches_dense_distribution_and_gradients(rank, selection):
    generator = torch.Generator(device='cpu').manual_seed(30)
    mean = torch.randn(1, 2, 6, generator=generator, dtype=torch.float64, requires_grad=True)
    target = torch.randn(1, 2, 6, generator=generator, dtype=torch.float64, requires_grad=True)
    diagonal = (torch.rand(1, 2, 6, generator=generator, dtype=torch.float64) + .3).requires_grad_()
    factor = torch.randn(1, 2, 6, rank, generator=generator, dtype=torch.float64, requires_grad=True)
    mask = torch.tensor([[selection, [False] * 6]])
    valid = mask[0, 0]
    covariance = torch.diag(diagonal[0, 0]) + factor[0, 0] @ factor[0, 0].T
    expected = -MultivariateNormal(mean[0, 0, valid], covariance[valid][:, valid]).log_prob(target[0, 0, valid])
    actual = low_rank_gaussian_nll(mean, target, diagonal, factor, mask)
    torch.testing.assert_close(actual, expected, rtol=2e-12, atol=2e-12)
    actual_grads = torch.autograd.grad(actual, (mean, target, diagonal, factor), retain_graph=True)
    expected_grads = torch.autograd.grad(expected, (mean, target, diagonal, factor))
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=2e-10, atol=2e-11)
        assert torch.count_nonzero(actual_grad[~mask]) == 0


def test_low_rank_masking_uses_marginal_not_full_dimension_or_conditional_covariance():
    mean = torch.zeros(1, 1, 4, dtype=torch.float64)
    target = torch.tensor([[[1., 1000., -.5, -1000.]]], dtype=torch.float64)
    diagonal = torch.tensor([[[.4, .7, .6, .9]]], dtype=torch.float64)
    factor = torch.tensor([[[[1.], [7.], [-.8], [6.]]]], dtype=torch.float64)
    mask = torch.tensor([[[True, False, True, False]]])
    actual = low_rank_gaussian_nll(mean, target, diagonal, factor, mask)
    covariance = torch.diag(diagonal[0, 0]) + factor[0, 0] @ factor[0, 0].T
    ids = torch.tensor([0, 2])
    skipped = torch.tensor([1, 3])
    marginal = covariance[ids][:, ids]
    conditional = marginal - covariance[ids][:, skipped] @ torch.linalg.solve(
        covariance[skipped][:, skipped], covariance[skipped][:, ids])
    expected = -MultivariateNormal(mean[0, 0, ids], marginal).log_prob(target[0, 0, ids])
    wrong = -MultivariateNormal(mean[0, 0, ids], conditional).log_prob(target[0, 0, ids])
    torch.testing.assert_close(actual, expected)
    assert abs(actual.item() - wrong.item()) > .1
    changed = factor.clone()
    changed[~mask] = float('nan')
    target[~mask] = float('inf')
    torch.testing.assert_close(low_rank_gaussian_nll(mean, target, diagonal, changed, mask), actual)


def test_low_rank_woodbury_residual_form_stable_under_large_correlations():
    factor = torch.full((1, 1, 4, 1), 1e8, dtype=torch.float64, requires_grad=True)
    mean = torch.zeros(1, 1, 4, dtype=torch.float64, requires_grad=True)
    target = torch.full_like(mean, 1e8)
    diagonal = torch.ones_like(mean)
    actual = low_rank_gaussian_nll(mean, target, diagonal, factor, torch.ones_like(mean, dtype=torch.bool))
    # Four-dimensional compound symmetry: eigenvalues 1+4u²,1,1,1.
    expected = .5 * (math.log1p(4e16) + 4e16 / (1 + 4e16) + 4 * math.log(2 * math.pi))
    assert actual.item() == pytest.approx(expected, rel=1e-13)
    actual.backward()
    assert torch.isfinite(factor.grad).all() and torch.isfinite(mean.grad).all()


@pytest.mark.parametrize('rank', [2, 4])
def test_low_rank_collinear_large_factors_preserve_identity_and_analytic_gradient(rank):
    magnitude = torch.tensor(1e8, dtype=torch.float64, requires_grad=True)
    factor = magnitude.expand(1, 1, 4, rank)
    mean = torch.zeros(1, 1, 4, dtype=torch.float64, requires_grad=True)
    target = torch.full_like(mean, 1e8)
    actual = low_rank_gaussian_nll(mean, target, torch.ones_like(mean), factor,
                                   torch.ones_like(mean, dtype=torch.bool))
    # Compound symmetry: covariance I + rank*u^2*11^T has one eigenvalue
    # 1+4*rank*u^2 and three unit eigenvalues, even with redundant columns.
    eigenvalue = 1 + 4 * rank * magnitude.square()
    expected = .5 * (eigenvalue.log() + 4e16 / eigenvalue + 4 * math.log(2 * math.pi))
    torch.testing.assert_close(actual, expected, rtol=2e-12, atol=2e-12)
    actual_gradient, = torch.autograd.grad(actual, magnitude, retain_graph=True)
    expected_gradient, = torch.autograd.grad(expected, magnitude)
    torch.testing.assert_close(actual_gradient, expected_gradient, rtol=2e-6, atol=1e-14)
    mean_gradient, = torch.autograd.grad(actual, mean)
    assert torch.isfinite(mean_gradient).all()


def test_mixture_joint_likelihood_matches_analytic_fixture_not_framewise_modes():
    means = torch.tensor([[[[-2., 0., -2., 0.], [2., 0., 2., 0.]]]], dtype=torch.float64, requires_grad=True)
    variances = torch.full_like(means, .5, requires_grad=True)
    logits = torch.tensor([[[math.log(.25), math.log(.75)]]], dtype=torch.float64, requires_grad=True)
    target = torch.tensor([[[-2., 0., 2., 0.]]], dtype=torch.float64)
    mask = torch.ones_like(target, dtype=torch.bool)
    actual = mixture_trajectory_nll(means, target, variances, logits, mask)
    # Either entire-trajectory mode has one coordinate residual of four.
    expected = 2 * math.log(2 * math.pi * .5) + 16
    assert actual.item() == pytest.approx(expected, rel=1e-13)
    frame_log_density = Normal(means, variances.sqrt()).log_prob(target[:, :, None]).reshape(1, 1, 2, 2, 2).sum(-1)
    independent = -torch.logsumexp(logits.log_softmax(-1)[..., None] + frame_log_density, 2).sum()
    assert actual.item() > independent.item() + 10
    actual.backward()
    assert all(torch.isfinite(value.grad).all() for value in (means, variances, logits))


def test_mixture_masked_distribution_and_extreme_logits_match_dense_reference():
    means = torch.tensor([[[[.2, 7., -.1, 8.], [1., 9., .4, 5.]]]], dtype=torch.float64)
    variance = torch.tensor([[[[.4, 2., .7, 1.], [.8, 1., .5, 3.]]]], dtype=torch.float64)
    logits = torch.tensor([[[10000., -10000.]]], dtype=torch.float64, requires_grad=True)
    target = torch.tensor([[[.6, float('nan'), -.2, float('nan')]]], dtype=torch.float64)
    mask = torch.tensor([[[True, False, True, False]]])
    expected = -MultivariateNormal(means[0, 0, 0, mask[0, 0]],
                                   torch.diag(variance[0, 0, 0, mask[0, 0]])).log_prob(target[0, 0, mask[0, 0]])
    actual = mixture_trajectory_nll(means, target, variance, logits, mask)
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert torch.isfinite(logits.grad).all()


@pytest.mark.parametrize('df', [2.0001, 3., 7., 50., 1000.])
def test_student_t_matches_distribution_value_gradients_and_scale_not_variance(df):
    output, batch = objective_fixture('student_t')
    output['degrees_of_freedom'].fill_(df)
    for name in ('mean', 'raw_scale_squared', 'degrees_of_freedom'):
        output[name].requires_grad_()
    actual = probabilistic_objective(output, batch)['normalized_nll']
    mask = batch['target_mask']
    scales = (F.softplus(output['raw_scale_squared'][mask]) + .001).sqrt()
    expected = -StudentT(output['degrees_of_freedom'][mask], output['mean'][mask], scales).log_prob(
        batch['target'][mask]).mean()
    torch.testing.assert_close(actual, expected, rtol=2e-11, atol=2e-12)
    params = tuple(output[name] for name in ('mean', 'raw_scale_squared', 'degrees_of_freedom'))
    actual_grads = torch.autograd.grad(actual, params, retain_graph=True)
    expected_grads = torch.autograd.grad(expected, params)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=2e-10, atol=2e-12)
    torch.testing.assert_close(StudentT(torch.tensor(df, dtype=scales.dtype), scale=scales).variance,
                               scales.square() * df / (df - 2))


@pytest.mark.parametrize('df', [0., 1.5, 2., float('inf'), float('nan')])
def test_student_t_rejects_invalid_or_nonfinite_df(df):
    output, batch = objective_fixture('student_t')
    output['degrees_of_freedom'][batch['target_mask']] = df
    with pytest.raises(ValueError, match='Student t|degrees_of_freedom'):
        probabilistic_objective(output, batch)


@pytest.mark.parametrize('residual', [0., 1e200])
def test_student_t_zero_and_extreme_heavy_tail_residuals_finite_with_gradients(residual):
    output, batch = objective_fixture('student_t')
    output['mean'].zero_().requires_grad_()
    batch['target'].fill_(residual)
    output['raw_scale_squared'].fill_(-1000.).requires_grad_()
    result = probabilistic_objective(output, batch)
    result['loss'].backward()
    assert torch.isfinite(output['mean'].grad).all()
    assert torch.isfinite(output['raw_scale_squared'].grad).all()
    if residual == 0:
        assert torch.count_nonzero(output['mean'].grad) == 0
    else:
        assert result['loss'] > 1000


def test_student_t_large_df_approaches_normal_instead_of_gamma_cancellation():
    output, batch = objective_fixture('student_t')
    output['degrees_of_freedom'].fill_(1e12)
    actual = probabilistic_objective(output, batch)['loss']
    mask = batch['target_mask']
    expected = -Normal(output['mean'][mask], (F.softplus(output['raw_scale_squared'][mask]) + .001).sqrt()).log_prob(
        batch['target'][mask]).mean()
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-11)


def test_diagonal_matches_prior_gnll_floor_and_normalizing_constant():
    output, batch = objective_fixture(dtype=torch.float32)
    output['raw_variance'].requires_grad_()
    output['mean'].requires_grad_()
    old = trajectory_loss(output, batch, kind='gnll', auxiliary_weight=0)
    parity = probabilistic_objective(output, batch, include_normalizing_constant=False)
    full = probabilistic_objective(output, batch)
    torch.testing.assert_close(parity['loss'].float(), old, rtol=2e-7, atol=1e-7)
    torch.testing.assert_close(full['loss'] - parity['loss'], torch.tensor(.5 * math.log(2 * math.pi), dtype=torch.float64))
    actual_grad = torch.autograd.grad(parity['loss'], (output['mean'], output['raw_variance']), retain_graph=True)
    old_grad = torch.autograd.grad(old, (output['mean'], output['raw_variance']))
    for actual, expected in zip(actual_grad, old_grad):
        torch.testing.assert_close(actual, expected, rtol=2e-7, atol=1e-7)


@pytest.mark.parametrize('distribution', DISTRIBUTIONS)
def test_physical_jacobian_and_explicit_zero_optional_matched_mse(distribution):
    output, batch = objective_fixture(distribution)
    default = probabilistic_objective(output, batch)
    physical = probabilistic_objective(output, batch, likelihood_space='physical')
    assert all(value.ndim == 0 for value in default.values())
    assert default['mean_mse'].item() == default['mean_mse_term'].item() == default['mean_mse_weight'].item() == 0
    assert default['valid_coordinate_count'].item() == 4
    assert default['valid_player_trajectory_count'].item() == 1
    expected_jacobian = .5 * math.log(4 * 2)
    assert default['log_jacobian'].item() == pytest.approx(expected_jacobian)
    torch.testing.assert_close(physical['loss'] - default['loss'], default['log_jacobian'])
    mask = batch['target_mask']
    mse = ((output['mean'][mask] - batch['target'][mask]) * batch['target_std']).square().mean()
    combined = probabilistic_objective(output, batch, mean_mse_weight=.3, mean_mse_space='physical')
    torch.testing.assert_close(combined['mean_mse'], mse)
    torch.testing.assert_close(combined['loss'], default['loss'] + .3 * mse)
    # A nonzero center changes absolute displacement but cancels from the density transform.
    altered = dict(batch, target_mean=torch.tensor([-9., 12.], dtype=torch.float64))
    changed_output = dict(output, target_mean=altered['target_mean'])
    torch.testing.assert_close(probabilistic_objective(changed_output, altered)['loss'], default['loss'])


@pytest.mark.parametrize('distribution', DISTRIBUTIONS)
def test_physical_likelihood_matches_independently_transformed_density(distribution):
    output, batch = objective_fixture(distribution)
    physical = probabilistic_objective(output, batch, likelihood_space='physical')['loss']
    valid = batch['target_mask'][0, 0]
    std = batch['target_std'].repeat(valid.sum().item())
    center = batch['target_mean'].repeat(valid.sum().item())
    target = batch['target'][0, 0, valid].reshape(-1) * std + center
    mean = output['mean'][0, 0, valid].reshape(-1) * std + center
    if distribution == 'diagonal_gaussian':
        variance = (F.softplus(output['raw_variance'][0, 0, valid]).reshape(-1) + .001) * std.square()
        expected = -MultivariateNormal(mean, torch.diag(variance)).log_prob(target) / target.numel()
    elif distribution == 'low_rank_gaussian':
        variance = (F.softplus(output['diagonal_raw_variance'][0, 0, valid]).reshape(-1) + .001) * std.square()
        coordinates = valid[:, None].expand(-1, 2).reshape(-1)
        factor = output['covariance_factor'][0, 0, coordinates] * std[:, None]
        expected = -MultivariateNormal(mean, torch.diag(variance) + factor @ factor.T).log_prob(target) / target.numel()
    elif distribution == 'student_t':
        scale = (F.softplus(output['raw_scale_squared'][0, 0, valid]).reshape(-1) + .001).sqrt() * std
        df = output['degrees_of_freedom'][0, 0, valid].reshape(-1)
        expected = -StudentT(df, mean, scale).log_prob(target).mean()
    else:
        components = output['component_mean'][0, 0][:, valid].flatten(1) * std + center
        variances = (F.softplus(output['component_raw_variance'][0, 0][:, valid]).flatten(1) + .001) * std.square()
        logs = torch.stack([MultivariateNormal(components[k], torch.diag(variances[k])).log_prob(target)
                            for k in range(components.shape[0])])
        expected = -torch.logsumexp(output['component_logits'][0, 0].log_softmax(-1) + logs, 0) / target.numel()
    torch.testing.assert_close(physical, expected, rtol=2e-12, atol=2e-12)


@pytest.mark.parametrize('distribution', DISTRIBUTIONS)
def test_invalid_valid_targets_and_changed_source_scale_fail_fast(distribution):
    output, batch = objective_fixture(distribution)
    changed = dict(batch, target_std=batch['target_std'] * 2)
    with pytest.raises(ValueError, match='changed between'):
        probabilistic_objective(output, changed)
    batch['target'][batch['target_mask']] = float('nan')
    with pytest.raises(ValueError, match='target'):
        probabilistic_objective(output, batch)


@pytest.mark.parametrize('distribution', DISTRIBUTIONS)
def test_forward_snapshots_fixed_scale_metadata_and_rejects_inplace_changes(distribution):
    batch = observations(b=1)
    model = small_model(distribution)
    output = model(batch)
    batch.update(target=torch.zeros_like(output['mean']), target_mask=output['forecast_mask'])
    batch['target_std'].mul_(2)
    with pytest.raises(ValueError, match='changed between'):
        probabilistic_objective(output, batch)


@pytest.mark.parametrize('distribution', DISTRIBUTIONS)
def test_physical_density_jacobian_does_not_change_parameter_gradients(distribution):
    output, batch = objective_fixture(distribution)
    names = {'diagonal_gaussian': ('mean', 'raw_variance'),
             'low_rank_gaussian': ('mean', 'diagonal_raw_variance', 'covariance_factor'),
             'student_t': ('mean', 'raw_scale_squared', 'degrees_of_freedom'),
             'mixture': ('component_mean', 'component_raw_variance', 'component_logits')}[distribution]
    parameters = tuple(output[name].requires_grad_() for name in names)
    normalized = probabilistic_objective(output, batch)['loss']
    physical = probabilistic_objective(output, batch, likelihood_space='physical')['loss']
    normalized_gradients = torch.autograd.grad(normalized, parameters)
    physical_gradients = torch.autograd.grad(physical, parameters)
    for normalized_gradient, physical_gradient in zip(normalized_gradients, physical_gradients):
        torch.testing.assert_close(normalized_gradient, physical_gradient, rtol=0, atol=0)


def test_strict_request_layout_rejects_supervision_of_context_only_player():
    output, batch = objective_fixture()
    batch['target_mask'][0, 1, 0] = True
    with pytest.raises(ValueError, match='exactly match'):
        probabilistic_objective(output, batch)


@pytest.mark.parametrize('distribution', DISTRIBUTIONS)
def test_poisoned_supervision_parameters_and_padding_have_exact_zero_gradients(distribution):
    clean, clean_batch = objective_fixture(distribution)
    expected = probabilistic_objective(clean, clean_batch, mean_mse_weight=.2)['loss']
    output, batch = objective_fixture(distribution)
    mask = batch['target_mask']
    differentiable = ['mean']
    if distribution == 'diagonal_gaussian':
        differentiable += ['raw_variance']
    elif distribution == 'low_rank_gaussian':
        differentiable += ['diagonal_raw_variance', 'covariance_factor']
    elif distribution == 'student_t':
        differentiable += ['raw_scale_squared', 'degrees_of_freedom']
    else:
        differentiable += ['component_mean', 'component_raw_variance', 'component_logits']
    for name in differentiable:
        value = output[name]
        if name == 'covariance_factor':
            valid = mask[..., None].expand_as(output['mean']).flatten(2)
        elif name.startswith('component_') and name != 'component_logits':
            valid = mask[:, :, None, :, None].expand_as(value)
        elif name == 'component_logits':
            valid = mask.any(-1)[..., None].expand_as(value)
        else:
            valid = mask
        value[~valid] = float('nan')
        value.requires_grad_()
    batch['target'][~mask] = float('nan')
    batch['target'].requires_grad_()
    actual = probabilistic_objective(output, batch, mean_mse_weight=.2)['loss']
    torch.testing.assert_close(actual, expected)
    actual.backward()
    for name in differentiable:
        value = output[name]
        assert value.grad is not None and torch.isfinite(value.grad).all(), name
        if name == 'covariance_factor':
            invalid_grad = value.grad[~mask[..., None].expand_as(output['mean']).flatten(2)]
        elif name.startswith('component_') and name != 'component_logits':
            invalid_grad = value.grad[~mask[:, :, None, :, None].expand_as(value)]
        elif name == 'component_logits':
            invalid_grad = value.grad[~mask.any(-1)]
        else:
            invalid_grad = value.grad[~mask]
        assert torch.count_nonzero(invalid_grad) == 0, name
    assert torch.isfinite(batch['target'].grad).all()
    assert torch.count_nonzero(batch['target'].grad[~mask]) == 0


@pytest.mark.parametrize('distribution', DISTRIBUTIONS)
def test_default_shape_22_players_20_history_48_forecast_and_finite_analytic_mean(distribution):
    batch = observations(b=1, p=22, horizon=48)
    batch['requested_player_mask'][0, -1] = False
    model = ProbabilisticTrajectoryModel(distribution=distribution).eval()
    with torch.no_grad():
        output = model(batch)
    for name, channels in (('mean', 2), ('raw_variance', 2), ('variance', 2),
                           ('auxiliary_mean', 4), ('auxiliary_raw_variance', 4)):
        assert output[name].shape == (1, 22, 48, channels)
        assert output[name].device.type == 'cpu'
        assert torch.isfinite(output[name]).all()
        assert torch.count_nonzero(output[name][~output['forecast_mask']]) == 0
    assert output['auxiliary_placeholders'] is True
    assert torch.count_nonzero(output['auxiliary_mean']) == 0
    mask = output['forecast_mask']
    assert (output['variance'][mask] > 0).all()
    torch.testing.assert_close(F.softplus(output['raw_variance'][mask]) + .001,
                               output['variance'][mask], rtol=2e-5, atol=2e-6)
    if distribution == 'student_t':
        assert (output['degrees_of_freedom'][mask] > 2).all()
        expected = output['scale_squared'][mask].double() * output['degrees_of_freedom'][mask] / (
            output['degrees_of_freedom'][mask] - 2)
        torch.testing.assert_close(output['variance'][mask], expected)
    elif distribution == 'mixture':
        expected = (output['component_weights'][..., None, None] * output['component_mean']).sum(2)
        torch.testing.assert_close(output['mean'], expected)
    batch.update(target=torch.zeros_like(output['mean']), target_mask=mask)
    assert torch.isfinite(probabilistic_objective(output, batch)['loss'])


@pytest.mark.parametrize('distribution', DISTRIBUTIONS)
def test_forward_ignores_future_labels_is_deterministic_and_does_not_consume_rng(distribution):
    batch = observations(b=1)
    model = small_model(distribution).train()
    state = torch.random.get_rng_state()
    output = model(batch)
    assert torch.equal(state, torch.random.get_rng_state())
    compare_outputs(model(batch), output)
    class GuardedBatch(dict):
        def __getitem__(self, key):
            if key in ('target', 'target_mask', 'auxiliary_target', 'auxiliary_mask'):
                raise AssertionError(f'Forward read future field {key}')
            return super().__getitem__(key)
    guarded = GuardedBatch(batch, target=object(), target_mask=object(), auxiliary_target=object())
    compare_outputs(model(guarded), output)
    torch.random.default_generator.manual_seed(731)
    replica = small_model(distribution)
    compare_outputs(replica(batch), output)


@pytest.mark.parametrize('distribution', DISTRIBUTIONS)
def test_padding_permutation_and_observed_input_gradients(distribution):
    batch = observations(b=2, p=4)
    batch['player_mask'][:, -1] = False
    batch['requested_player_mask'][:, -1] = False
    batch['requested_player_mask'][:, 1] = False  # Context-only player remains observed.
    batch['forecast_horizon'][1] = 2
    valid = batch['player_mask'][..., None] & batch['history_mask'][:, None]
    model = small_model(distribution).eval()
    clean = model(batch)
    poisoned = deepcopy(batch)
    for name in ('dynamic', 'positions', 'velocities', 'orientation', 'raw_motion'):
        poisoned[name][~valid] = float('nan')
    poisoned['static'][~batch['player_mask']] = float('nan')
    poisoned['dynamic'].requires_grad_()
    poisoned['static'].requires_grad_()
    output = model(poisoned)
    compare_outputs(clean, output)
    poisoned.update(target=torch.zeros_like(output['mean']), target_mask=output['forecast_mask'])
    probabilistic_objective(output, poisoned)['loss'].backward()
    assert torch.isfinite(poisoned['dynamic'].grad).all()
    assert torch.count_nonzero(poisoned['dynamic'].grad[~valid]) == 0
    assert torch.count_nonzero(poisoned['static'].grad[~batch['player_mask']]) == 0
    assert torch.count_nonzero(poisoned['dynamic'].grad[:, 1]) > 0
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
               for parameter in model.parameters())
    order = torch.tensor([2, 0, 3, 1])
    permuted = dict(batch)
    for name in ('dynamic', 'static', 'positions', 'velocities', 'orientation', 'raw_motion',
                 'player_mask', 'requested_player_mask'):
        permuted[name] = batch[name][:, order]
    actual = model(permuted)
    for name, value in clean.items():
        expected = value[:, order] if isinstance(value, torch.Tensor) and value.ndim >= 2 else value
        if isinstance(expected, torch.Tensor):
            torch.testing.assert_close(actual[name], expected, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize('distribution', DISTRIBUTIONS)
def test_request_optional_and_mismatch_fails_fast(distribution):
    batch = observations(b=1)
    model = small_model(distribution)
    requested = model(batch)
    omitted = {key: value for key, value in batch.items()
               if key not in ('forecast_horizon', 'requested_player_mask')}
    compare_outputs(requested, model(omitted))
    batch.update(target=torch.zeros_like(requested['mean']), target_mask=requested['forecast_mask'].clone())
    batch['target_mask'][0, 0, 1] = False
    with pytest.raises(ValueError, match='exactly match'):
        probabilistic_objective(requested, batch)
    with pytest.raises(ValueError, match='together'):
        model({key: value for key, value in omitted.items()} | {'forecast_horizon': batch['forecast_horizon']})


def test_nonzero_center_anisotropic_scale_is_applied_exactly_once():
    batch = observations(b=1)
    model = small_model('diagonal_gaussian')
    with torch.no_grad():
        model.mean_head.weight.zero_()
        model.mean_head.bias.copy_(torch.tensor([10.5, 2.75]))
    output = model(batch)
    torch.testing.assert_close(output['mean'], torch.tensor([2., 2.]).expand_as(output['mean']))
    torch.testing.assert_close(output['mean'] * batch['target_std'] + batch['target_mean'],
                               torch.tensor([10.5, 2.75]).expand_as(output['mean']))


def test_mixture_returns_weighted_mean_not_argmax_or_best_target_mode():
    batch = observations(b=1)
    model = small_model('mixture')
    with torch.no_grad():
        model.mean_head.weight.zero_()
        model.mean_head.bias.zero_()
        model.component_delta_head.weight.zero_()
        model.component_delta_head.bias.copy_(torch.tensor([-4., -2., 8., 6.]))
        model.component_logits_head.weight.zero_()
        model.component_logits_head.bias.copy_(torch.tensor([math.log(.25), math.log(.75)]))
    output = model(batch)
    physical_mean = output['mean'] * batch['target_std'] + batch['target_mean']
    torch.testing.assert_close(physical_mean, torch.tensor([5., 4.]).expand_as(physical_mean))
    assert not torch.allclose(physical_mean, torch.tensor([8., 6.]).expand_as(physical_mean))


@pytest.mark.parametrize('value', [-1000., 1000.])
@pytest.mark.parametrize('distribution', DISTRIBUTIONS)
def test_positive_variances_and_stable_raw_parameter_transforms(distribution, value):
    batch = observations(b=1, p=1)
    model = small_model(distribution)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if any(token in name for token in ('raw_variance_head', 'raw_scale_squared_head', 'df_head')):
                if name.endswith('weight'):
                    parameter.zero_()
                else:
                    parameter.fill_(value)
    output = model(batch)
    assert torch.isfinite(output['raw_variance']).all()
    assert (output['variance'] > 0).all()
    batch.update(target=torch.zeros_like(output['mean']), target_mask=output['forecast_mask'])
    probabilistic_objective(output, batch)['loss'].backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
               for parameter in model.parameters())


def test_inverse_softplus_avoids_exponential_overflow():
    variance_excess = torch.tensor([1e-12, .5, 1000., 1e20], dtype=torch.float64, requires_grad=True)
    raw = _inverse_softplus(variance_excess)
    torch.testing.assert_close(F.softplus(raw), variance_excess, rtol=1e-12, atol=1e-24)
    raw.sum().backward()
    assert torch.isfinite(variance_excess.grad).all()


def test_tiny_synthetic_optimizer_step_and_comparison_capacity(record_property):
    batch = observations(b=1, p=2, horizon=2)
    model = small_model('mixture', horizon=2)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
    output = model(batch)
    batch.update(target=torch.full_like(output['mean'], .35), target_mask=output['forecast_mask'])
    losses = probabilistic_objective(output, batch)
    optimizer.zero_grad(set_to_none=True)
    losses['loss'].backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
               for parameter in model.parameters())
    before = model.mean_head.weight.detach().clone()
    optimizer.step()  # Exactly one optimizer step, synthetic CPU data only.
    assert not torch.equal(before, model.mean_head.weight)
    assert all(torch.isfinite(parameter).all() for parameter in model.parameters())
    record_property('optimizer_steps', 1)
    record_property('optimizer_distribution', 'mixture')
    record_property('optimizer_shape', 'B=1,P=2,history=20,H=2,hidden=8,components=2')
    counts = {distribution: small_model(distribution).parameter_counts() for distribution in DISTRIBUTIONS}
    assert len({count['common_encoder_decoder_mean'] for count in counts.values()}) == 1
    assert counts['mixture']['total'] > counts['diagonal_gaussian']['total']


@pytest.fixture(scope='module')
def existing_cache_batch():
    """Exactly two sorted training plays, pinned cache, deterministic source augmentation."""
    if os.environ.get('NFL_PROBABILISTIC_CACHE_CHECKS') != '1':
        pytest.skip('Opt in to bounded existing-cache checks with NFL_PROBABILISTIC_CACHE_CHECKS=1')
    from nfl_leading_dataset import LeadingPlayDataset, leading_collate
    from nfl_reference_predict import SOURCE, SOURCE_SHA256, _load_reference

    root = Path(__file__).resolve().parents[1]
    cache_path = root / 'data/cache/leading_reference/data.pkl'
    manifest_path = cache_path.with_name('manifest.json')
    manifest = json.loads(manifest_path.read_text())
    with cache_path.open('rb') as stream:
        checksum = hashlib.file_digest(stream, 'sha256').hexdigest()
    assert checksum == manifest['cache_sha256'] == '755699f90f1b62e38429cbd6e354b739fcdd47ce311af89062318cfce372b5dd'
    assert cache_path.stat().st_size == manifest['cache_bytes']
    with cache_path.open('rb') as stream:
        cache = pickle.load(stream)  # Trusted local bytes, checked before deserialization.
    reference, configuration = _load_reference(SOURCE)
    assert cache['source_sha256'] == manifest['source_sha256'] == SOURCE_SHA256
    assert cache['source_version'] == 13
    assert cache['source_configuration'] == json.loads(json.dumps(dict(configuration)))
    frame = cache['training'].sort_values('game_play_id').head(2).reset_index(drop=True)
    assert len(frame) == 2 and set(frame.game_play_id).isdisjoint(cache['validation'].game_play_id)
    data = {key: cache['data'][key] for key in frame.game_play_id}
    dataset = LeadingPlayDataset(reference, configuration, frame, data, train=True, seed=731)
    batch = leading_collate([dataset[index] for index in range(2)])
    provenance = {'cache_path': str(cache_path.relative_to(root)), 'cache_sha256': checksum,
                  'cache_bytes': cache_path.stat().st_size,
                  'manifest_sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                  'source_sha256': SOURCE_SHA256, 'source_version': 13,
                  'split': 'training', 'play_ids': frame.game_play_id.tolist(),
                  'selection': 'first two lexicographically sorted game_play_id values',
                  'augmentation': 'pinned source train=True, seed=731, epoch=0',
                  'forecast_horizon': batch['forecast_horizon'].tolist(),
                  'requested_players': batch['requested_player_mask'].sum(1).tolist(),
                  'observed_players': batch['player_mask'].sum(1).tolist(),
                  'history_frames': batch['history_mask'].sum(1).tolist(),
                  'target_mean': batch['target_mean'].tolist(), 'target_std': batch['target_std'].tolist()}
    return batch, provenance


@pytest.mark.parametrize('distribution', DISTRIBUTIONS)
def test_bounded_existing_cache_optimizer_step_all_distributions(distribution, existing_cache_batch, record_property):
    from nfl_exploration_common import observation_inputs

    batch, provenance = existing_cache_batch
    model = ProbabilisticTrajectoryModel(distribution=distribution).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0)
    observations_only = observation_inputs(batch)
    output = model(observations_only)
    assert torch.equal(output['forecast_mask'], batch['target_mask'])
    losses = probabilistic_objective(output, batch, likelihood_space='physical')
    assert losses['valid_coordinate_count'].item() == 2 * batch['target_mask'].sum().item()
    optimizer.zero_grad(set_to_none=True)
    losses['loss'].backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
               for parameter in model.parameters())
    gradient_norm = torch.linalg.vector_norm(torch.cat([parameter.grad.flatten() for parameter in model.parameters()]))
    assert torch.isfinite(gradient_norm) and gradient_norm > 0
    before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    optimizer.step()  # One step per family, no passes, validation or checkpoint selection.
    assert all(torch.isfinite(parameter).all() for parameter in model.parameters())
    changed = [name for name, parameter in model.named_parameters() if not torch.equal(before[name], parameter)]
    assert 'mean_head.weight' in changed
    assert any(name.endswith('head.weight') and name != 'mean_head.weight' for name in changed)
    with torch.no_grad():
        after = probabilistic_objective(model(observations_only), batch, likelihood_space='physical')
    evidence = dict(provenance, distribution=distribution, parameter_counts=model.parameter_counts(),
                    batch_size=2, players=22, history_capacity=20, forecast_capacity=48, hidden_dim=128,
                    rank=4, components=3, optimizer='AdamW', learning_rate=1e-4, weight_decay=0,
                    optimizer_steps=1, torch_threads=torch.get_num_threads(), seed=731,
                    likelihood_space='physical', mean_mse_weight=0,
                    valid_coordinate_count=losses['valid_coordinate_count'].item(),
                    valid_player_trajectory_count=losses['valid_player_trajectory_count'].item(),
                    gradient_norm=gradient_norm.item(), changed_parameter_tensors=len(changed),
                    likelihood_before=losses['likelihood_nll'].item(), likelihood_after=after['likelihood_nll'].item(),
                    log_jacobian=losses['log_jacobian'].item(),
                    scope='finite autograd/update on two training plays; no generalization or calibration evidence')
    record_property('existing_cache_optimizer_evidence', json.dumps(evidence, sort_keys=True))


@pytest.mark.parametrize('kwargs', [{'rank': 5}, {'rank': 0}, {'components': 0}, {'horizon': 0},
                                   {'min_variance': 0}, {'student_df_margin': 0},
                                   {'distribution': 'unsupported'}, {'encoder_kind': 'unsupported'}])
def test_invalid_model_configuration_fails_fast(kwargs):
    with pytest.raises(ValueError):
        ProbabilisticTrajectoryModel(**kwargs)
