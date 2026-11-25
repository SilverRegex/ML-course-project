"""Analytic supervised-loss controls; CPU only, no dataset or performance study."""

import copy
import math

import pytest
import torch

from nfl_leading_objectives import leading_objective
from nfl_losses import trajectory_loss
from nfl_mean_risk import beta_nll_objective, physical_mse_objective


@pytest.fixture(scope='module', autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def raw_for(variance, floor=.001):
    # Stable inverse softplus, independent of the objective implementation.
    value = torch.as_tensor(variance, dtype=torch.float32) - floor
    return value + torch.log(-torch.expm1(-value))


def fixture():
    mask = torch.tensor([[[True, False, True], [False, False, False]]])
    auxiliary_mask = torch.tensor([[[True, False, False], [False, True, False]]])
    primary_shape, auxiliary_shape = (1, 2, 3, 2), (1, 2, 3, 4)
    output = {
        'mean': torch.tensor([2., -3.]).expand(primary_shape).clone().masked_fill(~mask[..., None], torch.nan).requires_grad_(),
        'raw_variance': raw_for([2., 8.]).expand(primary_shape).clone().masked_fill(~mask[..., None], torch.inf).requires_grad_(),
        'auxiliary_mean': torch.full(auxiliary_shape, 1.5).masked_fill(~auxiliary_mask[..., None], torch.nan).requires_grad_(),
        'auxiliary_raw_variance': raw_for(3.).expand(auxiliary_shape).clone().masked_fill(~auxiliary_mask[..., None], torch.inf).requires_grad_(),
    }
    batch = {
        'target': torch.zeros(primary_shape).masked_fill(~mask[..., None], torch.nan).requires_grad_(),
        'target_mask': mask,
        'auxiliary_target': torch.zeros(auxiliary_shape).masked_fill(~auxiliary_mask[..., None], torch.nan).requires_grad_(),
        'auxiliary_mask': auxiliary_mask,
        'target_std': torch.tensor([2., 5.]),
        'target_mean': torch.tensor([.7, -1.3]),
    }
    return output, batch


@pytest.mark.parametrize('beta', [0., .5, 1.])
def test_beta_loss_and_exact_mean_variance_gradient_coefficients(beta):
    output, batch = fixture()
    result = beta_nll_objective(output, batch, beta=beta, primary_weight=.3, auxiliary_weight=0)
    variance = torch.tensor([2., 8.])
    error = torch.tensor([2., -3.])
    expected = (variance.pow(beta) * .5 * (variance.log() + error.square() / variance)).mean()
    torch.testing.assert_close(result['primary_loss'], expected, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(result['loss'], .3 * expected, rtol=1e-6, atol=1e-7)
    result['loss'].backward()
    count = 4  # two valid frames, two coordinates
    expected_mean = .3 * error * variance.pow(beta - 1) / count
    expected_raw = .3 * variance.pow(beta) * .5 * (1 / variance - error.square() / variance.square())
    expected_raw = expected_raw * output['raw_variance'].detach()[batch['target_mask']][0].sigmoid() / count
    torch.testing.assert_close(output['mean'].grad[batch['target_mask']], expected_mean.expand(2, 2), rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(output['raw_variance'].grad[batch['target_mask']], expected_raw.expand(2, 2), rtol=2e-6, atol=1e-7)
    torch.testing.assert_close(batch['target'].grad[batch['target_mask']], -expected_mean.expand(2, 2), rtol=1e-6, atol=1e-7)
    assert output['auxiliary_mean'].grad is None
    if beta:
        # Counterexample: differentiating v**beta would add this GNLL-dependent
        # term. Its absence above establishes detached weighting, not just shape.
        unwanted = .3 * beta * variance.pow(beta - 1) * .5 * (variance.log() + error.square() / variance)
        unwanted *= output['raw_variance'].detach()[batch['target_mask']][0].sigmoid() / count
        assert not torch.allclose(output['raw_variance'].grad[batch['target_mask']][0], expected_raw + unwanted)


@pytest.mark.parametrize('beta,ratio', [(0., .01), (.5, .1), (1., 1.)])
def test_high_variance_mean_gradient_attenuation(beta, ratio):
    mean = torch.ones(1, 1, 1, 2, requires_grad=True)
    output = {'mean': mean, 'raw_variance': raw_for([1., 100.]).reshape_as(mean)}
    batch = {'target': torch.zeros_like(mean), 'target_mask': torch.ones(1, 1, 1, dtype=torch.bool)}
    beta_nll_objective(output, batch, beta=beta, primary_weight=1., auxiliary_weight=0)['loss'].backward()
    torch.testing.assert_close(mean.grad[..., 1] / mean.grad[..., 0], torch.tensor([[[ratio]]]), rtol=1e-6, atol=1e-7)


def test_beta_zero_exact_existing_gnll_and_leading_gaussian_value_and_gradients():
    output, batch = fixture()
    old_output, old_batch = copy.deepcopy(output), copy.deepcopy(batch)
    actual = beta_nll_objective(output, batch, beta=0)['loss']
    expected = leading_objective(old_output, old_batch, kind='gaussian')['loss']
    assert torch.equal(actual, expected)
    actual.backward()
    expected.backward()
    for name in output:
        assert torch.equal(output[name].grad, old_output[name].grad), name
    for name in ('target', 'auxiliary_target'):
        assert torch.equal(batch[name].grad, old_batch[name].grad)
    primary = beta_nll_objective(output, batch, beta=0, primary_weight=1, auxiliary_weight=0)['loss']
    gnll = trajectory_loss(output, batch, auxiliary_weight=0)
    assert torch.equal(primary, gnll)


def test_physical_mse_restores_anisotropic_units_and_mean_gradient():
    output, batch = fixture()
    result = physical_mse_objective(output, batch, primary_weight=.4)
    # Normalized errors (2,-3), physical scales (2,5): errors (4,-15) yards.
    expected = (4.**2 + 15.**2) / 2
    assert result['primary_loss'].item() == expected
    torch.testing.assert_close(result['loss'], torch.tensor(.4 * expected))
    result['loss'].backward()
    gradient = .4 * 2 * torch.tensor([2., -3.]) * torch.tensor([2., 5.]).square() / 4
    torch.testing.assert_close(output['mean'].grad[batch['target_mask']], gradient.expand(2, 2))
    torch.testing.assert_close(batch['target'].grad[batch['target_mask']], -gradient.expand(2, 2))
    assert output['raw_variance'].grad is None
    assert output['auxiliary_mean'].grad is None
    # Explicit center restoration yields the same physical difference; even
    # changing nonzero center leaves the direct difference result bitwise fixed.
    physical_prediction = output['mean'][batch['target_mask']].detach() * batch['target_std'] + batch['target_mean']
    physical_target = batch['target'][batch['target_mask']].detach() * batch['target_std'] + batch['target_mean']
    torch.testing.assert_close((physical_prediction - physical_target).square().mean(), result['primary_loss'])
    changed = {**batch, 'target_mean': torch.tensor([37., -200.])}
    assert torch.equal(physical_mse_objective(output, changed)['loss'], result['primary_loss'])
    assert torch.equal(leading_objective(output, batch, kind='physical_mse')['loss'], result['primary_loss'])


@pytest.mark.parametrize('objective', [beta_nll_objective, physical_mse_objective])
def test_auxiliary_gaussian_separate_weight_mask_denominator_and_gradient(objective):
    output, batch = fixture()
    result = objective(output, batch, primary_weight=.6, auxiliary_weight=.25)
    expected_aux = .5 * (math.log(3) + 1.5**2 / 3)
    torch.testing.assert_close(result['auxiliary_loss'], torch.tensor(expected_aux))
    torch.testing.assert_close(result['loss'], .6 * result['primary_loss'] + .25 * result['auxiliary_loss'])
    result['loss'].backward()
    gradient = .25 * 1.5 / 3 / 8  # two auxiliary frames, four coordinates
    torch.testing.assert_close(output['auxiliary_mean'].grad[batch['auxiliary_mask']], torch.full((2, 4), gradient))
    for name, mask in [('mean', batch['target_mask']), ('raw_variance', batch['target_mask']),
                       ('auxiliary_mean', batch['auxiliary_mask']), ('auxiliary_raw_variance', batch['auxiliary_mask'])]:
        if output[name].grad is not None:
            assert torch.isfinite(output[name].grad).all()
            assert torch.count_nonzero(output[name].grad[~mask]) == 0
    for name, mask in [('target', batch['target_mask']), ('auxiliary_target', batch['auxiliary_mask'])]:
        assert torch.isfinite(batch[name].grad).all()
        assert torch.count_nonzero(batch[name].grad[~mask]) == 0


def test_beta_changes_primary_only_and_never_weights_auxiliary_by_variance():
    output, batch = fixture()
    standard = beta_nll_objective(output, batch, beta=0)
    beta_one = beta_nll_objective(output, batch, beta=1)
    assert torch.equal(standard['auxiliary_loss'], beta_one['auxiliary_loss'])
    assert not torch.equal(standard['primary_loss'], beta_one['primary_loss'])


def test_beta_one_source_gradient_is_not_physical_mse_gradient():
    output, batch = fixture()
    beta_output = copy.deepcopy(output)
    beta_nll_objective(beta_output, batch, beta=1, primary_weight=1, auxiliary_weight=0)['loss'].backward()
    physical_mse_objective(output, batch)['loss'].backward()
    ratio = output['mean'].grad[batch['target_mask']] / beta_output['mean'].grad[batch['target_mask']]
    # MSE's no-half convention contributes 2, and anisotropic scales contribute
    # std**2. Beta one cancels variance attenuation but supplies neither factor.
    torch.testing.assert_close(ratio, torch.tensor([8., 50.]).expand(2, 2))


@pytest.mark.parametrize('objective', [beta_nll_objective, physical_mse_objective])
def test_auxiliary_missing_mask_falls_back_to_primary_mask(objective):
    output, batch = fixture()
    mask = batch['target_mask']
    batch['auxiliary_target'] = torch.zeros(1, 2, 3, 4).masked_fill(~mask[..., None], torch.nan)
    output['auxiliary_mean'] = torch.ones(1, 2, 3, 4).masked_fill(~mask[..., None], torch.nan)
    output['auxiliary_raw_variance'] = torch.zeros(1, 2, 3, 4).masked_fill(~mask[..., None], torch.inf)
    explicit = objective(output, {**batch, 'auxiliary_mask': mask}, auxiliary_weight=.8)
    del batch['auxiliary_mask']
    fallback = objective(output, batch, auxiliary_weight=.8)
    for name in explicit:
        assert torch.equal(explicit[name], fallback[name])


def test_physical_objective_is_invariant_to_consistent_source_unit_reparameterization():
    output, batch = fixture()
    original = physical_mse_objective(output, batch)['loss']
    change = torch.tensor([4., .5])
    rescaled_output = {**output, 'mean': output['mean'] / change}
    rescaled_batch = {**batch, 'target': batch['target'] / change, 'target_std': batch['target_std'] * change}
    assert torch.equal(physical_mse_objective(rescaled_output, rescaled_batch)['loss'], original)


@pytest.mark.parametrize('objective', [beta_nll_objective, physical_mse_objective])
def test_primary_padding_gradient_remains_zero_without_auxiliary(objective):
    output, batch = fixture()
    objective(output, batch, auxiliary_weight=0)['loss'].backward()
    assert torch.isfinite(output['mean'].grad).all()
    assert torch.count_nonzero(output['mean'].grad[~batch['target_mask']]) == 0
    assert torch.count_nonzero(batch['target'].grad[~batch['target_mask']]) == 0
    if output['raw_variance'].grad is not None:
        assert torch.isfinite(output['raw_variance'].grad).all()
        assert torch.count_nonzero(output['raw_variance'].grad[~batch['target_mask']]) == 0


@pytest.mark.parametrize('objective', [beta_nll_objective, physical_mse_objective])
def test_time_weight_once_original_clock_unweighted_coordinate_denominators(objective):
    output, batch = fixture()
    decay = math.log(2)
    unweighted = objective(output, batch, primary_weight=.5, auxiliary_weight=.25)
    weighted = objective(output, batch, primary_weight=.5, auxiliary_weight=.25, time_decay=decay)
    # Primary valid frames t=0,2 -> weights 1,.25; auxiliary t=0,1 ->1,.5.
    torch.testing.assert_close(weighted['primary_loss'], unweighted['primary_loss'] * .625)
    torch.testing.assert_close(weighted['auxiliary_loss'], unweighted['auxiliary_loss'] * .75)
    weighted['loss'].backward()
    ratios = output['mean'].grad[batch['target_mask']][1] / output['mean'].grad[batch['target_mask']][0]
    torch.testing.assert_close(ratios, torch.full((2,), .25))
    assert not torch.allclose(ratios, torch.full((2,), .25**2))
    if objective is beta_nll_objective:
        expected = .2 * trajectory_loss(output, batch, auxiliary_weight=4, time_decay=decay)
        assert torch.equal(beta_nll_objective(output, batch, time_decay=decay)['loss'], expected)


@pytest.mark.parametrize('objective', [beta_nll_objective, physical_mse_objective])
def test_auxiliary_zero_needs_no_auxiliary_tensors(objective):
    output, batch = fixture()
    for name in ('auxiliary_mean', 'auxiliary_raw_variance'):
        del output[name]
    for name in ('auxiliary_target', 'auxiliary_mask'):
        del batch[name]
    if objective is physical_mse_objective:
        del output['raw_variance']
    result = objective(output, batch, auxiliary_weight=0)
    assert result['auxiliary_loss'].item() == 0 and torch.isfinite(result['loss'])


@pytest.mark.parametrize('objective', [beta_nll_objective, physical_mse_objective])
def test_primary_zero_needs_no_primary_prediction_or_coordinates(objective):
    output, batch = fixture()
    del output['mean'], output['raw_variance'], batch['target'], batch['target_std']
    result = objective(output, batch, primary_weight=0, auxiliary_weight=1)
    assert result['primary_loss'].item() == 0
    result['loss'].backward()
    assert output['auxiliary_mean'].grad.abs().sum() > 0


@pytest.mark.parametrize('objective', [beta_nll_objective, physical_mse_objective])
@pytest.mark.parametrize('field', ['target_mask', 'auxiliary_mask'])
def test_enabled_empty_masks_fail(objective, field):
    output, batch = fixture()
    batch[field][:] = False
    with pytest.raises(ValueError, match='no valid frames'):
        objective(output, batch, auxiliary_weight=.8)


@pytest.mark.parametrize('objective', [beta_nll_objective, physical_mse_objective])
@pytest.mark.parametrize('field', ['mean', 'target', 'auxiliary_mean', 'auxiliary_target', 'auxiliary_raw_variance'])
def test_poisoned_valid_values_fail(objective, field):
    output, batch = fixture()
    container = output if field in output else batch
    mask = batch['auxiliary_mask' if field.startswith('auxiliary') else 'target_mask']
    with torch.no_grad():
        container[field][mask] = torch.nan
    with pytest.raises(ValueError, match='finite'):
        objective(output, batch, auxiliary_weight=.8)


def test_primary_beta_raw_variance_poison_fails_but_mse_never_reads_it():
    output, batch = fixture()
    with torch.no_grad():
        output['raw_variance'][batch['target_mask']] = torch.nan
    with pytest.raises(ValueError, match='raw variances'):
        beta_nll_objective(output, batch)
    assert torch.isfinite(physical_mse_objective(output, batch)['loss'])


@pytest.mark.parametrize('objective', [beta_nll_objective, physical_mse_objective])
@pytest.mark.parametrize('field,value', [('primary_weight', -1), ('primary_weight', True),
                                       ('auxiliary_weight', float('nan')), ('auxiliary_weight', float('inf')),
                                       ('min_variance', 0), ('min_variance', -1),
                                       ('time_decay', -1), ('time_decay', True)])
def test_invalid_weight_floor_and_decay_fail(objective, field, value):
    output, batch = fixture()
    with pytest.raises(ValueError):
        objective(output, batch, **{field: value})


@pytest.mark.parametrize('beta', [-.1, 1.1, True, float('nan'), float('inf'), '.5'])
def test_invalid_beta_fails(beta):
    output, batch = fixture()
    with pytest.raises(ValueError, match='beta'):
        beta_nll_objective(output, batch, beta=beta)


@pytest.mark.parametrize('objective', [beta_nll_objective, physical_mse_objective])
def test_both_terms_disabled_fail(objective):
    with pytest.raises(ValueError, match='At least one'):
        objective({}, {}, primary_weight=0, auxiliary_weight=0)


@pytest.mark.parametrize('scale', [torch.tensor([0., 2.]), torch.tensor([-1., 2.]),
                                 torch.tensor([float('nan'), 2.]), torch.tensor([float('inf'), 2.]),
                                 torch.ones(1, 2), torch.tensor([1, 2]),
                                 torch.ones(2, requires_grad=True), torch.tensor([1e-100, 2.], dtype=torch.float64)])
def test_invalid_or_fp32_underflow_source_scales_fail(scale):
    output, batch = fixture()
    batch['target_std'] = scale
    with pytest.raises(ValueError, match='target_std'):
        physical_mse_objective(output, batch)


@pytest.mark.parametrize('objective', [beta_nll_objective, physical_mse_objective])
@pytest.mark.parametrize('problem', ['mean_shape', 'integer_target', 'float_mask', 'mask_shape', 'auxiliary_layout'])
def test_invalid_tensor_contracts_fail(objective, problem):
    output, batch = fixture()
    if problem == 'mean_shape':
        output['mean'] = output['mean'][..., :1]
    elif problem == 'integer_target':
        batch['target'] = torch.zeros(1, 2, 3, 2, dtype=torch.int64)
    elif problem == 'float_mask':
        batch['target_mask'] = batch['target_mask'].float()
    elif problem == 'mask_shape':
        batch['target_mask'] = batch['target_mask'][..., :1]
    else:
        batch['auxiliary_target'] = batch['auxiliary_target'][:, :1]
    with pytest.raises(ValueError):
        objective(output, batch, auxiliary_weight=.8)


@pytest.mark.parametrize('objective', [beta_nll_objective, physical_mse_objective])
def test_coordinate_arithmetic_overflow_fails(objective):
    output, batch = fixture()
    with torch.no_grad():
        output['mean'][batch['target_mask']] = 1e30
    with pytest.raises(FloatingPointError, match='overflow'):
        objective(output, batch)


@pytest.mark.parametrize('objective', [beta_nll_objective, physical_mse_objective])
def test_low_precision_heads_accumulate_fp32(objective):
    output, batch = fixture()
    output = {name: value.detach().to(torch.bfloat16).requires_grad_() for name, value in output.items()}
    result = objective(output, batch, auxiliary_weight=.25)
    assert all(value.dtype == torch.float32 for value in result.values())
    result['loss'].backward()
    assert all(torch.isfinite(value.grad).all() for value in output.values() if value.grad is not None)


def test_exactly_one_tiny_cpu_update_mean_risk_is_supervised_separately():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20261125)
        layer = torch.nn.Linear(3, 12)  # 2 primary mean/var + 4 auxiliary mean/var
        inputs = torch.tensor([[1., 2., -1.], [-2., .5, 3.]])
        values = layer(inputs).reshape(1, 1, 2, 12)
        output = {'mean': values[..., :2], 'raw_variance': values[..., 2:4],
                  'auxiliary_mean': values[..., 4:8], 'auxiliary_raw_variance': values[..., 8:]}
        batch = {'target': torch.zeros(1, 1, 2, 2), 'target_mask': torch.ones(1, 1, 2, dtype=torch.bool),
                 'auxiliary_target': torch.ones(1, 1, 2, 4), 'target_std': torch.tensor([2., 5.])}
        snapshot = layer.weight.detach().clone()
        optimizer = torch.optim.SGD(layer.parameters(), lr=.001)
        loss = physical_mse_objective(output, batch, auxiliary_weight=.2)['loss']
        loss.backward()
        assert torch.isfinite(layer.weight.grad).all()
        assert torch.count_nonzero(layer.weight.grad[2:4]) == 0  # untrained primary variance
        assert layer.weight.grad[:2].abs().sum() > 0
        assert layer.weight.grad[4:].abs().sum() > 0
        optimizer.step()
        assert torch.equal(layer.weight[2:4], snapshot[2:4])
        assert not torch.equal(layer.weight[:2], snapshot[:2])
        assert all(parameter.device.type == 'cpu' for parameter in layer.parameters())
