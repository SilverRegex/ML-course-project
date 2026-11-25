"""Synthetic CPU numerics, selection, failure and resume checks for Muon–AdamW."""

import copy
import io
import json
import random

import numpy as np
import pytest
import torch
from torch import nn

from nfl_muon import (MuonAdamW, matrix_lr_factor, make_muon_groups,
                      newton_schulz, NS_COEFFICIENTS)


@pytest.fixture(scope='module', autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def preserve_rng():
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[]):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


class TinyHybrid(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(7, 4)
        self.position_embed = nn.Parameter(torch.zeros(5, 4))
        self.hidden = nn.Linear(4, 8)
        self.conv = nn.Conv1d(4, 6, 3)
        self.norm = nn.LayerNorm(8)
        self.output = nn.Linear(8, 2)
        self.frozen = nn.Parameter(torch.zeros(4, 4), requires_grad=False)


def optimizer(model, **kwargs):
    groups = make_muon_groups(model, muon_lr=0.02, adamw_lr=0.003,
                              muon_weight_decay=0.1, adamw_weight_decay=0.02,
                              adamw_module_names=('output',))
    return MuonAdamW(groups, **kwargs)


def assert_tree_equal(first, second):
    if isinstance(first, torch.Tensor):
        torch.testing.assert_close(first, second, rtol=0, atol=0)
    elif isinstance(first, dict):
        assert first.keys() == second.keys()
        for key in first:
            assert_tree_equal(first[key], second[key])
    elif isinstance(first, (tuple, list)):
        assert type(first) is type(second) and len(first) == len(second)
        for a, b in zip(first, second, strict=True):
            assert_tree_equal(a, b)
    else:
        assert first == second


def rng_snapshot():
    return random.getstate(), np.random.get_state(), torch.get_rng_state().clone()


def assert_rng_equal(before):
    python_state, numpy_state, torch_state = before
    assert random.getstate() == python_state
    current_numpy = np.random.get_state()
    assert current_numpy[0] == numpy_state[0]
    np.testing.assert_array_equal(current_numpy[1], numpy_state[1])
    assert current_numpy[2:] == numpy_state[2:]
    torch.testing.assert_close(torch.get_rng_state(), torch_state, rtol=0, atol=0)


def bf16_polynomial_reference(matrix, steps=5):
    # Direct FP32 Frobenius normalization, not the implementation's max-abs
    # normalization. Constants and arithmetic are spelled out independently.
    value = (matrix / matrix.norm().clamp_min(1e-7)).bfloat16()
    transpose = value.shape[0] > value.shape[1]
    if transpose:
        value = value.T
    for _ in range(steps):
        gram = value @ value.T
        polynomial = -4.7750 * gram + 2.0315 * (gram @ gram)
        value = 3.4445 * value + polynomial @ value
    return (value.T if transpose else value).float()


def test_selection_is_exhaustive_hidden_matrices_only_and_explicit_heads():
    model = TinyHybrid()
    opt = optimizer(model)
    groups = {group['name']: group for group in opt.param_groups}
    assert groups['muon']['param_names'] == ['hidden.weight', 'conv.weight']
    assert set(groups['adamw']['param_names']) == {
        'position_embed', 'embedding.weight', 'hidden.bias', 'conv.bias',
        'norm.weight', 'norm.bias', 'output.weight', 'output.bias',
    }
    identities = [id(parameter) for group in opt.param_groups for parameter in group['params']]
    assert len(identities) == len(set(identities))
    assert set(identities) == {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    conditions = opt.conditions()
    json.dumps(conditions, allow_nan=False)
    assert conditions['groups'][0]['effective_lrs'][0] == pytest.approx(0.02 * 2**0.5)
    assert conditions['groups'][0]['effective_lrs'][1] == 0.02
    assert conditions['groups'][0]['param_shapes'] == [[8, 4], [6, 4, 3]]


def test_tied_output_or_embedding_aliases_are_kept_on_adamw():
    model = TinyHybrid()
    model.output.weight = model.hidden.weight
    opt = optimizer(model)
    locations = [group['name'] for group in opt.param_groups
                 for parameter in group['params'] if parameter is model.hidden.weight]
    assert locations == ['adamw']
    model.hidden.weight = model.embedding.weight
    opt = optimizer(model)
    locations = [group['name'] for group in opt.param_groups
                 for parameter in group['params'] if parameter is model.embedding.weight]
    assert locations == ['adamw']


def test_output_module_alias_and_nested_embeddingbag_are_excluded():
    model = TinyHybrid()
    model.head_alias = model.output
    model.lookup = nn.Sequential(nn.EmbeddingBag(9, 4))
    groups = make_muon_groups(model, muon_lr=0.02, adamw_lr=0.003,
                              muon_weight_decay=0, adamw_weight_decay=0,
                              adamw_module_names=('head_alias',))
    adamw_parameters = {id(parameter) for group in groups if not group['use_muon']
                        for parameter in group['params']}
    assert id(model.output.weight) in adamw_parameters
    assert id(model.lookup[0].weight) in adamw_parameters
    identities = [id(parameter) for group in groups for parameter in group['params']]
    assert len(identities) == len(set(identities))


@pytest.mark.parametrize('excluded', [(), ('absent_output',), 'output'])
def test_exclusions_must_be_explicit_and_valid(excluded):
    with pytest.raises(ValueError):
        make_muon_groups(TinyHybrid(), muon_lr=0.02, adamw_lr=0.003,
                         muon_weight_decay=0, adamw_weight_decay=0,
                         adamw_module_names=excluded)


@pytest.mark.parametrize('shape', [(4, 8), (8, 4), (6, 6), (1, 5), (5, 1)])
@pytest.mark.parametrize('dtype', ['float32', 'bfloat16'])
def test_orthogonalization_shape_spectrum_transpose_and_approximate_gram(shape, dtype):
    generator = torch.Generator().manual_seed(77)
    rows, columns = shape
    # Equal nonzero singular values give a scalar Gram, not an exact unit Gram.
    tall = torch.randn(max(shape), min(shape), generator=generator)
    basis = torch.linalg.qr(tall).Q
    matrix = basis.T if rows <= columns else basis
    before = matrix.clone()
    output = newton_schulz(matrix, dtype=dtype)
    assert output.shape == matrix.shape and output.dtype == torch.float32
    assert torch.isfinite(output).all()
    torch.testing.assert_close(matrix, before, rtol=0, atol=0)
    singular = torch.linalg.svdvals(output)
    assert float(singular.min()) > 0.5 and float(singular.max()) < 1.5
    gram = output @ output.T if rows <= columns else output.T @ output
    scalar_gram = torch.eye(min(shape)) * gram.diag().mean()
    tolerance = 0.03 if dtype == 'bfloat16' else 2e-5
    if dtype == 'float32':
        torch.testing.assert_close(gram, scalar_gram, rtol=tolerance, atol=tolerance)
        scalar = 1 / min(shape)**0.5
        for _ in range(5):
            scalar = 3.4445 * scalar - 4.7750 * scalar**3 + 2.0315 * scalar**5
        torch.testing.assert_close(singular, torch.full_like(singular, scalar),
                                   rtol=2e-5, atol=2e-5)
    else:
        # Spectrum spread is allowed only when independently reproduced by
        # the declared BF16 polynomial; dropping the equal-Gram test alone
        # would not establish correct approximate orthogonalization.
        torch.testing.assert_close(output, bf16_polynomial_reference(matrix), rtol=0, atol=0)
    # BF16 roundoff is amplified by the optimized polynomial: singular values
    # need not remain equal. Check the polar direction separately from scale.
    left, _, right = torch.linalg.svd(output, full_matrices=False)
    torch.testing.assert_close(left @ right, matrix, rtol=tolerance, atol=tolerance)
    transposed = newton_schulz(matrix.T, dtype=dtype).T
    torch.testing.assert_close(output, transposed, rtol=tolerance, atol=tolerance)


def test_five_iterations_match_independent_scalar_polynomial_and_preserve_rank():
    matrix = torch.eye(4)
    scalar = 1 / 2
    assert NS_COEFFICIENTS == (3.4445, -4.7750, 2.0315)
    for _ in range(5):
        scalar = 3.4445 * scalar - 4.7750 * scalar**3 + 2.0315 * scalar**5
    torch.testing.assert_close(newton_schulz(matrix), torch.eye(4) * scalar, rtol=2e-6, atol=2e-6)
    deficient = torch.zeros(4, 8)
    deficient[0, 0] = 3
    output = newton_schulz(deficient)
    assert torch.count_nonzero(output) == 1
    torch.testing.assert_close(newton_schulz(torch.zeros(2, 3)), torch.zeros(2, 3), rtol=0, atol=0)


@pytest.mark.parametrize('shape', [(3, 7), (7, 3), (5, 5)])
@pytest.mark.parametrize('steps', [1, 3, 5])
def test_fp32_matches_independent_fp64_singular_value_polynomial(shape, steps):
    generator = torch.Generator().manual_seed(173)
    rank = min(shape)
    left = torch.linalg.qr(torch.randn(shape[0], rank, generator=generator, dtype=torch.float64)).Q
    right = torch.linalg.qr(torch.randn(shape[1], rank, generator=generator, dtype=torch.float64)).Q
    matrix = (left @ torch.diag(torch.linspace(0.2, 1.0, rank, dtype=torch.float64)) @ right.T).float()
    # Work through the singular values in FP64, independently of Gram-matrix
    # multiplication, transpose policy, normalization and production constants.
    u, singular, vh = torch.linalg.svd(matrix.double(), full_matrices=False)
    singular /= singular.norm()
    for _ in range(steps):
        singular = 3.4445 * singular - 4.7750 * singular**3 + 2.0315 * singular**5
    expected = (u @ torch.diag(singular) @ vh).float()
    torch.testing.assert_close(newton_schulz(matrix, steps=steps), expected, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize('shape', [(7, 13), (13, 7), (6, 6)])
@pytest.mark.parametrize('steps', [1, 5])
def test_bfloat16_matches_declared_polynomial_association_and_fp32_normalization(shape, steps):
    generator = torch.Generator().manual_seed(27)
    matrix = torch.randn(shape, generator=generator)
    torch.testing.assert_close(newton_schulz(matrix, steps=steps, dtype='bfloat16'),
                               bf16_polynomial_reference(matrix, steps), rtol=0, atol=0)


def test_fp32_orthogonalization_is_not_changed_by_callers_autocast():
    matrix = torch.randn(3, 7, generator=torch.Generator().manual_seed(13))
    expected = newton_schulz(matrix)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        actual = newton_schulz(matrix)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_large_finite_matrix_normalization_and_small_values_are_safe():
    matrix = torch.tensor([[1.0, 2.0, -3.0], [4.0, -5.0, 6.0]])
    huge = matrix * 1e36
    torch.testing.assert_close(newton_schulz(huge), newton_schulz(matrix), rtol=5e-5, atol=5e-5)
    assert torch.isfinite(newton_schulz(matrix * 1e-35)).all()


@pytest.mark.parametrize('magnitude', [1e-39, 1e-40, 1e-44])
@pytest.mark.parametrize('dtype', ['float32', 'bfloat16'])
def test_subnormal_normalization_preserves_representable_nonzero_updates(magnitude, dtype):
    matrix = torch.tensor([[magnitude, 0.0], [0.0, 2 * magnitude]])
    # A single iteration is linear to representable precision here. FP64
    # division avoids the reciprocal-overflow bug in the original FP32 clamp.
    normalized = (matrix.double() / 1e-7).float()
    expected = 3.4445 * (normalized.bfloat16() if dtype == 'bfloat16' else normalized)
    output = newton_schulz(matrix, steps=1, dtype=dtype)
    assert torch.count_nonzero(output) == 2
    torch.testing.assert_close(output, expected.float(), rtol=2e-6 if dtype == 'float32' else 0, atol=0)


@pytest.mark.parametrize('matrix,kwargs', [
    (torch.ones(3), {}), (torch.empty(0, 4), {}), (torch.ones(2, 3, dtype=torch.int64), {}),
    (torch.full((2, 3), float('nan')), {}), (torch.full((2, 3), float('inf')), {}),
    (torch.ones(2, 3), {'steps': 0}), (torch.ones(2, 3), {'dtype': 'float16'}),
])
def test_invalid_orthogonalization_inputs_fail(matrix, kwargs):
    with pytest.raises(ValueError):
        newton_schulz(matrix, **kwargs)


def test_fan_ratio_uses_flattened_original_shape():
    assert matrix_lr_factor((8, 2)) == 2
    assert matrix_lr_factor((2, 8)) == 1
    assert matrix_lr_factor((24, 2, 3)) == 2
    assert matrix_lr_factor((24, 2, 3), 'match_rms_adamw') == pytest.approx(0.2 * 24**0.5)
    with pytest.raises(ValueError):
        matrix_lr_factor((4, 4), 'unknown')


@pytest.mark.parametrize('nesterov', [False, True])
def test_momentum_update_is_exact_nonmutating_gradient_and_decay_uses_base_lr(nesterov):
    parameter = nn.Parameter(torch.ones(8, 2))
    opt = MuonAdamW([{'params': [parameter], 'use_muon': True, 'lr': 0.02, 'weight_decay': 0.2}],
                    momentum=0.7, nesterov=nesterov)
    buffer = torch.zeros_like(parameter)
    generator = torch.Generator().manual_seed(4)
    for _ in range(3):
        gradient = torch.randn(parameter.shape, generator=generator)
        parameter.grad = gradient.clone()
        buffer.lerp_(gradient, 0.3)
        direction = gradient.lerp(buffer, 0.7) if nesterov else buffer
        expected = parameter.detach() * (1 - 0.02 * 0.2)
        expected -= 0.02 * 2 * newton_schulz(direction)
        opt.step()
        torch.testing.assert_close(parameter, expected, rtol=0, atol=0)
        torch.testing.assert_close(parameter.grad, gradient, rtol=0, atol=0)
        torch.testing.assert_close(opt.state[parameter]['momentum_buffer'], buffer, rtol=0, atol=0)


def test_flattened_conv_weight_uses_one_matrix():
    parameter = nn.Parameter(torch.zeros(8, 2, 3))
    gradient = torch.arange(48, dtype=torch.float32).reshape_as(parameter) / 48
    parameter.grad = gradient.clone()
    opt = MuonAdamW([{'params': [parameter], 'use_muon': True, 'lr': 0.02, 'weight_decay': 0}], momentum=0)
    expected = -0.02 * matrix_lr_factor(parameter.shape) * newton_schulz(gradient.flatten(1)).reshape_as(parameter)
    opt.step()
    torch.testing.assert_close(parameter, expected, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize('betas,eps', [((0.8, 0.95), 1e-8), ((0.0, 0.0), 1e-4),
                                      ((0.9, 0.999), 1e-8)])
def test_adamw_branch_matches_torch_adamw_with_missing_and_zero_gradients(betas, eps):
    generator = torch.Generator().manual_seed(11)
    first = nn.Parameter(torch.randn(3, 4, generator=generator))
    second = nn.Parameter(first.detach().clone())
    options = dict(lr=0.003, weight_decay=0.2, betas=betas, eps=eps)
    hybrid = MuonAdamW([{'params': [first], 'use_muon': False, 'lr': options['lr'],
                         'weight_decay': options['weight_decay']}], betas=options['betas'], eps=options['eps'])
    native = torch.optim.AdamW([second], **options, foreach=False)
    for index in range(7):
        gradient = None if index == 3 else torch.zeros_like(first) if index == 4 else torch.randn(first.shape, generator=generator)
        first.grad = gradient.clone() if gradient is not None else None
        second.grad = gradient.clone() if gradient is not None else None
        hybrid.step()
        native.step()
        torch.testing.assert_close(first, second, rtol=1e-6, atol=1e-7)
        assert hybrid.state[first]['step'] == int(native.state[second]['step'])
        for name in ('exp_avg', 'exp_avg_sq'):
            torch.testing.assert_close(hybrid.state[first][name], native.state[second][name], rtol=0, atol=0)
    assert hybrid.state[first]['step'] == 6


def test_none_gradient_skips_state_and_decay_zero_gradient_still_decays():
    parameter = nn.Parameter(torch.ones(3, 4))
    opt = MuonAdamW([{'params': [parameter], 'use_muon': True, 'lr': 0.02, 'weight_decay': 0.2}])
    opt.step()
    assert not opt.state and torch.equal(parameter, torch.ones(3, 4))
    parameter.grad = torch.zeros_like(parameter)
    opt.step()
    torch.testing.assert_close(parameter, torch.full((3, 4), 0.996), rtol=0, atol=0)
    assert 'momentum_buffer' in opt.state[parameter]


def test_finite_but_extreme_adamw_gradient_exposes_moment_overflow():
    parameter = nn.Parameter(torch.ones(2, 3))
    parameter.grad = torch.full_like(parameter, 1e30)
    opt = MuonAdamW([{'params': [parameter], 'use_muon': False, 'lr': 0.003, 'weight_decay': 0.2}])
    before = parameter.detach().clone()
    with pytest.raises(FloatingPointError, match='moment overflow'):
        opt.step()
    torch.testing.assert_close(parameter, before, rtol=0, atol=0)
    assert not opt.state


@pytest.mark.parametrize('warm_state', [False, True])
@pytest.mark.parametrize('first_uses_muon', [False, True])
@pytest.mark.parametrize('bad_gradient', ['nan', 'inf', '-inf', 'sparse'])
def test_preflight_invalid_gradient_does_not_partially_update(bad_gradient, first_uses_muon, warm_state):
    first, second = nn.Parameter(torch.ones(2, 3)), nn.Parameter(torch.ones(2, 3))
    opt = MuonAdamW([{'params': [first], 'use_muon': first_uses_muon, 'lr': 0.02, 'weight_decay': 0.1},
                     {'params': [second], 'use_muon': not first_uses_muon, 'lr': 0.003, 'weight_decay': 0.2}])
    if warm_state:
        first.grad, second.grad = torch.ones_like(first), torch.ones_like(second)
        opt.step()
    first.grad = torch.ones_like(first)
    if bad_gradient != 'sparse':
        second.grad = torch.full_like(second, float(bad_gradient))
    else:
        second.grad = torch.sparse_coo_tensor([[0], [1]], [1.0], second.shape)
    before = [first.detach().clone(), second.detach().clone()]
    state = copy.deepcopy(opt.state_dict())
    with pytest.raises((ValueError, FloatingPointError)):
        opt.step()
    assert_tree_equal([first, second], before)
    assert_tree_equal(opt.state_dict(), state)


@pytest.mark.parametrize('warm_state', [False, True])
@pytest.mark.parametrize('reverse_groups', [False, True])
def test_moment_overflow_rejects_all_groups_and_state_changes(warm_state, reverse_groups):
    matrix, vector = nn.Parameter(torch.ones(2, 3)), nn.Parameter(torch.ones(3))
    groups = [{'params': [matrix], 'use_muon': True, 'lr': 0.02, 'weight_decay': 0.1},
              {'params': [vector], 'use_muon': False, 'lr': 0.003, 'weight_decay': 0.2}]
    opt = MuonAdamW(groups[::-1] if reverse_groups else groups)
    if warm_state:
        matrix.grad, vector.grad = torch.ones_like(matrix), torch.ones_like(vector)
        opt.step()
    matrix.grad = torch.ones_like(matrix)
    vector.grad = torch.full_like(vector, 1e30)
    parameters = [matrix.detach().clone(), vector.detach().clone()]
    state = copy.deepcopy(opt.state_dict())
    gradients = [matrix.grad.clone(), vector.grad.clone()]
    with pytest.raises(FloatingPointError, match='moment overflow'):
        opt.step()
    assert_tree_equal([matrix, vector], parameters)
    assert_tree_equal(opt.state_dict(), state)
    assert_tree_equal([matrix.grad, vector.grad], gradients)


def test_parameter_overflow_rejects_entire_step():
    first, second = nn.Parameter(torch.ones(2, 3)), nn.Parameter(torch.full((3,), 3e38))
    opt = MuonAdamW([{'params': [first], 'use_muon': True, 'lr': 0.02, 'weight_decay': 0},
                     {'params': [second], 'use_muon': False, 'lr': 3e38, 'weight_decay': 0}])
    first.grad, second.grad = torch.ones_like(first), -torch.ones_like(second)
    before = [first.detach().clone(), second.detach().clone()]
    with pytest.raises(FloatingPointError, match='Parameter update overflow'):
        opt.step()
    assert_tree_equal([first, second], before)
    assert not opt.state


@pytest.mark.parametrize('dtype', ['float32', 'bfloat16'])
def test_hybrid_state_round_trip_resumes_exactly_and_preserves_rng(dtype):
    torch.manual_seed(17)
    uninterrupted = TinyHybrid()
    rng_before = rng_snapshot()
    opt = optimizer(uninterrupted, ns_dtype=dtype)
    generator = torch.Generator().manual_seed(19)
    assert_rng_equal(rng_before)

    def assign(model, values):
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                parameter.grad = values[name].clone() if values[name] is not None else None

    def gradients(model, index):
        return {name: None if name == 'hidden.bias' and index % 3 == 0 else
                torch.randn(parameter.shape, generator=generator)
                for name, parameter in model.named_parameters() if parameter.requires_grad}

    for index in range(3):
        assign(uninterrupted, gradients(uninterrupted, index))
        opt.step()
    assert_rng_equal(rng_before)
    snapshot = io.BytesIO()
    torch.save({'model': uninterrupted.state_dict(), 'optimizer': opt.state_dict()}, snapshot)
    snapshot.seek(0)
    checkpoint = torch.load(snapshot, weights_only=True)
    resumed = copy.deepcopy(uninterrupted)
    resumed.load_state_dict(checkpoint['model'])
    resumed_opt = optimizer(resumed, ns_dtype='float32')
    resumed_opt.load_state_dict(checkpoint['optimizer'])
    assert_tree_equal(opt.state_dict(), resumed_opt.state_dict())
    assert_rng_equal(rng_before)
    assert resumed_opt.param_groups[0]['ns_dtype'] == dtype
    for index in range(3, 7):
        values = gradients(uninterrupted, index)
        assign(uninterrupted, values)
        assign(resumed, values)
        opt.step()
        resumed_opt.step()
        assert_tree_equal(uninterrupted.state_dict(), resumed.state_dict())
        assert_tree_equal(opt.state_dict(), resumed_opt.state_dict())
        assert_rng_equal(rng_before)
    opt.zero_grad(set_to_none=True)
    resumed_opt.zero_grad(set_to_none=True)
    json.dumps(opt.conditions(), allow_nan=False)
    assert_rng_equal(rng_before)


def test_resume_refuses_different_parameter_selection_or_order():
    model = TinyHybrid()
    opt = optimizer(model)
    state = copy.deepcopy(opt.state_dict())
    state['param_groups'][0]['use_muon'] = False
    with pytest.raises(ValueError, match='selection/order'):
        opt.load_state_dict(state)
    state = copy.deepcopy(opt.state_dict())
    state['param_groups'][0]['param_names'].reverse()
    with pytest.raises(ValueError, match='selection/order'):
        opt.load_state_dict(state)


@pytest.mark.parametrize('kwargs', [{'momentum': 1.0}, {'ns_steps': 0}, {'ns_dtype': 'float16'},
                                   {'betas': (0.9, 1.0)}, {'eps': 0.0}])
def test_invalid_optimizer_options_fail(kwargs):
    with pytest.raises(ValueError):
        optimizer(TinyHybrid(), **kwargs)


@pytest.mark.parametrize('betas', [(False, 0.99), (0.9, float('nan')), (0.9, float('inf'))])
def test_invalid_per_group_betas_fail(betas):
    parameter = nn.Parameter(torch.ones(2, 3))
    with pytest.raises(ValueError):
        MuonAdamW([{'params': [parameter], 'use_muon': False, 'lr': 0.003,
                    'weight_decay': 0, 'betas': betas}])


def test_duplicate_parameters_and_missing_explicit_group_settings_fail():
    parameter = nn.Parameter(torch.ones(2, 3))
    group = {'params': [parameter], 'use_muon': True, 'lr': 0.02, 'weight_decay': 0}
    with pytest.raises(ValueError, match='exactly one'):
        MuonAdamW([group, group])
    with pytest.raises(ValueError, match='explicit'):
        MuonAdamW([{'params': [parameter], 'use_muon': True}])
    with pytest.raises(ValueError, match='FP32'):
        MuonAdamW([{**group, 'params': [nn.Parameter(torch.ones(2, 3).half())]}])


def test_closure_is_evaluated_with_gradients_enabled_and_optimizer_consumes_no_rng():
    parameter = nn.Parameter(torch.ones(3, 4))
    opt = MuonAdamW([{'params': [parameter], 'use_muon': True, 'lr': 0.02, 'weight_decay': 0}])
    state = torch.get_rng_state().clone()
    calls = []

    def closure():
        assert torch.is_grad_enabled()
        calls.append(1)
        opt.zero_grad(set_to_none=True)
        loss = parameter.square().sum()
        loss.backward()
        return loss

    loss = opt.step(closure)
    assert loss.item() == 12 and calls == [1]
    torch.testing.assert_close(torch.get_rng_state(), state, rtol=0, atol=0)
