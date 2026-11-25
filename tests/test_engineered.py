"""Bounded synthetic CPU properties; these tests provide no accuracy evidence.

Analytic Gaussian/normalization and empty-support fixtures accompany source
parity, independent controls, input gradients and one tiny optimizer update.
Two BatchNorm passes use synthetic data without optimizer updates or datasets.
Explicitly opt-in existing-cache checks take one two-play training batch and
one optimizer step per control, without validation, selection or checkpoints.
"""

import ast
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from nfl_champion import ChampionModel
from nfl_engineered import EngineeredTrajectoryModel, OUTPUT_NAMES, copy_champion_state
from nfl_exploration_common import request_mask
from nfl_leading_objectives import leading_objective
from nfl_target_interaction import entmax15


HISTORY_FIELDS = ('dynamic', 'positions', 'velocities', 'orientation')
PLAYER_FIELDS = HISTORY_FIELDS + ('static', 'player_mask', 'requested_player_mask', 'raw_motion')
SMALL = dict(hidden_dim=16, horizon=7, feature_multiplier=2, decoder_dim=4,
             layers=3, heads=4, dropout=0.)
CONTROLS = [{}, {'player_attention': False}, {'context': 'none'}, {'context': 'softmax'},
            {'ball_node': False}, {'null': False}, {'gate': False}, {'decoder': 'increments'},
            {'player_attention': False, 'context': 'none', 'ball_node': False,
             'null': False, 'gate': False}]


@pytest.fixture(scope='module', autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def isolated_cpu_rng():
    # devices=[] avoids CUDA RNG initialization; preserve the caller's CPU RNG.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20261125)
        yield


def synthetic_batch(horizon=7):
    generator = torch.Generator(device='cpu').manual_seed(139)
    normal = lambda *shape: torch.randn(*shape, generator=generator)
    player = torch.tensor([[True, True, False, True], [True, False, True, False]])
    history = torch.arange(20)[None] >= torch.tensor([[7], [12]])
    observed = player[:, :, None] & history[:, None]
    angle = normal(2, 4, 20)
    batch = {
        'dynamic': normal(2, 4, 20, 10).masked_fill(~observed[..., None], 0.),
        # Deliberately retain finite static broadcasting into padded slots.
        'static': normal(2, 4, 12),
        'player_mask': player, 'history_mask': history,
        'positions': (normal(2, 4, 20, 2) * 2 + torch.tensor([40., 20.])).masked_fill(~observed[..., None], 0.),
        'velocities': normal(2, 4, 20, 2).masked_fill(~observed[..., None], 0.),
        'orientation': torch.stack((angle.cos(), angle.sin()), -1).masked_fill(~observed[..., None], 0.),
        'raw_motion': normal(2, 4, 20, 6).masked_fill(~observed[..., None], 0.),
        'ball': torch.tensor([[50., 30.], [45., 15.]]),
        'target_mean': torch.tensor([0.7, -1.3]),
        'target_std': torch.tensor([2., 5.]),
        'requested_player_mask': torch.tensor([[True, False, False, True], [False, False, True, False]]),
        'forecast_horizon': torch.tensor([horizon, max(1, horizon - 2)]),
    }
    return batch


@pytest.fixture
def batch():
    return synthetic_batch()


def clone(batch):
    return {name: value.clone() for name, value in batch.items()}


def small_model(**controls):
    return EngineeredTrajectoryModel(**SMALL, **controls)


def assert_outputs(actual, expected, *, mask=None, exact=False):
    assert tuple(actual) == tuple(expected) == OUTPUT_NAMES
    for name in OUTPUT_NAMES:
        a, b = actual[name], expected[name]
        if mask is not None:
            a, b = a[mask], b[mask]
        if exact:
            assert torch.equal(a, b), name
        else:
            torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6, msg=name)


def nontrivial_batchnorm(model):
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, nn.BatchNorm1d):
                module.running_mean.copy_(torch.linspace(-0.2, 0.3, module.num_features))
                module.running_var.copy_(torch.linspace(0.5, 1.5, module.num_features))
                module.num_batches_tracked.fill_(17)


@pytest.mark.parametrize('default_capacity', [False, True])
def test_no_context_full_tensor_bitwise_champion_parity(default_capacity):
    config = {} if default_capacity else SMALL
    torch.manual_seed(23)
    champion = ChampionModel(**config).eval()
    nontrivial_batchnorm(champion)
    torch.manual_seed(97)
    model = EngineeredTrajectoryModel(**config, context='none').eval()
    report = copy_champion_state(model, champion)
    batch = synthetic_batch(champion.horizon)
    # Missing history can have finite values: the source's numeric CNN clock
    # must survive even though masked history gradients are detached.
    batch['dynamic'][:, :, :3] = 0.125
    with torch.no_grad():
        actual, expected = model(batch), champion(batch)
    assert_outputs(actual, expected, exact=True)
    assert report['copied_tensors'] == len(champion.state_dict())
    assert report['copied_parameter_elements'] == sum(p.numel() for p in champion.parameters())
    assert not report['checkpoint_loaded']
    assert model.dynamic_columns == tuple(range(10))
    assert model.static_columns == tuple(range(12))
    assert len(model.backbone.encoder.layers) == 3
    if default_capacity:
        assert model.hidden_dim == 256
        assert model.backbone.sequence_stem.stem.out_channels == 640
        assert model.backbone.feature_stem[0].out_channels == 64
        assert model.backbone.encoder.layers[0].linear1_w1.out_features == 1024


def test_strict_original_state_mapping_and_no_aliasing():
    # Compile ONLY the unchanged reference class bodies, never imports,
    # configuration, dataset construction, notebook execution or checkpoints.
    path = Path(__file__).resolve().parents[1] / 'research/public_solutions/code/chack3/nfl2026-1st-place-train/source.py'
    names = ('Block', 'ResBlock', 'SequenceStem', 'MyTransformerEncoderLayer',
             'MyTransformerEncoder', 'Head', 'Model')
    parsed = ast.parse(path.read_text(encoding='utf-8'))
    classes = [node for node in parsed.body if isinstance(node, ast.ClassDef) and node.name in names]
    assert tuple(node.name for node in classes) == names
    namespace = {'torch': torch, 'nn': nn, 'F': F, 'copy': copy}
    exec(compile(ast.Module(body=classes, type_ignores=[]), str(path), 'exec'), namespace)
    config = SimpleNamespace(dim1=16, dim2=4, input_dim_multiplier=2, tfm_nhead=4,
                             dim_feedforward=64, tfm_dropout=0., num_layers=3,
                             dropout0=0., dropout1=0., dropout2=0., aux_loss_weight=0.8,
                             aux_target_dim=4, static_feature_dim=12, min_var=0.001)
    original = namespace['Model'](input_dim=10, output_sequence_size=7,
                                  loss_fn=None, model_param=config).eval()
    nontrivial_batchnorm(original)
    model = small_model(context='none').eval()
    extras_before = {name: value.clone() for name, value in model.state_dict().items()
                     if not name.startswith('backbone.')}
    report = copy_champion_state(model, original)
    for name, value in original.state_dict().items():
        destination = model.state_dict()[report['name_mapping'][name]]
        assert torch.equal(value, destination)
        assert value.data_ptr() != destination.data_ptr()
    assert set(report['untouched_extra_state']) == set(extras_before)
    for name, value in extras_before.items():
        assert torch.equal(model.state_dict()[name], value)
    batch = synthetic_batch()
    # Reference masks use prefix counts; preserve finite padded static data.
    batch['player_mask'] = torch.tensor([[True, True, True, False], [True, False, False, False]])
    batch['requested_player_mask'] = batch['player_mask'].clone()
    with torch.no_grad():
        reference_output = original._Model__proc({
            'dynamic_feat': batch['dynamic'].permute(0, 3, 1, 2).contiguous(),
            'static_feat': batch['static'], 'num_player_input': batch['player_mask'].sum(1),
        })
        expected = {name: value.permute(0, 2, 3, 1).contiguous()
                    for name, value in zip(OUTPUT_NAMES, reference_output)}
        assert_outputs(model(batch), expected)


@pytest.mark.parametrize('mismatch', ['shape', 'missing', 'extra', 'dtype'])
def test_copy_schema_errors_do_not_partially_mutate(mismatch):
    model = small_model()
    champion = ChampionModel(**({**SMALL, 'hidden_dim': 32} if mismatch == 'shape' else SMALL))
    if mismatch == 'missing':
        del champion.head.head_aux_var
    elif mismatch == 'extra':
        champion.register_buffer('unexpected', torch.ones(1))
    elif mismatch == 'dtype':
        champion.double()
    snapshot = {name: value.clone() for name, value in model.state_dict().items()}
    with pytest.raises(ValueError, match='Champion state mismatch'):
        copy_champion_state(model, champion)
    for name, value in model.state_dict().items():
        assert torch.equal(value, snapshot[name])


@pytest.mark.parametrize('control', CONTROLS)
def test_all_controls_keep_identical_seeded_parameter_and_buffer_state(control):
    torch.manual_seed(101)
    expected = small_model().state_dict()
    torch.manual_seed(101)
    model = small_model(**control)
    actual = model.state_dict()
    assert actual.keys() == expected.keys()
    for name in expected:
        assert torch.equal(actual[name], expected[name]), name
    # A whole-state initialization transfer works even without matching seeds.
    torch.manual_seed(102)
    changed = small_model(**control)
    changed.load_state_dict(expected, strict=True)
    for name, value in changed.state_dict().items():
        assert torch.equal(value, expected[name]), name


@pytest.mark.parametrize('control', CONTROLS)
def test_every_control_reads_all_source_features_with_real_gradients(batch, control):
    model = small_model(**control).eval()
    batch['dynamic'].requires_grad_()
    batch['static'].requires_grad_()
    captured = {}
    handles = [model.backbone.sequence_stem.stem.register_forward_pre_hook(
        lambda module, inputs: captured.update(dynamic=inputs[0].detach().clone())),
        model.backbone.feature_stem[0].register_forward_pre_hook(
        lambda module, inputs: captured.update(static=inputs[0].detach().clone()))]
    try:
        output = model(batch)
    finally:
        for handle in handles:
            handle.remove()
    assert torch.equal(captured['dynamic'], batch['dynamic'].permute(0, 1, 3, 2).reshape(8, 10, 20))
    assert torch.equal(captured['static'], batch['static'].reshape(8, 12, 1))
    output['mean'][batch['player_mask']].square().sum().backward()
    observed = batch['player_mask'][:, :, None] & batch['history_mask'][:, None]
    assert (batch['dynamic'].grad[observed].abs().sum(0) > 0).all()
    assert (batch['static'].grad[batch['player_mask']].abs().sum(0) > 0).all()
    assert torch.count_nonzero(batch['dynamic'].grad[~observed]) == 0
    assert torch.count_nonzero(batch['static'].grad[~batch['player_mask']]) == 0


@pytest.mark.parametrize('context', ['softmax', 'entmax'])
@pytest.mark.parametrize('null', [False, True])
@pytest.mark.parametrize('gate', [False, True])
def test_singleton_empty_neighbors_zero_context_and_residual_identity(context, null, gate):
    model = small_model(context=context, ball_node=False, null=null, gate=gate).eval()
    target = torch.randn(1, 1, 16, requires_grad=True)
    active = torch.ones(1, 1, dtype=torch.bool)
    geometry = {name: torch.zeros(1, 1, 2) for name in ('positions', 'velocities', 'orientation')}
    pooled, weights = model.context_pool(target, target, geometry, active, active,
                                          context=context, null=null)
    assert torch.equal(pooled, torch.zeros_like(pooled))
    expected_weights = torch.tensor([[[0., float(null)]]])
    assert torch.equal(weights, expected_weights)
    assert torch.equal(model._fuse_context(target, pooled), target)
    pooled.sum().backward()
    assert torch.equal(target.grad, torch.zeros_like(target))
    batch = synthetic_batch()
    batch['player_mask'][:] = False
    batch['player_mask'][:, 0] = True
    batch['requested_player_mask'] = batch['player_mask'].clone()
    champion = ChampionModel(**SMALL).eval()
    copy_champion_state(model, champion)
    with torch.no_grad():
        assert_outputs(model(batch), champion(batch), mask=batch['player_mask'], exact=True)


@pytest.mark.parametrize('context', ['softmax', 'entmax'])
def test_forced_null_discards_nonzero_neighbors_exactly(context):
    model = small_model(context=context).eval()
    target = torch.randn(1, 2, 16)
    active = torch.ones(1, 2, dtype=torch.bool)
    geometry = {name: torch.zeros(1, 2, 2) for name in ('positions', 'velocities', 'orientation')}
    with torch.no_grad():
        model.context_pool.query.weight.zero_()
        model.context_pool.key.weight.zero_()
        for parameter in model.context_pool.geometry.parameters():
            parameter.zero_()
        model.context_pool.null_score.weight.zero_()
        model.context_pool.null_score.bias.fill_(1000.)
        pooled, weights = model.context_pool(target, target, geometry, active, active,
                                              context=context, null=True)
    assert torch.equal(pooled, torch.zeros_like(pooled))
    assert torch.equal(weights[..., -1], torch.ones(1, 2))
    assert torch.equal(model._fuse_context(target, pooled), target)


@pytest.mark.parametrize('context', ['softmax', 'entmax'])
def test_pool_normalization_and_masked_gradient_analytic_fixture(context):
    model = small_model()
    target = torch.tensor([[[1., -1.] * 8, [2., -2.] * 8, [9., -9.] * 8]], requires_grad=True)
    active = torch.tensor([[True, True, False]])
    geometry = {name: torch.zeros(1, 3, 2) for name in ('positions', 'velocities', 'orientation')}
    with torch.no_grad():
        model.context_pool.query.weight.zero_()
        model.context_pool.key.weight.zero_()
        for parameter in model.context_pool.geometry.parameters():
            parameter.zero_()
        model.context_pool.null_score.weight.zero_()
        model.context_pool.null_score.bias.zero_()
        model.context_pool.value.weight.copy_(torch.eye(16))
    pooled, weights = model.context_pool(target, target, geometry, active, active,
                                          context=context, null=True)
    expected = torch.tensor([[[0., 0.5, 0., 0.5], [0.5, 0., 0., 0.5], [0., 0., 0., 0.]]])
    torch.testing.assert_close(weights, expected, rtol=0, atol=1e-7)
    normalized = model.context_pool.norm(target)
    torch.testing.assert_close(pooled[:, 0], normalized[:, 1] / 2, rtol=0, atol=1e-7)
    pooled.square().sum().backward()
    assert torch.count_nonzero(target.grad[:, 2]) == 0
    assert torch.isfinite(target.grad).all()


def test_entmax_closed_form_probability_jacobian_and_poisoned_mask():
    # For two eligible logits separated by one, alpha=1.5 Entmax has
    # p=(1/2+sqrt(7)/8, 1/2-sqrt(7)/8). This differs from softmax.
    logits = torch.tensor([[1., 0., float('nan')], [7., -3., 100.]],
                          dtype=torch.float64, requires_grad=True)
    mask = torch.tensor([[True, True, False], [False, False, False]])
    probability = entmax15(logits, mask)
    expected = torch.tensor([[0.5 + math.sqrt(7) / 8,
                              0.5 - math.sqrt(7) / 8, 0.], [0., 0., 0.]],
                            dtype=torch.float64)
    torch.testing.assert_close(probability, expected, rtol=0, atol=2e-15)
    shifted = logits.detach() + 31.
    torch.testing.assert_close(entmax15(shifted, mask), expected, rtol=0, atol=2e-15)
    # dp_first/d(logit_gap)=3/(4*sqrt(7)); row sums and masked derivatives vanish.
    probability[0, 0].backward()
    derivative = 3 / (4 * math.sqrt(7))
    expected_gradient = torch.tensor([[derivative, -derivative, 0.], [0., 0., 0.]],
                                     dtype=torch.float64)
    torch.testing.assert_close(logits.grad, expected_gradient, rtol=0, atol=2e-15)
    assert torch.autograd.gradcheck(
        lambda value: entmax15(value, mask),
        (logits.detach().masked_fill(~mask, 19.).requires_grad_(),),
        eps=1e-6, atol=1e-6, rtol=1e-5,
    )
    sparse = entmax15(torch.tensor([[4., 0., -8.]], dtype=torch.float64))
    assert torch.equal(sparse, torch.tensor([[1., 0., 0.]], dtype=torch.float64))


def test_gate_known_attenuation_and_saturated_residual_limits():
    model = small_model().double()
    target = torch.full((1, 2, 16), 3., dtype=torch.float64)
    pooled = torch.full_like(target, 2.)
    with torch.no_grad():
        model.context_projection.weight.copy_(torch.eye(16, dtype=torch.float64))
        model.context_gate.weight.zero_()
        model.context_gate.bias.fill_(math.log(3.))
        torch.testing.assert_close(model._fuse_context(target, pooled),
                                   torch.full_like(target, 4.5), rtol=0, atol=1e-15)
        model.context_gate.bias.fill_(-1000.)
        assert torch.equal(model._fuse_context(target, pooled), target)
        model.context_gate.bias.fill_(1000.)
        assert torch.equal(model._fuse_context(target, pooled), target + pooled)
        model.gate = False
        assert torch.equal(model._fuse_context(target, pooled), target + pooled)


@pytest.mark.parametrize('control', [{}, {'context': 'softmax'}, {'context': 'none'},
                                   {'player_attention': False}, {'null': False}, {'ball_node': False}])
def test_eval_permutation_and_repeated_rng_independent_outputs(batch, control):
    model = small_model(**control).eval()
    order = torch.tensor([2, 3, 0, 1])
    changed = clone(batch)
    for name in PLAYER_FIELDS:
        changed[name] = changed[name][:, order]
    before_rng = torch.get_rng_state().clone()
    with torch.no_grad():
        expected = model(batch)
        repeated = model(batch)
        actual = model(changed)
    assert_outputs(repeated, expected, exact=True)
    assert_outputs(actual, {name: value[:, order] for name, value in expected.items()})
    assert torch.equal(before_rng, torch.get_rng_state())


@pytest.mark.parametrize('context', ['none', 'softmax', 'entmax'])
@pytest.mark.parametrize('training', [False, True])
def test_poison_padding_is_sanitized_and_has_zero_input_gradients(batch, context, training):
    model = small_model(context=context).train(training)
    observed = batch['player_mask'][:, :, None] & batch['history_mask'][:, None]
    clean = clone(batch)
    for name in HISTORY_FIELDS:
        clean[name] = clean[name].masked_fill(~observed[..., None], 0.)
        batch[name] = batch[name].masked_fill(~observed[..., None], float('nan')).requires_grad_()
    clean['static'] = clean['static'].masked_fill(~batch['player_mask'][..., None], 0.)
    batch['static'] = batch['static'].masked_fill(~batch['player_mask'][..., None], float('inf')).requires_grad_()
    # deepcopy ensures identical BatchNorm state before each training forward.
    comparison = copy.deepcopy(model)
    expected, actual = comparison(clean), model(batch)
    assert_outputs(actual, expected, exact=True)
    assert all(torch.isfinite(value).all() for value in actual.values())
    actual['mean'][batch['player_mask']].square().sum().backward()
    for name in HISTORY_FIELDS:
        if batch[name].grad is not None:
            assert torch.isfinite(batch[name].grad).all()
            assert torch.count_nonzero(batch[name].grad[~observed]) == 0
    assert torch.count_nonzero(batch['static'].grad[~batch['player_mask']]) == 0


def test_nonfinite_observed_data_fails_fast(batch):
    batch['dynamic'][0, 0, -1, 4] = float('nan')
    with pytest.raises(ValueError, match='Nonfinite valid observation'):
        small_model()(batch)


@pytest.mark.parametrize('control', [{'context': 'none'}, {}, {'player_attention': False}])
def test_extra_finite_padded_players_affect_no_valid_eval_output(batch, control):
    model = small_model(**control).eval()
    expanded = clone(batch)
    for name in PLAYER_FIELDS:
        value = batch[name]
        padding = torch.zeros(value.shape[0], 2, *value.shape[2:], dtype=value.dtype)
        if value.is_floating_point():
            padding.fill_(123.)
        expanded[name] = torch.cat((value, padding), 1)
    with torch.no_grad():
        expected, actual = model(batch), model(expanded)
    assert_outputs({name: value[:, :4] for name, value in actual.items()}, expected,
                   mask=batch['player_mask'])


def test_two_synthetic_batchnorm_passes_match_exact_source_normalization(batch):
    champion = ChampionModel(**SMALL).train()
    model = small_model(context='none').train()
    copy_champion_state(model, champion)
    initial = model.backbone.feature_stem[1].running_mean.clone()
    for pass_index in range(2):
        current = clone(batch)
        current['static'][~current['player_mask']] = 7. + pass_index
        normalization = champion.feature_stem[1]
        old_mean = normalization.running_mean.clone()
        old_var = normalization.running_var.clone()
        with torch.no_grad():
            features = champion.feature_stem[0](current['static'].reshape(8, 12, 1))
            expected_mean = (1 - normalization.momentum) * old_mean + normalization.momentum * features.mean((0, 2))
            expected_var = (1 - normalization.momentum) * old_var + normalization.momentum * features.var((0, 2), unbiased=True)
            expected, actual = champion(current), model(current)
        assert_outputs(actual, expected, exact=True)
        torch.testing.assert_close(normalization.running_mean, expected_mean, rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(normalization.running_var, expected_var, rtol=1e-6, atol=1e-7)
        for name, value in champion.state_dict().items():
            assert torch.equal(model.backbone.state_dict()[name], value), name
    assert not torch.equal(initial, model.backbone.feature_stem[1].running_mean)
    assert model.backbone.feature_stem[1].num_batches_tracked.item() == 2
    # Counterexample: training source normalization genuinely depends on pads.
    changed = clone(batch)
    changed['static'][~changed['player_mask']] = -11.
    with torch.no_grad():
        finite_pad = model(batch)['mean']
        different_pad = model(changed)['mean']
    assert not torch.allclose(finite_pad[batch['player_mask']], different_pad[batch['player_mask']])


def test_one_history_encode_and_at_most_one_pool_per_forward(batch):
    model = small_model().eval()
    calls = {'history': 0, 'pool': 0, 'transformer': 0}
    def counter(name):
        def count(module, inputs):
            calls[name] += 1
        return count
    handles = [model.backbone.sequence_stem.register_forward_pre_hook(counter('history')),
               model.context_pool.register_forward_pre_hook(counter('pool')),
               model.backbone.encoder.register_forward_pre_hook(counter('transformer'))]
    try:
        with torch.no_grad():
            model(batch)
        assert calls == {'history': 1, 'pool': 1, 'transformer': 1}
        calls.update(history=0, pool=0, transformer=0)
        model.context = 'none'
        model.player_attention = False
        with torch.no_grad():
            model(batch)
        assert calls == {'history': 1, 'pool': 0, 'transformer': 0}
    finally:
        for handle in handles:
            handle.remove()


@pytest.mark.parametrize('control', [{'player_attention': False}, {'context': 'none'},
                                   {'context': 'entmax'}, {'ball_node': False},
                                   {'null': False}, {'gate': False}, {'decoder': 'increments'}])
def test_controls_change_actual_predictions_with_identical_weights(batch, control):
    baseline = small_model(context='softmax').eval()
    # Deliberately strong deterministic score fixture distinguishes entmax
    # support and softmax probabilities, instead of relying on initialization.
    with torch.no_grad():
        baseline.context_pool.query.weight.zero_()
        baseline.context_pool.key.weight.zero_()
        for parameter in baseline.context_pool.geometry.parameters():
            parameter.zero_()
        baseline.context_pool.null_score.weight.zero_()
        baseline.context_pool.null_score.bias.fill_(1.)
        baseline.context_projection.weight.copy_(torch.eye(16))
        baseline.context_gate.weight.zero_()
        baseline.context_gate.bias.zero_()
    alternative = small_model(**{'context': 'softmax', **control}).eval()
    alternative.load_state_dict(baseline.state_dict(), strict=True)
    with torch.no_grad():
        expected = baseline(batch)['mean'][batch['player_mask']]
        actual = alternative(batch)['mean'][batch['player_mask']]
    assert torch.isfinite(actual).all()
    assert not torch.allclose(actual, expected, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize('ball_node', [False, True])
def test_ball_node_controls_only_extra_explicit_geometry_route(batch, ball_node):
    model = small_model(context='softmax', ball_node=ball_node).eval()
    batch['ball'].requires_grad_()
    output = model(batch)
    output['mean'][batch['player_mask']].square().sum().backward()
    if ball_node:
        assert batch['ball'].grad is not None and batch['ball'].grad.abs().sum() > 0
    else:
        assert batch['ball'].grad is None or torch.count_nonzero(batch['ball'].grad) == 0
    # All ball/receiver source features still affect the ball-node-off control.
    changed = clone(batch)
    changed['dynamic'][..., 4:8] += 3.
    changed['static'][..., 8:10] += 3.
    with torch.no_grad():
        actual = model(changed)['mean'][batch['player_mask']]
    assert not torch.allclose(actual, output['mean'][batch['player_mask']])


def test_forward_filters_labels_and_uses_request_metadata_only(batch):
    class LabelTrap(dict):
        def __getitem__(self, name):
            if name in ('target', 'target_mask', 'auxiliary_target', 'auxiliary_mask'):
                raise AssertionError(f'Forward accessed {name}')
            return super().__getitem__(name)
    model = small_model().eval()
    trap = LabelTrap(batch)
    trap.update(target=None, target_mask=None, auxiliary_target=None, auxiliary_mask=None)
    changed = clone(batch)
    changed['requested_player_mask'] = batch['player_mask'].clone()
    changed['forecast_horizon'][:] = 1
    with torch.no_grad():
        expected = model(batch)
        assert_outputs(model(trap), expected, exact=True)
        assert_outputs(model(changed), expected, exact=True)
    changed['requested_player_mask'][0, 2] = True
    with pytest.raises(ValueError, match='observed real players'):
        model(changed)


def test_increment_decoder_analytic_physical_center_once_with_cpu_autocast(batch):
    increments = small_model(context='none', decoder='increments').eval()
    with torch.no_grad():
        increments.backbone.head.head_mu[0].weight.zero_()
        increments.backbone.head.head_mu[0].bias.copy_(torch.tensor([1.5, -2.]))
    direct = small_model(context='none').eval()
    direct.load_state_dict(increments.state_dict(), strict=True)
    with torch.no_grad(), torch.autocast(device_type='cpu', dtype=torch.bfloat16):
        cumulative, point = increments(batch), direct(batch)
    clock = torch.arange(1, 8, dtype=torch.float32)[:, None]
    expected_displacement = clock * torch.tensor([3., -10.])
    assert cumulative['mean'].dtype == torch.float32
    physical = cumulative['mean'] * batch['target_std'] + batch['target_mean']
    # Center/divide/multiply/restore can round by a few FP32 units even when
    # steps and cumsum are exact. Bound the yard reconstruction by precision.
    epsilon = torch.finfo(torch.float32).eps
    torch.testing.assert_close(physical, expected_displacement.expand_as(physical),
                               rtol=2 * epsilon, atol=2 * epsilon)
    expected_normalized = (expected_displacement - torch.tensor([0.7, -1.3])) / torch.tensor([2., 5.])
    torch.testing.assert_close(cumulative['mean'], expected_normalized.expand_as(cumulative['mean']), rtol=0, atol=1e-6)
    # Counterexample: cumsum of centered normalized predictions centers each
    # step, and therefore cannot give the requested physical displacement.
    wrong = point['mean'].float().cumsum(2) * batch['target_std'] + batch['target_mean']
    assert not torch.allclose(wrong, physical)
    for name in OUTPUT_NAMES[1:]:
        assert torch.equal(cumulative[name], point[name])


def test_source_gaussian_weights_independent_masks_and_zero_masked_label_gradient(batch):
    shape = (2, 4, 7)
    primary_mask = request_mask(batch, 7)
    auxiliary_mask = primary_mask.clone()
    auxiliary_mask[:, :, 1::2] = False
    output = {
        'mean': torch.zeros(*shape, 2, requires_grad=True),
        'raw_variance': torch.full((*shape, 2), math.log(math.expm1(1.999)), requires_grad=True),
        'auxiliary_mean': torch.zeros(*shape, 4, requires_grad=True),
        'auxiliary_raw_variance': torch.full((*shape, 4), math.log(math.expm1(2.999)), requires_grad=True),
    }
    supervised = {**batch,
                  'target': torch.full((*shape, 2), 2.).masked_fill(~primary_mask[..., None], float('nan')).requires_grad_(),
                  'target_mask': primary_mask,
                  'auxiliary_target': torch.full((*shape, 4), 1.).masked_fill(~auxiliary_mask[..., None], float('nan')).requires_grad_(),
                  'auxiliary_mask': auxiliary_mask}
    loss = leading_objective(output, supervised, kind='gaussian')['loss']
    expected = 0.2 * 0.5 * (math.log(2.) + 4. / 2.) + 0.8 * 0.5 * (math.log(3.) + 1. / 3.)
    torch.testing.assert_close(loss, torch.tensor(expected), rtol=1e-6, atol=1e-7)
    loss.backward()
    for name, mask in (('mean', primary_mask), ('raw_variance', primary_mask),
                       ('auxiliary_mean', auxiliary_mask), ('auxiliary_raw_variance', auxiliary_mask)):
        assert torch.count_nonzero(output[name].grad[~mask]) == 0
        assert torch.isfinite(output[name].grad).all()
    assert torch.count_nonzero(supervised['target'].grad[~primary_mask]) == 0
    assert torch.count_nonzero(supervised['auxiliary_target'].grad[~auxiliary_mask]) == 0


def test_exactly_one_tiny_cpu_optimizer_step_all_four_heads_and_context(batch):
    model = small_model(context='softmax').train()
    mask = request_mask(batch, 7)
    auxiliary_mask = mask.clone()
    auxiliary_mask[..., -1] = False
    generator = torch.Generator(device='cpu').manual_seed(987)
    batch.update(target=torch.randn(2, 4, 7, 2, generator=generator).masked_fill(~mask[..., None], float('nan')),
                 target_mask=mask,
                 auxiliary_target=torch.randn(2, 4, 7, 4, generator=generator).masked_fill(~auxiliary_mask[..., None], float('nan')),
                 auxiliary_mask=auxiliary_mask)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
    tracked = ('backbone.head.head_mu.0.weight', 'backbone.head.head_var.0.weight',
               'backbone.head.head_aux_mu.0.weight', 'backbone.head.head_aux_var.0.weight',
               'context_projection.weight', 'context_gate.weight', 'ball_encoder.0.weight',
               'context_pool.query.weight', 'backbone.encoder.layers.0.self_attn.in_proj_weight')
    parameters = dict(model.named_parameters())
    before = {name: parameters[name].detach().clone() for name in tracked}
    loss = leading_objective(model(batch), batch, kind='gaussian')['loss']
    assert torch.isfinite(loss)
    loss.backward()
    for parameter in model.parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all()
    for name in tracked:
        assert parameters[name].grad is not None and parameters[name].grad.abs().sum() > 0, name
    optimizer.step()
    for name in tracked:
        assert not torch.equal(parameters[name], before[name]), name
    assert all(parameter.device.type == 'cpu' for parameter in model.parameters())


def test_context_none_bypasses_all_extra_modules_and_gradients(batch):
    model = small_model(context='none').eval()
    output = model(batch)
    output['mean'][batch['player_mask']].square().sum().backward()
    for name, parameter in model.named_parameters():
        if not name.startswith('backbone.'):
            assert parameter.grad is None, name


def test_missing_or_empty_inference_requests_fail_explicitly(batch):
    model = small_model().eval()
    missing = clone(batch)
    del missing['forecast_horizon']
    with pytest.raises(KeyError, match='forecast_horizon'):
        model(missing)
    batch['history_mask'][0] = False
    with pytest.raises(ValueError, match='observed real players'):
        model(batch)


@pytest.fixture(scope='module')
def existing_cache_batch():
    """Two numerically sorted training plays; cache is verified and read-only."""
    if os.environ.get('NFL_ENGINEERING_EXISTING_CACHE') != '1':
        pytest.skip('Existing-cache optimizer checks require explicit opt-in')
    from nfl_leading_dataset import LeadingPlayDataset, leading_collate
    from nfl_reference_predict import SOURCE, SOURCE_SHA256, _load_reference

    root = Path(__file__).resolve().parents[1]
    path = root / 'data/cache/leading_reference/data.pkl'
    manifest_path = path.with_name('manifest.json')
    manifest = json.loads(manifest_path.read_text())
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    assert digest.hexdigest() == manifest['cache_sha256']
    assert path.stat().st_size == manifest['cache_bytes']
    with path.open('rb') as stream:
        cache = pickle.load(stream)  # Workspace cache, verified before unpickling.
    reference, configuration = _load_reference(SOURCE)
    assert cache['source_sha256'] == manifest['source_sha256'] == SOURCE_SHA256
    assert cache['source_version'] == 13
    assert cache['source_configuration'] == json.loads(json.dumps(dict(configuration)))
    frame = cache['training']
    identities = sorted(frame.game_play_id, key=lambda name: tuple(map(int, name.split('_'))))[:2]
    assert len(identities) == 2
    selected = frame.set_index('game_play_id', drop=False).loc[identities].reset_index(drop=True)
    data = {identity: cache['data'][identity] for identity in identities}
    # Keep only the bounded subset in memory after the unavoidable pickle load.
    del cache
    dataset = LeadingPlayDataset(reference, configuration, selected, data,
                                 train=True, seed=20261125)
    batch = leading_collate([dataset[index] for index in range(2)])
    assert torch.equal(request_mask(batch, 48), batch['target_mask'])
    assert batch['target_mask'].any() and (~batch['target_mask']).any()
    observed = batch['player_mask'][:, :, None] & batch['history_mask'][:, None]
    metadata = {
        'cache_path': str(path.relative_to(root)), 'cache_sha256': digest.hexdigest(),
        'cache_bytes': path.stat().st_size, 'source_sha256': SOURCE_SHA256,
        'manifest_sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        'split': 'training', 'selection': 'First two numeric game/play identities',
        'play_ids': identities, 'seed': 20261125, 'augmentation_epoch': 0,
        'augmentation': 'Pinned source, index-seeded frame shift/rotation/reflection/translation',
        'batch_size': 2, 'player_slots': 22, 'history_capacity': 20,
        'forecast_capacity': 48, 'player_counts': batch['player_mask'].sum(1).tolist(),
        'history_lengths': batch['history_mask'].sum(1).tolist(),
        'requested_player_counts': batch['requested_player_mask'].sum(1).tolist(),
        'requested_horizons': batch['forecast_horizon'].tolist(),
        'valid_primary_frames': int(batch['target_mask'].sum()),
        'target_mean': batch['target_mean'].tolist(), 'target_std': batch['target_std'].tolist(),
        'observed_history_slots': int(observed.sum()),
        'labels_used_only_by_loss': True, 'cache_unchanged': True,
    }
    yield batch, metadata
    # Cache/manifest read-only integrity is rechecked after all optimizer cases.
    final_digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            final_digest.update(block)
    assert final_digest.hexdigest() == metadata['cache_sha256']
    assert hashlib.sha256(manifest_path.read_bytes()).hexdigest() == metadata['manifest_sha256']


def test_existing_cache_default_capacity_champion_bitwise_parity(existing_cache_batch, tmp_path):
    batch, metadata = existing_cache_batch
    champion = ChampionModel().eval()
    nontrivial_batchnorm(champion)
    model = EngineeredTrajectoryModel(context='none').eval()
    report = copy_champion_state(model, champion)
    with torch.no_grad():
        expected, actual = champion(batch), model(batch)
    assert_outputs(actual, expected, exact=True)
    (tmp_path / 'cache_parity.json').write_text(json.dumps({
        **metadata, 'hidden_dim': 256, 'feature_multiplier': 64, 'decoder_dim': 32,
        'layers': 3, 'heads': 8, 'comparison': 'Four full outputs, including padded slots',
        'maximum_absolute_difference': 0., 'checkpoint_loaded': False,
        'copied_tensors': report['copied_tensors'],
        'engineered_parameter_count': sum(parameter.numel() for parameter in model.parameters()),
    }, indent=2) + '\n')


@pytest.mark.parametrize('control', CONTROLS)
def test_existing_cache_one_optimizer_step_per_control(existing_cache_batch, control, tmp_path):
    batch, metadata = existing_cache_batch
    model = EngineeredTrajectoryModel(**{**SMALL, 'horizon': 48}, **control).train()
    supervised = dict(batch)
    mask = batch['target_mask']
    for field in ('target', 'auxiliary_target'):
        supervised[field] = batch[field].masked_fill(~mask[..., None], float('nan'))
    # Source Gaussian uses target_mask for all four learned heads when an
    # independent auxiliary_mask is absent; that adapter fallback is intentional.
    optimizer = torch.optim.RAdam(model.parameters(), lr=5e-4, weight_decay=1e-4)
    tracked = ('backbone.sequence_stem.stem.weight', 'backbone.feature_stem.0.weight',
               'backbone.head.head_mu.0.weight', 'backbone.head.head_var.0.weight',
               'backbone.head.head_aux_mu.0.weight', 'backbone.head.head_aux_var.0.weight')
    parameters = dict(model.named_parameters())
    before = {name: parameters[name].detach().clone() for name in tracked}
    output = model(supervised)
    assert all(value.shape[:3] == (2, 22, 48) and torch.isfinite(value).all()
               for value in output.values())
    loss = leading_objective(output, supervised, kind='gaussian')['loss']
    assert torch.isfinite(loss)
    loss.backward()
    gradient_norms = {name: float(parameter.grad.detach().norm())
                      for name, parameter in parameters.items() if parameter.grad is not None}
    assert all(torch.isfinite(parameter.grad).all()
               for parameter in model.parameters() if parameter.grad is not None)
    for name in tracked:
        assert gradient_norms[name] > 0, name
    for prefix, enabled in (
        ('backbone.encoder.', model.player_attention),
        ('context_pool.', model.context != 'none'),
        ('context_projection.', model.context != 'none'),
        ('ball_encoder.', model.context != 'none' and model.ball_node),
        ('context_gate.', model.context != 'none' and model.gate),
    ):
        norms = [norm for name, norm in gradient_norms.items() if name.startswith(prefix)]
        if enabled:
            assert norms and sum(norms) > 0, prefix
        else:
            assert not norms, prefix
    if model.context != 'none' and not model.null:
        assert all(norm == 0 for name, norm in gradient_norms.items()
                   if name.startswith('context_pool.null_score.'))
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 200., error_if_nonfinite=True)
    optimizer.step()
    assert all(parameter.device.type == 'cpu' and torch.isfinite(parameter).all()
               for parameter in model.parameters())
    assert all(not torch.equal(parameters[name], before[name]) for name in tracked)
    # Use source-compatible training BatchNorm for one bounded after-update
    # forward. A falling tiny-batch loss is neither required nor score evidence.
    with torch.no_grad():
        after_loss = leading_objective(model(supervised), supervised, kind='gaussian')['loss']
    assert torch.isfinite(after_loss)
    (tmp_path / 'cache_optimizer.json').write_text(json.dumps({
        **metadata, 'controls': {name: getattr(model, name) for name in
                                 ('player_attention', 'context', 'ball_node', 'null', 'gate', 'decoder')},
        'hidden_dim': 16, 'feature_multiplier': 2, 'decoder_dim': 4, 'layers': 3, 'heads': 4,
        'dropout': 0., 'optimizer': 'RAdam', 'learning_rate': 5e-4, 'weight_decay': 1e-4,
        'clip_norm': 200., 'optimizer_steps': 1, 'dtype': 'float32',
        'loss_recipe': '0.2 primary + 0.8 auxiliary masked Gaussian NLL, variance floor 0.001',
        'loss_before': float(loss.detach()), 'loss_after': float(after_loss),
        'gradient_norm_before_clip': float(norm), 'gradient_norms': gradient_norms,
        'updated_tracked_parameters': list(tracked),
        'parameter_count': sum(parameter.numel() for parameter in model.parameters()),
        'validation_evaluated': False, 'checkpoint_written': False, 'score_evidence': None,
    }, indent=2) + '\n')
