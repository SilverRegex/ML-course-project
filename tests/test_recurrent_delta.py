"""Masks, physical deltas and recurrence controls for the second-place reconstruction."""

import pytest
import torch

from nfl_losses import trajectory_loss
from nfl_recurrent_delta import RecurrentDeltaModel
from nfl_robust_losses import temporal_huber_loss


HISTORY = ('dynamic', 'raw_motion', 'positions', 'velocities', 'orientation')
PLAYER = HISTORY + ('static', 'player_mask')


@pytest.fixture(scope='module', autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(4)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def random_state():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2)
        yield


@pytest.fixture
def batch():
    b, p, t = 2, 4, 20
    position = torch.randn(b, p, t, 2) * 3 + torch.tensor([45., 27.])
    speed = torch.rand(b, p, t, 1) * 7 + 1
    acceleration = torch.rand(b, p, t, 1) * 3
    angle = torch.rand(b, p, t, 2) * 360
    raw = torch.cat((position, speed, acceleration, angle), dim=-1)
    history = torch.zeros(b, t, dtype=torch.bool)
    history[0, -8:] = True
    history[1, [3, 7, 12]] = True
    return {'dynamic': torch.randn(b, p, t, 10), 'static': torch.randn(b, p, 12),
            'raw_motion': raw, 'positions': position,
            'velocities': torch.cat((angle[..., :1].deg2rad().cos(),
                                     angle[..., :1].deg2rad().sin()), dim=-1) * speed,
            'orientation': torch.cat((angle[..., 1:].deg2rad().cos(),
                                      angle[..., 1:].deg2rad().sin()), dim=-1),
            'player_mask': torch.tensor([[True, True, False, True], [False, True, False, False]]),
            'history_mask': history, 'ball': torch.tensor([[55., 23.], [52., 30.]]),
            'target_mean': torch.tensor([2.5, -0.4]), 'target_std': torch.tensor([4., 2.])}


def small(**settings):
    options = dict(hidden_dim=16, layers=2, horizon=7, dropout=0.)
    options.update(settings)
    return RecurrentDeltaModel(**options)


def clone(batch):
    return {name: value.clone() for name, value in batch.items()}


def same(actual, expected, *, atol=2e-6, rtol=2e-5):
    assert set(actual) == set(expected)
    for name in actual:
        torch.testing.assert_close(actual[name], expected[name], atol=atol, rtol=rtol)


def poison(batch):
    result = clone(batch)
    observed = batch['player_mask'][:, :, None] & batch['history_mask'][:, None]
    for name in HISTORY:
        result[name] = result[name].masked_fill(~observed[..., None], float('nan'))
    result['static'] = result['static'].masked_fill(~batch['player_mask'][..., None], float('inf'))
    return result


def test_default_contract_at_22_players_and_48_future_frames(batch):
    extended = clone(batch)
    for name in PLAYER:
        original = extended[name]
        shape = (2, 18, *original.shape[2:])
        padding = torch.zeros(shape, dtype=torch.bool) if name == 'player_mask' else torch.full(shape, float('nan'))
        extended[name] = torch.cat((original, padding), dim=1)
    model = RecurrentDeltaModel().eval()
    with torch.no_grad():
        output = model(extended)
    assert set(output) == {'mean', 'raw_variance', 'auxiliary_mean', 'auxiliary_raw_variance'}
    for name, value in output.items():
        assert value.shape == (2, 22, 48, 4 if name.startswith('auxiliary') else 2)
        assert torch.isfinite(value).all()
        assert torch.count_nonzero(value[~extended['player_mask']]) == 0
    assert all(isinstance(block.temporal, torch.nn.GRU) for block in model.blocks)
    assert all(isinstance(block.spatial_cell, torch.nn.GRUCell) for block in model.blocks)
    assert isinstance(model.future_decoder, torch.nn.GRU) and not model.future_decoder.bidirectional
    assert not any(isinstance(module, (torch.nn.TransformerEncoder, torch.nn.MultiheadAttention,
                                       torch.nn.Embedding)) for module in model.modules())


@pytest.mark.parametrize('encoder,interaction,decoder,feature_source', [
    ('gru', True, 'gru', 'raw'), ('linear', True, 'gru', 'raw'),
    ('gru', False, 'linear', 'raw'), ('linear', False, 'linear', 'common'),
])
def test_control_paths_preserve_contract_and_finite_backward(batch, encoder, interaction, decoder, feature_source):
    model = small(encoder=encoder, interaction=interaction, decoder=decoder, feature_source=feature_source)
    inputs = poison(batch)
    selected = 'raw_motion' if feature_source == 'raw' else 'dynamic'
    inputs[selected].requires_grad_()
    output = model(inputs)
    mask = batch['player_mask'][:, :, None].expand(-1, -1, model.horizon).clone()
    mask[:, :, -2:] = False
    labels = {'target_mask': mask,
              'target': torch.randn(2, 4, 7, 2).masked_fill(~mask[..., None], float('nan')),
              'auxiliary_target': torch.randn(2, 4, 7, 4).masked_fill(~mask[..., None], float('nan'))}
    loss = trajectory_loss(output, labels)
    loss.backward()
    assert torch.isfinite(loss)
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
    observed = batch['player_mask'][:, :, None] & batch['history_mask'][:, None]
    assert torch.isfinite(inputs[selected].grad).all()
    assert torch.count_nonzero(inputs[selected].grad[~observed]) == 0
    assert torch.count_nonzero(inputs[selected].grad[observed]) > 0


def test_raw_fixed_scales_math_angles_and_actual_acceleration(batch):
    model = small().eval()
    raw = batch['raw_motion']
    raw[0, 0, -1] = torch.tensor([85., 1.65, 5., 2., 90., 180.])
    batch['ball'][0] = torch.tensor([110., 26.65])
    prepared, _, _, _ = model._prepare(batch)
    torch.testing.assert_close(prepared[0, 0, -1],
                               torch.tensor([1., -1., .5, .2, 0., 1., -1., 0., 1., 1.]), atol=1e-6, rtol=0)
    changed = clone(batch)
    changed['raw_motion'][0, 0, -1, 3] += 30  # Actual a, not finite-difference proxy.
    with torch.no_grad():
        original, perturbed = model(batch), model(changed)
    assert not torch.allclose(original['mean'][0, 0], perturbed['mean'][0, 0])
    circular = clone(batch)
    circular['raw_motion'][..., 4:6] += 360
    with torch.no_grad():
        same(model(circular), original)


@pytest.mark.parametrize('feature_source', ['raw', 'common'])
def test_poisoned_padding_and_added_players_are_inert(batch, feature_source):
    model = small(feature_source=feature_source).eval()
    padded = poison(batch)
    larger = clone(padded)
    for name in PLAYER:
        padding = (torch.zeros(2, 2, dtype=torch.bool) if name == 'player_mask' else
                   torch.full_like(larger[name][:, :2], float('nan')))
        larger[name] = torch.cat((larger[name], padding), dim=1)
    with torch.no_grad():
        expected, actual, extended = model(batch), model(padded), model(larger)
    same(actual, expected, atol=0, rtol=0)
    same({name: value[:, :4] for name, value in extended.items()}, expected)
    assert all(torch.count_nonzero(value[:, 4:]) == 0 for value in extended.values())


@pytest.mark.parametrize('interaction', [True, False])
def test_permutation_equivariance_and_neighbor_intervention(batch, interaction):
    model = small(interaction=interaction).eval()
    permutation = torch.tensor([2, 3, 0, 1])
    permuted = clone(batch)
    for name in PLAYER:
        permuted[name] = permuted[name][:, permutation]
    neighbor = clone(batch)
    neighbor['raw_motion'][0, 1, :, :4] += 15
    neighbor['static'][0, 1] += 5
    with torch.no_grad():
        expected, actual, changed = model(batch), model(permuted), model(neighbor)
    same(actual, {name: value[:, permutation] for name, value in expected.items()})
    assert not torch.allclose(expected['mean'][0, 1], changed['mean'][0, 1])
    if interaction:
        assert not torch.allclose(expected['mean'][0, 0], changed['mean'][0, 0])
    else:
        same({name: value[0, 0] for name, value in changed.items()},
             {name: value[0, 0] for name, value in expected.items()}, atol=0, rtol=0)
    same({name: value[1] for name, value in changed.items()},
         {name: value[1] for name, value in expected.items()}, atol=0, rtol=0)


def test_history_packing_ignores_gaps_and_encoder_control_removes_history_dependence(batch):
    right = clone(batch)
    right['history_mask'][:] = False
    right['history_mask'][:, -3:] = True
    gapped = clone(right)
    gapped['history_mask'][:] = False
    gapped['history_mask'][:, [2, 8, 16]] = True
    for name in HISTORY:
        gapped[name][:] = float('nan')
        gapped[name][:, :, [2, 8, 16]] = right[name][:, :, -3:]
    model = small().eval()
    with torch.no_grad():
        same(model(gapped), model(right), atol=0, rtol=0)
    earlier = clone(right)
    earlier['raw_motion'][0, 0, -3:-1, :4] += 10
    with torch.no_grad():
        original = model(right)
        changed = model(earlier)
    assert not torch.allclose(original['mean'][0, 0], changed['mean'][0, 0])
    linear = small(encoder='linear', interaction=False).eval()
    assert all(isinstance(block.temporal, torch.nn.Linear) for block in linear.blocks)


@pytest.mark.parametrize('decoder', ['gru', 'linear'])
def test_physical_previous_frame_deltas_accumulate_then_center_once(batch, decoder):
    model = small(decoder=decoder).eval()
    increments = torch.tensor([.2, -.3])
    with torch.no_grad():
        model.increment_head.weight.zero_()
        model.increment_head.bias.copy_(increments)
        model.raw_variance_head.weight.zero_()
        model.raw_variance_head.bias.copy_(torch.tensor([-2., .4]))
        model.auxiliary_mean_head.weight.zero_()
        model.auxiliary_mean_head.bias.copy_(torch.tensor([1., 2., 3., 4.]))
        output = model(batch)
    physical = output['mean'] * batch['target_std'] + batch['target_mean']
    expected = torch.arange(1, 8)[:, None] * increments
    torch.testing.assert_close(physical[batch['player_mask']], expected.expand(4, -1, -1), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(output['raw_variance'][batch['player_mask']],
                               torch.tensor([-2., .4]).expand(4, 7, 2), atol=0, rtol=0)
    torch.testing.assert_close(output['auxiliary_mean'][batch['player_mask']],
                               torch.tensor([1., 2., 3., 4.]).expand(4, 7, 4), atol=0, rtol=0)
    altered = clone(batch)
    altered['target_mean'] = torch.tensor([-5., 8.])
    altered['target_std'] = torch.tensor([.5, 9.])
    with torch.no_grad():
        changed = model(altered)
    restored = changed['mean'] * altered['target_std'] + altered['target_mean']
    torch.testing.assert_close(restored[batch['player_mask']], expected.expand(4, -1, -1), atol=1e-6, rtol=1e-6)


def test_empty_history_singleton_and_no_future_label_use(batch):
    empty = clone(batch)
    empty['history_mask'][0] = False
    empty['player_mask'][1] = False
    for name in HISTORY + ('static', 'ball'):
        empty[name][:] = float('nan')
    model = small().eval()
    labels = dict(batch, target=torch.full((2, 4, 7, 2), float('nan')),
                  auxiliary_target=torch.full((2, 4, 7, 4), float('inf')),
                  target_mask=torch.zeros(2, 4, 7, dtype=torch.bool))
    with torch.no_grad():
        result = model(empty)
        expected, actual = model(batch), model(labels)
    assert all(torch.isfinite(value).all() and torch.count_nonzero(value) == 0 for value in result.values())
    same(actual, expected, atol=0, rtol=0)
    singleton = {name: (value[1:2].clone() if value.ndim > 1 else value.clone())
                 for name, value in batch.items()}
    for name in PLAYER:
        singleton[name] = singleton[name][:, 1:2]
    with torch.no_grad():
        single = model(singleton)
    same({name: value[0, 0] for name, value in single.items()},
         {name: value[1, 1] for name, value in expected.items()})


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
@pytest.mark.parametrize('encoder,decoder', [('gru', 'gru'), ('linear', 'linear')])
def test_autocast_fp32_accumulation_finite_backward_strict_determinism(batch, dtype, encoder, decoder):
    model = small(encoder=encoder, decoder=decoder).train()
    inputs = poison(batch)
    inputs['raw_motion'].requires_grad_()
    mask = batch['player_mask'][:, :, None].expand(-1, -1, 7)
    labels = torch.zeros(2, 4, 7, 2)
    before = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    results, gradients = [], []
    try:
        torch.use_deterministic_algorithms(True, warn_only=False)
        for _ in range(2):
            model.zero_grad(set_to_none=True)
            inputs['raw_motion'].grad = None
            with torch.autocast('cpu', dtype=dtype):
                output = model(inputs)
                loss = temporal_huber_loss(output['mean'], labels, mask,
                                           batch['target_mean'], batch['target_std'], delta_yards=.5)
            assert output['mean'].dtype == torch.float32
            assert output['raw_variance'].dtype == dtype
            loss.backward()
            for name, parameter in model.named_parameters():
                if name.startswith(('raw_variance_head', 'auxiliary_')):
                    continue  # A pure Huber objective has no variance/auxiliary supervision.
                assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
            assert torch.isfinite(inputs['raw_motion'].grad).all()
            results.append(output['mean'].detach().clone())
            gradients.append(inputs['raw_motion'].grad.clone())
        torch.testing.assert_close(results[0], results[1], atol=0, rtol=0)
        torch.testing.assert_close(gradients[0], gradients[1], atol=0, rtol=0)
        assert torch.are_deterministic_algorithms_enabled()
    finally:
        torch.use_deterministic_algorithms(before, warn_only=warn_only)


@pytest.mark.parametrize('field', ['raw_motion', 'static', 'ball'])
def test_nonfinite_observed_inputs_fail(field, batch):
    batch[field].reshape(-1)[-1 if field == 'raw_motion' else 0] = float('nan')
    if field == 'raw_motion':
        batch[field][0, 0, -1, 3] = float('nan')
    with pytest.raises(ValueError, match='Nonfinite'):
        small()(batch)


@pytest.mark.parametrize('options', [dict(hidden_dim=0), dict(layers=0), dict(horizon=0),
                                    dict(dropout=1.), dict(encoder='transformer'),
                                    dict(interaction=1), dict(decoder='bidirectional'),
                                    dict(feature_source='inferred_acceleration')])
def test_invalid_configuration(options):
    with pytest.raises(ValueError):
        small(**options)


def test_raw_motion_required_and_mask_statistics_contract(batch):
    missing = dict(batch)
    del missing['raw_motion']
    with pytest.raises(KeyError, match='raw_motion'):
        small()(missing)
    common = small(feature_source='common').eval()
    with torch.no_grad():
        assert all(torch.isfinite(value).all() for value in common(missing).values())
    bad = clone(batch)
    bad['target_std'][0] = 0
    with pytest.raises(ValueError, match='target_std'):
        small()(bad)
    bad = clone(batch)
    bad['history_mask'] = bad['history_mask'].float()
    with pytest.raises(ValueError, match='history_mask'):
        small()(bad)
