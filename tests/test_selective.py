"""Synthetic CPU checks for one late selective pool and champion CNN decoding."""

import pytest
import torch

from nfl_champion import _Head, _ResBlock, _SequenceStem
from nfl_losses import trajectory_loss
from nfl_selective import SelectiveTrajectoryModel


HISTORY = ('dynamic', 'positions', 'velocities', 'orientation')
PLAYER_FIELDS = HISTORY + ('static', 'player_mask')
OUTPUTS = ('mean', 'raw_variance', 'auxiliary_mean', 'auxiliary_raw_variance')


@pytest.fixture(scope='module', autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def cpu_seed():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(73)
        yield


@pytest.fixture
def batch():
    angle = torch.randn(2, 4, 20)
    return {
        'dynamic': torch.randn(2, 4, 20, 10),
        'static': torch.randn(2, 4, 12),
        'player_mask': torch.tensor([[True, True, False, True], [True, False, True, False]]),
        'history_mask': torch.arange(20)[None, :] >= torch.tensor([[12], [17]]),
        'positions': torch.randn(2, 4, 20, 2) * 3 + torch.tensor([40.0, 20.0]),
        'velocities': torch.randn(2, 4, 20, 2),
        'orientation': torch.stack((angle.cos(), angle.sin()), dim=-1),
        'ball': torch.tensor([[50.0, 30.0], [45.0, 15.0]]),
        'target_mean': torch.tensor([0.3, -0.6]),
        'target_std': torch.tensor([2.0, 3.0]),
    }


def clone(batch):
    return {name: value.clone() for name, value in batch.items()}


def small_model(**overrides):
    config = dict(hidden_dim=16, horizon=7, feature_multiplier=4, decoder_dim=4)
    config.update(overrides)
    return SelectiveTrajectoryModel(**config).cpu()


def equal_outputs(actual, expected, rtol=1e-5, atol=1e-6):
    assert tuple(actual) == tuple(expected) == OUTPUTS
    for name in OUTPUTS:
        torch.testing.assert_close(actual[name], expected[name], rtol=rtol, atol=atol, msg=name)


def test_default_source_components_and_shapes(batch):
    model = SelectiveTrajectoryModel().cpu().eval()
    assert sum(parameter.numel() for parameter in model.parameters()) == 1_779_630
    assert isinstance(model.sequence_stem, _SequenceStem)
    assert isinstance(model.head, _Head)
    assert sum(isinstance(layer, _ResBlock) for layer in model.merge_layer) == 2
    assert not any(isinstance(layer, (torch.nn.GRU, torch.nn.MultiheadAttention,
                                     torch.nn.TransformerEncoder)) for layer in model.modules())
    with torch.no_grad():
        output = model(batch)
    assert tuple(output) == OUTPUTS
    for name, value in output.items():
        assert value.shape == (2, 4, 48, 4 if name.startswith('auxiliary') else 2)
        assert torch.isfinite(value).all()
        assert torch.count_nonzero(value[~batch['player_mask']]) == 0


@pytest.mark.parametrize('pool', ['entmax', 'softmax'])
def test_repeated_eval_and_player_permutation(batch, pool):
    model = small_model(pool=pool).eval()
    permutation = torch.tensor([2, 3, 0, 1])
    permuted = clone(batch)
    for name in PLAYER_FIELDS:
        permuted[name] = batch[name][:, permutation]
    with torch.no_grad():
        expected = model(batch)
        repeated = model(batch)
        actual = model(permuted)
    equal_outputs(repeated, expected, rtol=0, atol=0)
    equal_outputs(actual, {name: value[:, permutation] for name, value in expected.items()})


def test_symmetric_players_have_symmetric_predictions(batch):
    symmetric = {name: (value[:1, :2].clone() if name in PLAYER_FIELDS else value[:1].clone())
                 for name, value in batch.items() if name not in ('target_mean', 'target_std')}
    symmetric.update({name: batch[name] for name in ('target_mean', 'target_std')})
    symmetric['player_mask'][:] = True
    for name in HISTORY + ('static',):
        symmetric[name][:, 1] = symmetric[name][:, 0]
    with torch.no_grad():
        output = small_model().eval()(symmetric)
    for value in output.values():
        torch.testing.assert_close(value[:, 0], value[:, 1])


@pytest.mark.parametrize('control', [{}, {'pool': 'softmax'}, {'interaction': False},
                                   {'ball_node': False}, {'decoder': 'increments'}])
def test_poisoned_player_and_history_padding_never_changes_predictions(batch, control):
    model = small_model(**control).eval()
    poisoned = clone(batch)
    valid = batch['player_mask'][:, :, None] & batch['history_mask'][:, None, :]
    for name in HISTORY:
        poisoned[name] = poisoned[name].masked_fill(~valid[..., None], float('nan'))
    poisoned['static'] = poisoned['static'].masked_fill(~batch['player_mask'][..., None], float('inf'))
    snapshot = clone(poisoned)
    with torch.no_grad():
        expected = model(batch)
        actual = model(poisoned)
    equal_outputs(actual, expected, rtol=0, atol=0)
    for name in poisoned:
        torch.testing.assert_close(poisoned[name], snapshot[name], equal_nan=True, rtol=0, atol=0)


def test_added_padding_is_excluded_in_evaluation(batch):
    model = small_model().eval()
    extended = clone(batch)
    for name in PLAYER_FIELDS:
        shape = (2, 3) + tuple(batch[name].shape[2:])
        padding = (torch.zeros(shape, dtype=torch.bool) if name == 'player_mask'
                   else torch.full(shape, float('nan')))
        extended[name] = torch.cat((batch[name], padding), dim=1)
    with torch.no_grad():
        original = model(batch)
        actual = model(extended)
    equal_outputs({name: value[:, :4] for name, value in actual.items()}, original)
    assert all(torch.count_nonzero(value[:, 4:]) == 0 for value in actual.values())


@pytest.mark.parametrize('pool', ['entmax', 'softmax'])
def test_singleton_uses_exact_zero_null_context(batch, pool):
    singleton = clone(batch)
    singleton['player_mask'][:] = False
    singleton['player_mask'][:, 0] = True
    model = small_model(ball_node=False, pool=pool).eval()
    captured = []
    handle = model.context_pool.register_forward_hook(lambda module, inputs, outputs: captured.append(outputs))
    try:
        with torch.no_grad():
            model(singleton)
    finally:
        handle.remove()
    context, weights = captured[0]
    assert torch.count_nonzero(context) == 0
    torch.testing.assert_close(weights[:, 0, -1], torch.ones(2))
    assert torch.count_nonzero(weights[..., :-1]) == 0
    target = torch.randn_like(context)
    torch.testing.assert_close(model._fuse_context(target, context), target, rtol=0, atol=0)


def test_sparse_pool_can_choose_null_over_all_context(batch):
    model = small_model().eval()
    with torch.no_grad():
        model.context_pool.null_score.weight.zero_()
        model.context_pool.null_score.bias.fill_(100.0)
    captured = []
    handle = model.context_pool.register_forward_hook(lambda module, inputs, outputs: captured.append(outputs))
    try:
        with torch.no_grad():
            model(batch)
    finally:
        handle.remove()
    context, weights = captured[0]
    assert torch.count_nonzero(context) == 0
    torch.testing.assert_close(weights[..., -1][batch['player_mask']], torch.ones(5))


def test_exactly_one_late_pool_has_target_specific_weights(batch):
    model = small_model().eval()
    captured = []
    handle = model.context_pool.register_forward_hook(
        lambda module, inputs, outputs: captured.append((inputs[0].shape, inputs[1].shape, outputs[1])))
    try:
        with torch.no_grad():
            model(batch)
    finally:
        handle.remove()
    assert len(captured) == 1
    target_shape, nodes_shape, weights = captured[0]
    assert target_shape == (2, 4, 16) and nodes_shape == (2, 5, 16)
    assert weights.shape == (2, 4, 6)  # Four players, ball, null.
    assert torch.count_nonzero(weights[:, torch.arange(4), torch.arange(4)]) == 0
    assert not torch.allclose(weights[0, 0], weights[0, 1])
    torch.testing.assert_close(weights.sum(-1)[batch['player_mask']], torch.ones(5))


@pytest.mark.parametrize('pool', ['entmax', 'softmax'])
def test_neighbor_and_ball_influence_stays_within_play(batch, pool):
    model = small_model(pool=pool).eval()
    neighbor, ball = clone(batch), clone(batch)
    neighbor['dynamic'][0, 1] += 3.0
    neighbor['static'][0, 1] += torch.linspace(-2.0, 2.0, 12)
    neighbor['positions'][0, 1] += torch.tensor([12.0, -7.0])
    neighbor['velocities'][0, 1] += 2.0
    ball['ball'][0] += torch.tensor([20.0, -10.0])
    with torch.no_grad():
        expected = model(batch)
        neighbor_output = model(neighbor)
        ball_output = model(ball)
    assert not torch.allclose(expected['mean'][0, 0], neighbor_output['mean'][0, 0])
    assert not torch.allclose(expected['mean'][0, 0], ball_output['mean'][0, 0])
    for name in OUTPUTS:
        torch.testing.assert_close(expected[name][1], neighbor_output[name][1], rtol=0, atol=0)
        torch.testing.assert_close(expected[name][1], ball_output[name][1], rtol=0, atol=0)


def test_interaction_off_has_no_learned_neighbor_or_ball_route(batch):
    model = small_model(interaction=False).eval()
    changed = clone(batch)
    changed['dynamic'][0, 1] += 5.0
    changed['static'][0, 1] -= 4.0
    for name in ('positions', 'velocities', 'orientation', 'ball'):
        changed[name][:] = float('nan')  # Entire physical context path is inactive.
    with torch.no_grad():
        original = model(batch)
        actual = model(changed)
    for name in OUTPUTS:
        torch.testing.assert_close(original[name][0, 0], actual[name][0, 0], rtol=0, atol=0)
    assert not torch.allclose(original['mean'][0, 1], actual['mean'][0, 1])
    assert model.context_pool is None and model.ball_encoder is None and model.context_gate is None


def test_ball_node_hides_individual_ball_receiver_routes(batch):
    model = small_model().eval()
    poisoned = clone(batch)
    poisoned['dynamic'][..., 4:8] = float('nan')
    poisoned['static'][..., 8:10] = float('nan')
    with torch.no_grad():
        equal_outputs(model(poisoned), model(batch), rtol=0, atol=0)
    assert model.sequence_stem.stem.in_channels == 6
    assert model.feature_stem[0].in_channels == 10


def test_no_ball_node_restores_ten_dynamic_and_twelve_static_features(batch):
    model = small_model(ball_node=False).eval()
    explicit, features = clone(batch), clone(batch)
    explicit['ball'][:] = float('nan')
    features['dynamic'][0, 0, :, 4:8] += 3.0
    features['static'][0, 0, 8:10] += 3.0
    with torch.no_grad():
        original = model(batch)
        equal_outputs(model(explicit), original, rtol=0, atol=0)
        changed = model(features)
    assert not torch.allclose(original['mean'][0, 0], changed['mean'][0, 0])
    assert model.sequence_stem.stem.in_channels == 10
    assert model.feature_stem[0].in_channels == 12


@pytest.mark.parametrize('decoder', ['direct', 'increments'])
def test_decoder_units_and_separate_auxiliary_heads(batch, decoder):
    model = small_model(decoder=decoder).eval()
    displacement = torch.tensor([0.25, -0.5])
    auxiliary = torch.tensor([1.0, -2.0, 3.0, -4.0])
    with torch.no_grad():
        for head, bias in ((model.head.head_mu[0], displacement),
                           (model.head.head_var[0], torch.tensor([-2.0, 0.4])),
                           (model.head.head_aux_mu[0], auxiliary),
                           (model.head.head_aux_var[0], torch.tensor([-4.0, -3.0, -2.0, -1.0]))):
            head.weight.zero_()
            head.bias.copy_(bias)
        output = model(batch)
    mask = batch['player_mask']
    if decoder == 'direct':
        expected = displacement.expand(model.horizon, 2)
        physical = expected * batch['target_std'] + batch['target_mean']
    else:
        steps = torch.arange(1, model.horizon + 1)[:, None]
        physical = steps * displacement * batch['target_std']
        expected = (physical - batch['target_mean']) / batch['target_std']
    torch.testing.assert_close(output['mean'][mask], expected.expand_as(output['mean'][mask]))
    decoded = output['mean'][mask] * batch['target_std'] + batch['target_mean']
    torch.testing.assert_close(decoded, physical.expand_as(decoded))
    torch.testing.assert_close(output['auxiliary_mean'][mask], auxiliary.expand_as(output['auxiliary_mean'][mask]))
    torch.testing.assert_close(output['raw_variance'][mask], torch.tensor([-2.0, 0.4]).expand_as(output['raw_variance'][mask]))


@pytest.mark.parametrize('config', [{}, {'pool': 'softmax'}, {'interaction': False},
                                  {'ball_node': False}, {'decoder': 'increments'}, {'gate': False}])
def test_finite_common_gaussian_backward_with_poisoned_padding(batch, config):
    model = small_model(**config).train()
    valid = batch['player_mask'][:, :, None] & batch['history_mask'][:, None, :]
    for name in HISTORY:
        batch[name] = batch[name].masked_fill(~valid[..., None], float('nan')).requires_grad_()
    batch['static'] = batch['static'].masked_fill(~batch['player_mask'][..., None], float('inf')).requires_grad_()
    batch['ball'] = batch['ball'].requires_grad_()
    output = model(batch)
    assert all(torch.isfinite(value).all() for value in output.values())
    target_mask = batch['player_mask'][..., None].expand(2, 4, model.horizon)
    targets = {'target': torch.randn_like(output['mean']),
               'auxiliary_target': torch.randn_like(output['auxiliary_mean']), 'target_mask': target_mask}
    loss = 0.2 * trajectory_loss(output, targets, auxiliary_weight=4.0)
    loss.backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
    for name in HISTORY + ('static', 'ball'):
        gradient = batch[name].grad
        if gradient is None:
            assert (name in ('positions', 'velocities', 'orientation') and not model.interaction
                    or name == 'ball' and model.ball_encoder is None)
            continue
        assert torch.isfinite(gradient).all(), name
        if name in HISTORY:
            assert torch.count_nonzero(gradient[~valid]) == 0
        elif name == 'static':
            assert torch.count_nonzero(gradient[~batch['player_mask']]) == 0
    assert torch.count_nonzero(batch['dynamic'].grad[valid]) > 0
    if model.ball_node:
        assert torch.count_nonzero(batch['dynamic'].grad[..., 4:8]) == 0
        assert torch.count_nonzero(batch['static'].grad[..., 8:10]) == 0


def test_empty_samples_and_one_observed_frame_are_finite(batch):
    model = small_model().eval()
    empty = clone(batch)
    empty['history_mask'][0] = False
    empty['player_mask'][1] = False
    for name in HISTORY + ('static', 'ball'):
        empty[name][:] = float('nan')
    with torch.no_grad():
        output = model(empty)
    assert all(torch.isfinite(value).all() and torch.count_nonzero(value) == 0 for value in output.values())
    short = clone(batch)
    short['history_mask'][:] = False
    short['history_mask'][:, -1] = True
    with torch.no_grad():
        output = model(short)
    assert all(torch.isfinite(value).all() for value in output.values())


@pytest.mark.parametrize('name,value', [('history_mask', torch.ones(2, 20)),
                                     ('target_mean', torch.zeros(2, 2)),
                                     ('target_std', torch.tensor([0.0, 1.0]))])
def test_invalid_batch_contract_rejected(batch, name, value):
    batch[name] = value
    with pytest.raises(ValueError, match=name):
        small_model()(batch)


@pytest.mark.parametrize('config', [{'pool': 'missing'}, {'decoder': 'missing'},
                                  {'hidden_dim': 0}, {'interaction': 'false'}])
def test_invalid_model_configuration_rejected(config):
    with pytest.raises(ValueError):
        small_model(**config)


@pytest.mark.parametrize('control', [{'pool': 'softmax'}, {'decoder': 'increments'}])
def test_pool_and_decoder_controls_preserve_exact_seeded_initial_state(control):
    # These switches do not construct/remove modules or consume extra random
    # draws; changing seed is not necessary to compare their forward semantics.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(101)
        baseline = small_model()
        torch.manual_seed(101)
        changed = small_model(**control)
    expected, actual = baseline.state_dict(), changed.state_dict()
    assert actual.keys() == expected.keys()
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)


@pytest.mark.parametrize('control,removed_prefix', [
    ({'gate': False}, 'context_gate.'),
    ({'interaction': False}, 'context_pool.'),
])
def test_removed_module_controls_allow_exact_copy_of_common_initial_state(control, removed_prefix):
    baseline, changed = small_model(), small_model(**control)
    expected, actual = baseline.state_dict(), changed.state_dict()
    assert not any(name.startswith(removed_prefix) for name in actual)
    assert set(actual) < set(expected)
    # This is an initialization fixture, not a pretrained weight transfer. It
    # demonstrates how the parent can isolate controls without claiming that
    # equal seeds align later random draws after module removal.
    common = {name: expected[name] for name, tensor in actual.items()
              if name in expected and expected[name].shape == tensor.shape}
    assert set(common) == set(actual)
    changed.load_state_dict(common, strict=True)
    for name, tensor in changed.state_dict().items():
        torch.testing.assert_close(tensor, expected[name], rtol=0, atol=0)
