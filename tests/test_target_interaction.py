"""CPU contracts for the fourth-place-inspired target interaction reconstruction."""

import pytest
import torch
from torch.nn import functional as F

from nfl_target_interaction import TargetInteractionModel, entmax15
from nfl_losses import trajectory_loss


HISTORY_TENSORS = ('dynamic', 'positions', 'velocities', 'orientation')
PLAYER_TENSORS = HISTORY_TENSORS + ('static', 'player_mask')
OUTPUT_NAMES = ('mean', 'raw_variance', 'auxiliary_mean', 'auxiliary_raw_variance')


@pytest.fixture(scope='module', autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def seeded_cpu_rng():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(41)
        yield


@pytest.fixture
def batch():
    positions = torch.randn(2, 4, 20, 2) * 3.0 + torch.tensor([40.0, 25.0])
    velocities = torch.randn(2, 4, 20, 2) * 2.0
    angle = torch.randn(2, 4, 20)
    result = {
        'dynamic': torch.randn(2, 4, 20, 10),
        'static': torch.randn(2, 4, 12),
        'player_mask': torch.tensor([[True, True, False, True], [True, False, True, False]]),
        'history_mask': torch.zeros(2, 20, dtype=torch.bool),
        'positions': positions,
        'velocities': velocities,
        'orientation': torch.stack((angle.cos(), angle.sin()), dim=-1),
        'ball': torch.tensor([[55.0, 30.0], [35.0, 18.0]]),
        # Unbatched, unequal scales and a nonzero mean catch centering mistakes.
        'target_mean': torch.tensor([0.3, -0.6]),
        'target_std': torch.tensor([2.0, 3.0]),
    }
    result['history_mask'][0, -8:] = True
    result['history_mask'][1, -3:] = True
    return result


def clone_batch(batch):
    return {name: value.clone() for name, value in batch.items()}


def small_model(**kwargs):
    configuration = dict(hidden_dim=16, layers=4, heads=4, horizon=7, dropout=0.0)
    configuration.update(kwargs)
    return TargetInteractionModel(**configuration).cpu()


def effective_mask(batch):
    return batch['player_mask'] & batch['history_mask'].any(1, keepdim=True)


def assert_same_outputs(actual, expected, rtol=1e-5, atol=1e-6):
    assert tuple(actual) == tuple(expected) == OUTPUT_NAMES
    for name in OUTPUT_NAMES:
        torch.testing.assert_close(actual[name], expected[name], rtol=rtol, atol=atol)


def test_default_shapes_and_four_interleaved_blocks(batch):
    model = TargetInteractionModel().cpu().eval()
    assert len(model.blocks) == 4
    assert all(isinstance(block.gru, torch.nn.GRU) for block in model.blocks)
    assert all(isinstance(block.attention, torch.nn.MultiheadAttention) for block in model.blocks)
    assert not any('player_embedding' in name for name, _ in model.named_parameters())
    with torch.no_grad():
        output = model(batch)
    assert tuple(output) == OUTPUT_NAMES
    for name, value in output.items():
        assert value.shape == (2, 4, 48, 4 if name.startswith('auxiliary') else 2)
        assert torch.isfinite(value).all()
        assert value.device.type == 'cpu'
        assert torch.count_nonzero(value[~effective_mask(batch)]) == 0


@pytest.mark.parametrize('ball_node,sparse_pool', [(True, True), (True, False), (False, True)])
def test_poisoned_player_and_history_padding_is_excluded(batch, ball_node, sparse_pool):
    model = small_model(ball_node=ball_node, sparse_pool=sparse_pool).eval()
    poisoned = clone_batch(batch)
    valid = batch['player_mask'][:, :, None] & batch['history_mask'][:, None, :]
    for name in HISTORY_TENSORS:
        poisoned[name] = poisoned[name].masked_fill(~valid[..., None], float('nan'))
    poisoned['static'] = poisoned['static'].masked_fill(~batch['player_mask'][..., None], float('inf'))
    original = clone_batch(poisoned)
    with torch.no_grad():
        expected = model(batch)
        actual = model(poisoned)
    assert_same_outputs(actual, expected, rtol=0, atol=0)
    for name in poisoned:
        torch.testing.assert_close(poisoned[name], original[name], equal_nan=True, rtol=0, atol=0)


@pytest.mark.parametrize('sparse_pool', [True, False])
def test_extra_masked_players_do_not_change_valid_predictions(batch, sparse_pool):
    model = small_model(sparse_pool=sparse_pool).eval()
    extended = clone_batch(batch)
    for name in PLAYER_TENSORS:
        shape = (2, 3) + tuple(batch[name].shape[2:])
        padding = (torch.zeros(shape, dtype=torch.bool) if name == 'player_mask'
                   else torch.full(shape, float('nan')))
        extended[name] = torch.cat((batch[name], padding), dim=1)
    with torch.no_grad():
        expected = model(batch)
        actual = model(extended)
    assert_same_outputs({name: value[:, :4] for name, value in actual.items()}, expected)
    for value in actual.values():
        assert torch.isfinite(value).all()
        assert torch.count_nonzero(value[:, 4:]) == 0


@pytest.mark.parametrize('ball_node,sparse_pool', [(True, True), (False, True), (True, False)])
def test_evaluation_is_equivariant_to_player_permutation(batch, ball_node, sparse_pool):
    model = small_model(ball_node=ball_node, sparse_pool=sparse_pool).eval()
    permutation = torch.tensor([2, 3, 0, 1])
    permuted = clone_batch(batch)
    for name in PLAYER_TENSORS:
        permuted[name] = batch[name][:, permutation]
    with torch.no_grad():
        expected = model(batch)
        actual = model(permuted)
    assert_same_outputs(actual, {name: value[:, permutation] for name, value in expected.items()})


def test_short_history_and_internal_gaps_skip_missing_frames(batch):
    # The same three observations occupy a right-aligned suffix or separated
    # positions; compaction must preserve their chronological order exactly.
    right = clone_batch(batch)
    right['history_mask'][:] = False
    right['history_mask'][:, -3:] = True
    gapped = clone_batch(right)
    gapped['history_mask'][:] = False
    gapped['history_mask'][:, [2, 8, 16]] = True
    for name in HISTORY_TENSORS:
        gapped[name][:] = float('nan')
        gapped[name][:, :, [2, 8, 16]] = right[name][:, :, -3:]
    model = small_model().eval()
    with torch.no_grad():
        expected = model(right)
        actual = model(gapped)
    assert_same_outputs(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize('ball_node', [True, False])
def test_empty_history_empty_play_and_single_observation_are_finite(batch, ball_node):
    model = small_model(ball_node=ball_node).eval()
    empty = clone_batch(batch)
    empty['history_mask'][0] = False
    empty['player_mask'][1] = False
    for name in HISTORY_TENSORS + ('static', 'ball'):
        empty[name][:] = float('nan')
    with torch.no_grad():
        output = model(empty)
    for value in output.values():
        assert torch.isfinite(value).all()
        assert torch.count_nonzero(value) == 0
    single = clone_batch(batch)
    single['history_mask'][:] = False
    single['history_mask'][:, -1] = True
    with torch.no_grad():
        output = model(single)
    assert all(torch.isfinite(value).all() for value in output.values())


def test_target_pool_has_distinct_queries_and_compact_shared_context(batch):
    model = small_model().eval()
    captured = []

    def capture(module, arguments, result):
        targets, nodes = arguments[:2]
        captured.append((targets.shape, nodes.shape, result[1].detach()))

    handle = model.target_pool.register_forward_hook(capture)
    try:
        with torch.no_grad():
            model(batch)
    finally:
        handle.remove()
    assert len(captured) == 1  # Whole histories are not encoded separately per target.
    target_shape, node_shape, weights = captured[0]
    assert target_shape == (2, 4, 16)
    assert node_shape == (2, 5, 16)
    assert weights.shape == (2, 4, 5)
    torch.testing.assert_close(weights.sum(-1)[batch['player_mask']], torch.ones(5))
    assert torch.count_nonzero(weights[~batch['player_mask']]) == 0
    assert not torch.allclose(weights[0, 0], weights[0, 1])


@pytest.mark.parametrize('sparse_pool', [True, False])
def test_neighbor_and_ball_affect_target_without_cross_play_leakage(batch, sparse_pool):
    model = small_model(sparse_pool=sparse_pool).eval()
    neighbor = clone_batch(batch)
    neighbor['dynamic'][0, 1] += 3.0
    neighbor['positions'][0, 1] += torch.tensor([15.0, -5.0])
    neighbor['velocities'][0, 1] += torch.tensor([2.0, 1.0])
    neighbor['static'][0, 1, :4] += torch.tensor([1.0, -1.0, 0.0, 0.0])
    changed_ball = clone_batch(batch)
    changed_ball['ball'][0] += torch.tensor([20.0, -10.0])
    with torch.no_grad():
        original = model(batch)
        neighbor_output = model(neighbor)
        ball_output = model(changed_ball)
    assert not torch.allclose(original['mean'][0, 0], neighbor_output['mean'][0, 0])
    assert not torch.allclose(original['mean'][0, 0], ball_output['mean'][0, 0])
    for name in OUTPUT_NAMES:
        torch.testing.assert_close(original[name][1], neighbor_output[name][1], rtol=0, atol=0)
        torch.testing.assert_close(original[name][1], ball_output[name][1], rtol=0, atol=0)


def test_ball_node_omits_all_individual_ball_and_receiver_shortcuts(batch):
    model = small_model(ball_node=True).eval()
    hidden_ball_features = clone_batch(batch)
    hidden_ball_features['dynamic'][..., 4:8] = float('nan')
    hidden_ball_features['static'][..., 8:10] = float('nan')
    with torch.no_grad():
        original = model(batch)
        omitted = model(hidden_ball_features)
    assert_same_outputs(omitted, original, rtol=0, atol=0)
    assert model.dynamic_encoder.in_features == 6
    assert model.static_encoder.in_features == 10
    assert model.ball_encoder is not None


def test_ball_node_ablation_restores_feature_routes_and_ignores_explicit_node(batch):
    model = small_model(ball_node=False).eval()
    explicit_ball = clone_batch(batch)
    explicit_ball['ball'][:] = float('nan')
    features = clone_batch(batch)
    features['dynamic'][0, 0, :, 4:8] += 4.0
    features['static'][0, 0, 8:10] -= 3.0
    with torch.no_grad():
        original = model(batch)
        ignored_node = model(explicit_ball)
        changed_features = model(features)
    assert_same_outputs(ignored_node, original, rtol=0, atol=0)
    assert not torch.allclose(original['mean'][0, 0], changed_features['mean'][0, 0])
    assert model.ball_encoder is None
    assert model.dynamic_encoder.in_features == 10
    assert model.static_encoder.in_features == 12


@pytest.mark.parametrize('sparse_pool', [True, False])
def test_common_gaussian_loss_has_finite_gradients_and_zero_padding_gradients(batch, sparse_pool):
    model = small_model(sparse_pool=sparse_pool, dropout=0.05).train()
    # Include an empty-history sample and nonfinite values behind both masks.
    batch['history_mask'][1] = False
    valid = batch['player_mask'][:, :, None] & batch['history_mask'][:, None, :]
    for name in HISTORY_TENSORS:
        batch[name] = batch[name].masked_fill(~valid[..., None], float('nan')).requires_grad_()
    mask = effective_mask(batch)
    batch['static'] = batch['static'].masked_fill(~mask[..., None], float('nan')).requires_grad_()
    batch['ball'] = batch['ball'].masked_fill(~mask.any(1)[:, None], float('inf')).requires_grad_()
    output = model(batch)
    assert all(torch.isfinite(value).all() for value in output.values())
    terms = []
    for prefix in ('', 'auxiliary_'):
        mean = output[prefix + 'mean'][mask]
        variance = F.softplus(output[prefix + 'raw_variance'][mask]) + 0.001
        target = torch.randn_like(mean)
        terms.append(0.5 * (variance.log() + (mean - target).square() / variance).mean())
    loss = 0.2 * terms[0] + 0.8 * terms[1]
    loss.backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
    for name in HISTORY_TENSORS:
        gradient = batch[name].grad
        assert torch.isfinite(gradient).all()
        assert torch.count_nonzero(gradient[~valid]) == 0
    for name in ('static', 'ball'):
        gradient = batch[name].grad
        assert torch.isfinite(gradient).all()
        ignored = ~mask if name == 'static' else ~mask.any(1)
        assert torch.count_nonzero(gradient[ignored]) == 0
    assert torch.count_nonzero(batch['positions'].grad[valid]) > 0
    assert torch.count_nonzero(batch['ball'].grad[mask.any(1)]) > 0
    assert torch.count_nonzero(batch['dynamic'].grad[..., 4:8]) == 0
    assert torch.count_nonzero(batch['static'].grad[..., 8:10]) == 0


def test_cumulative_physical_displacement_is_centered_once(batch):
    model = small_model().eval()
    increments = torch.tensor([0.25, -0.5])
    auxiliary = torch.tensor([1.0, 2.0, -3.0, -4.0])
    with torch.no_grad():
        for head, bias in (
            (model.increment_head, increments),
            (model.raw_variance_head, torch.tensor([-2.0, 0.5])),
            (model.auxiliary_mean_head, auxiliary),
            (model.auxiliary_raw_variance_head, torch.tensor([-3.0, -2.0, -1.0, 0.0])),
        ):
            head.weight.zero_()
            head.bias.copy_(bias)
        output = model(batch)
    steps = torch.arange(1, model.horizon + 1, dtype=torch.float32)[:, None]
    physical = steps * increments * batch['target_std']
    normalized = (physical - batch['target_mean']) / batch['target_std']
    mask = effective_mask(batch)
    torch.testing.assert_close(output['mean'][mask], normalized.expand_as(output['mean'][mask]))
    torch.testing.assert_close(output['mean'][mask] * batch['target_std'] + batch['target_mean'],
                               physical.expand_as(output['mean'][mask]))
    torch.testing.assert_close(output['auxiliary_mean'][mask], auxiliary.expand_as(output['auxiliary_mean'][mask]))
    assert not torch.allclose(normalized, steps * (increments - batch['target_mean'] / batch['target_std']))
    torch.testing.assert_close(output['raw_variance'][mask],
                               torch.tensor([-2.0, 0.5]).expand_as(output['raw_variance'][mask]))


def test_entmax_exact_sparsity_masking_and_shift_invariance():
    logits = torch.tensor([[4.0, 0.0, -8.0], [0.0, 0.0, 0.0],
                           [0.2, float('nan'), -0.1]], dtype=torch.float64)
    mask = torch.tensor([[True, True, True], [False, False, False], [True, False, True]])
    probability = entmax15(logits, mask)
    torch.testing.assert_close(probability[0], torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64))
    assert torch.count_nonzero(probability[1]) == 0
    assert probability[2, 1] == 0
    assert torch.isfinite(probability).all()
    torch.testing.assert_close(probability[[0, 2]].sum(1), torch.ones(2, dtype=torch.float64))
    torch.testing.assert_close(entmax15(logits + 15.0, mask), probability)


def test_entmax_backward_matches_finite_differences():
    logits = torch.tensor([[0.25, -0.1, 0.35, -5.0], [0.15, 0.0, -0.2, 0.3]],
                          dtype=torch.float64, requires_grad=True)
    mask = torch.tensor([[True, True, True, True], [True, False, True, True]])
    assert torch.autograd.gradcheck(lambda value: entmax15(value, mask), (logits,), eps=1e-6, atol=1e-5)
    empty = torch.randn(2, 4, dtype=torch.float64, requires_grad=True)
    entmax15(empty, torch.zeros(2, 4, dtype=torch.bool)).sum().backward()
    torch.testing.assert_close(empty.grad, torch.zeros_like(empty))


@pytest.mark.parametrize('name,replacement', [
    ('history_mask', torch.ones(2, 20)),
    ('player_mask', torch.ones(2, 4)),
    ('positions', torch.zeros(2, 4, 19, 2)),
    ('target_mean', torch.zeros(2, 2)),
    ('target_std', torch.tensor([1.0, 0.0])),
    ('target_std', torch.tensor([float('nan'), 1.0])),
])
def test_invalid_batch_contract_fails_early(batch, name, replacement):
    batch[name] = replacement
    with pytest.raises(ValueError, match=name):
        small_model()(batch)


def test_nonfinite_real_geometry_fails_early(batch):
    batch['positions'][0, 0, -1, 0] = float('nan')
    with pytest.raises(ValueError, match='Nonfinite valid positions'):
        small_model()(batch)


def test_full_horizon_default_preserves_legacy_head_arithmetic_and_state_keys(batch):
    model = small_model(horizon=48).eval()
    explicit_full = small_model(horizon=48, prediction_horizon=48).eval()
    capped = small_model(horizon=48, prediction_horizon=34).eval()
    explicit_full.load_state_dict(model.state_dict(), strict=True)
    capped.load_state_dict(model.state_dict(), strict=True)
    assert tuple(capped.state_dict()) == tuple(model.state_dict())
    assert capped.forecast_embedding.weight.shape == model.forecast_embedding.weight.shape == (48, 16)
    captured = []
    handle = model.decoder_mlp.register_forward_hook(
        lambda module, arguments, result: captured.append(result.detach()))
    try:
        with torch.no_grad():
            actual = model(batch)
            full = explicit_full(batch)
    finally:
        handle.remove()
    decoded = captured[0].reshape(2, 4, 48, -1)
    with torch.no_grad():
        displacement = model.increment_head(decoded).cumsum(dim=2) * batch['target_std']
        legacy = {'mean': (displacement - batch['target_mean']) / batch['target_std'],
                  'raw_variance': model.raw_variance_head(decoded),
                  'auxiliary_mean': model.auxiliary_mean_head(decoded),
                  'auxiliary_raw_variance': model.auxiliary_raw_variance_head(decoded)}
    legacy = {name: value.masked_fill(~effective_mask(batch)[:, :, None, None], 0)
              for name, value in legacy.items()}
    assert_same_outputs(actual, legacy, atol=0, rtol=0)
    assert_same_outputs(full, actual, atol=0, rtol=0)


def test_34_frame_cap_repeats_position_and_all_heads_through_48(batch):
    model = small_model(horizon=48, prediction_horizon=34).eval()
    increments = torch.tensor([0.25, -0.5])
    with torch.no_grad():
        for head, bias in (
            (model.increment_head, increments),
            (model.raw_variance_head, torch.tensor([-2., .5])),
            (model.auxiliary_mean_head, torch.tensor([1., 2., -3., -4.])),
            (model.auxiliary_raw_variance_head, torch.tensor([-3., -2., -1., 0.])),
        ):
            head.weight.zero_()
            head.bias.copy_(bias)
        # The capped decoder must not even read unused future embeddings.
        model.forecast_embedding.weight[34:] = float('nan')
        output = model(batch)
    steps = torch.arange(1, 49).clamp_max(34).float()[:, None]
    physical = steps * increments * batch['target_std']
    expected = (physical - batch['target_mean']) / batch['target_std']
    mask = effective_mask(batch)
    torch.testing.assert_close(output['mean'][mask], expected.expand_as(output['mean'][mask]))
    restored = output['mean'][mask] * batch['target_std'] + batch['target_mean']
    torch.testing.assert_close(restored, physical.expand_as(restored))
    assert not torch.equal(output['mean'][0, 0, 32], output['mean'][0, 0, 33])
    for name, value in output.items():
        assert value.shape == (2, 4, 48, 4 if name.startswith('auxiliary') else 2)
        assert torch.isfinite(value).all()
        assert torch.count_nonzero(value[~mask]) == 0
        torch.testing.assert_close(value[:, :, 34:], value[:, :, 33:34].expand_as(value[:, :, 34:]),
                                   atol=0, rtol=0)


def test_capped_prediction_retains_every_future_label_and_tail_gradients(batch):
    model = small_model(horizon=48, prediction_horizon=34).eval()
    # Score only late frames to prove they remain supervised through the hold.
    target_mask = effective_mask(batch)[:, :, None].expand(-1, -1, 48).clone()
    target_mask[:, :, :40] = False
    batch['target_mask'] = target_mask.clone()
    batch['target'] = torch.zeros(2, 4, 48, 2).masked_fill(~target_mask[..., None], float('nan'))
    batch['auxiliary_target'] = torch.zeros(2, 4, 48, 4).masked_fill(~target_mask[..., None], float('nan'))
    output = model(batch)
    output['mean'].retain_grad()
    loss = trajectory_loss(output, batch)
    loss.backward()
    assert torch.equal(batch['target_mask'], target_mask)
    assert output['mean'].shape == batch['target'].shape
    assert torch.isfinite(loss)
    assert torch.count_nonzero(output['mean'].grad[:, :, 40:]) > 0
    assert torch.count_nonzero(model.increment_head.weight.grad) > 0
    assert torch.count_nonzero(model.forecast_embedding.weight.grad[:34]) > 0
    assert torch.count_nonzero(model.forecast_embedding.weight.grad[34:]) == 0
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
def test_capped_autocast_fp32_mean_and_deterministic_backward(batch, dtype):
    model = small_model(horizon=48, prediction_horizon=34).eval()
    mask = effective_mask(batch)[:, :, None].expand(-1, -1, 48)
    labels = {'target_mask': mask, 'target': torch.zeros(2, 4, 48, 2),
              'auxiliary_target': torch.zeros(2, 4, 48, 4)}
    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    outputs, gradients = [], []
    try:
        torch.use_deterministic_algorithms(True, warn_only=False)
        for _ in range(2):
            model.zero_grad(set_to_none=True)
            with torch.autocast('cpu', dtype=dtype):
                output = model(batch)
                loss = trajectory_loss(output, labels)
            assert output['mean'].dtype == torch.float32
            assert torch.isfinite(loss)
            loss.backward()
            for name, parameter in model.named_parameters():
                assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
            outputs.append(output['mean'].detach())
            gradients.append(model.increment_head.weight.grad.clone())
        torch.testing.assert_close(outputs[0], outputs[1], atol=0, rtol=0)
        torch.testing.assert_close(gradients[0], gradients[1], atol=0, rtol=0)
        torch.testing.assert_close(outputs[0][:, :, 34:], outputs[0][:, :, 33:34].expand(-1, -1, 14, -1),
                                   atol=0, rtol=0)
        assert torch.are_deterministic_algorithms_enabled()
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)


def test_capped_22_player_contract_permutation_and_poisoned_padding(batch):
    model = small_model(horizon=48, prediction_horizon=34).eval()
    extended = clone_batch(batch)
    observed = batch['player_mask'][:, :, None] & batch['history_mask'][:, None]
    for name in HISTORY_TENSORS:
        extended[name] = extended[name].masked_fill(~observed[..., None], float('nan'))
    extended['static'] = extended['static'].masked_fill(~batch['player_mask'][..., None], float('inf'))
    for name in PLAYER_TENSORS:
        shape = (2, 18, *extended[name].shape[2:])
        pad = torch.zeros(shape, dtype=torch.bool) if name == 'player_mask' else torch.full(shape, float('nan'))
        extended[name] = torch.cat((extended[name], pad), dim=1)
    permutation = torch.arange(21, -1, -1)
    permuted = clone_batch(extended)
    for name in PLAYER_TENSORS:
        permuted[name] = permuted[name][:, permutation]
    with torch.no_grad():
        original, padded, changed = model(batch), model(extended), model(permuted)
    assert_same_outputs({name: value[:, :4] for name, value in padded.items()}, original)
    assert_same_outputs(changed, {name: value[:, permutation] for name, value in padded.items()})
    for name, value in padded.items():
        assert value.shape == (2, 22, 48, 4 if name.startswith('auxiliary') else 2)
        assert torch.isfinite(value).all()
        assert torch.count_nonzero(value[:, 4:]) == 0


@pytest.mark.parametrize('cap', [0, 49, 34.0, True])
def test_invalid_prediction_horizon_fails(cap):
    with pytest.raises(ValueError, match='prediction_horizon'):
        small_model(horizon=48, prediction_horizon=cap)
