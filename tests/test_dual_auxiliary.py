"""Diagram, padding, physical objective and pair-memory contracts on CPU."""

from copy import deepcopy

import pytest
import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from nfl_dual_auxiliary import DualAuxiliaryModel, extra_loss


@pytest.fixture(scope='module', autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def seeded_rng():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        yield


@pytest.fixture
def batch():
    b, p, t, h = 2, 3, 20, 5
    positions = torch.randn(b, p, t, 2) + torch.tensor([40.0, 20.0])
    raw = torch.cat((positions, torch.ones(b, p, t, 1) * 3,
                     torch.zeros(b, p, t, 1), torch.ones(b, p, t, 2) * 30), -1)
    static = torch.randn(b, p, 12)
    static[..., :4] = torch.eye(4)[torch.tensor([[0, 1, 2], [1, 0, 3]])]
    player = torch.tensor([[True, True, False], [True, False, True]])
    history = torch.zeros(b, t, dtype=torch.bool)
    history[0, [14, 16, 19]] = True
    history[1, 19] = True
    forecast = player[..., None].expand(b, p, h).clone()
    forecast[0, 1, 3:] = False
    return dict(dynamic=torch.randn(b, p, t, 10), static=static,
                player_mask=player, history_mask=history, positions=positions,
                raw_motion=raw, ball=torch.tensor([[50., 25.], [60., 30.]]),
                target_mean=torch.tensor([2., -1.]), target_std=torch.tensor([4., 2.]),
                target=torch.randn(b, p, h, 2), target_mask=forecast)


def small_model():
    return DualAuxiliaryModel(hidden_dim=16, layers=2, heads=4, interaction_dim=8, horizon=5)


def poison(batch):
    result = deepcopy(batch)
    observed = batch['player_mask'][..., None] & batch['history_mask'][:, None]
    for name in ('dynamic', 'positions', 'raw_motion'):
        result[name][~observed] = float('nan')
    result['static'][~batch['player_mask']] = float('inf')
    result['target'][~batch['target_mask']] = float('nan')
    return result


def test_default_diagram_widths_depths_features_and_no_dropout():
    model = DualAuxiliaryModel()
    assert model.hidden_dim == 384
    assert model.horizon == 48
    assert model.interaction_projection.skip.in_features == 13
    assert model.interaction_projection.skip.out_features == 64
    assert model.main_projection.skip.in_features == 13
    assert model.main_projection.skip.out_features == 384
    assert model.extra_projection.skip.in_features == 26
    assert len(model.interaction_blocks) == len(model.temporal_blocks) == len(model.player_blocks) == 2
    assert all(layer.p == 0 for layer in model.modules() if isinstance(layer, nn.Dropout))
    assert all(layer.dropout == 0 for layer in model.modules() if isinstance(layer, nn.MultiheadAttention))
    common = DualAuxiliaryModel(hidden_dim=128)
    assert common.hidden_dim == 128
    assert common.interaction_projection.skip.out_features == 64


def test_output_shapes_finite_padding_and_compatibility_heads(batch):
    output = small_model()(batch)
    expected = dict(mean=(2, 3, 5, 2), raw_variance=(2, 3, 5, 2),
                    auxiliary_mean=(2, 3, 5, 4), auxiliary_raw_variance=(2, 3, 5, 4),
                    input_pair=(2, 3, 20, 20, 2), endpoint=(2, 3, 20, 2),
                    correspondence=(2, 3, 20, 5, 2))
    assert output.keys() == expected.keys()
    for name, shape in expected.items():
        assert output[name].shape == shape
        assert torch.isfinite(output[name]).all()
        assert torch.count_nonzero(output[name][~batch['player_mask']]) == 0
    for name in ('raw_variance', 'auxiliary_mean', 'auxiliary_raw_variance'):
        assert torch.count_nonzero(output[name]) == 0


@pytest.mark.parametrize('training', [False, True])
def test_poisoned_inputs_and_future_values_do_not_change_forward(batch, training):
    model = small_model().train(training)
    changed = poison(batch)
    changed['target'].fill_(float('nan'))
    changed['target_mask'].fill_(False)
    changed['auxiliary_target'] = torch.full((1,), float('nan'))
    expected, actual = model(batch), model(changed)
    for name in expected:
        torch.testing.assert_close(expected[name], actual[name], rtol=0, atol=0)


def test_player_permutation_equivariance(batch):
    model = small_model().eval()
    order = torch.tensor([2, 0, 1])
    permuted = dict(batch)
    for name in ('dynamic', 'static', 'positions', 'raw_motion', 'player_mask'):
        permuted[name] = batch[name][:, order]
    expected, actual = model(batch), model(permuted)
    for name in expected:
        torch.testing.assert_close(expected[name][:, order], actual[name], rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize('mixed_precision', [False, True])
def test_model_and_extra_loss_finite_backward_masked_inputs(batch, mixed_precision):
    batch = poison(batch)
    for name in ('dynamic', 'static', 'positions', 'raw_motion', 'ball'):
        batch[name].requires_grad_()
    model = small_model().train()
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=mixed_precision):
        pred = model(batch)
        result = extra_loss(pred, batch)
        main = (pred['mean'][batch['target_mask']] - batch['target'][batch['target_mask']]).square().mean()
        loss = main + result['loss']
    assert result['loss'].dtype == torch.float32
    assert torch.isfinite(loss)
    loss.backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
    observed = batch['player_mask'][..., None] & batch['history_mask'][:, None]
    for name in ('dynamic', 'positions', 'raw_motion'):
        # Dynamic feature values are deliberately not read by the physical
        # 13/26 feature adapter; its shape remains the common interface.
        if name == 'dynamic':
            assert batch[name].grad is None
        else:
            assert torch.isfinite(batch[name].grad).all()
            assert torch.count_nonzero(batch[name].grad[~observed]) == 0
    assert torch.isfinite(batch['static'].grad).all()
    assert torch.count_nonzero(batch['static'].grad[~batch['player_mask']]) == 0


def test_empty_player_play_and_short_history_are_safe(batch):
    batch['player_mask'][1].fill_(False)
    batch['history_mask'][1].fill_(False)
    batch['ball'][1].fill_(float('nan'))
    batch = poison(batch)
    output = small_model().train()(batch)
    for value in output.values():
        assert torch.isfinite(value).all()
        assert torch.count_nonzero(value[1]) == 0
    sum(value.sum() for value in output.values()).backward()


def _analytic_batch():
    positions = torch.full((1, 2, 20, 2), float('nan'))
    positions[0, 0, 17] = torch.tensor([10., 20.])
    positions[0, 0, 19] = torch.tensor([12., 21.])
    positions[0, 1, 17] = torch.tensor([4., 8.])
    positions[0, 1, 19] = torch.tensor([5., 7.])
    history = torch.zeros(1, 20, dtype=torch.bool)
    history[0, [17, 19]] = True
    mean, std = torch.tensor([2., -3.]), torch.tensor([4., 2.])
    # Player 1 is observed but not requested. Forecast has a masked interior gap.
    future = torch.tensor([[[[13., 23.], [0., 0.], [16., 25.]],
                             [[0., 0.], [0., 0.], [0., 0.]]]])
    release = torch.tensor([[[[12., 21.]], [[5., 7.]]]])
    target = (future - release - mean) / std
    target_mask = torch.tensor([[[True, False, True], [False, False, False]]])
    target[~target_mask] = float('nan')
    batch = dict(positions=positions, history_mask=history,
                 player_mask=torch.ones(1, 2, dtype=torch.bool), target=target,
                 target_mask=target_mask, target_mean=mean, target_std=std)
    pred = dict(input_pair=torch.full((1, 2, 20, 20, 2), float('nan')),
                endpoint=torch.full((1, 2, 20, 2), float('nan')),
                correspondence=torch.full((1, 2, 20, 3, 2), float('nan')))
    # Three tasks each have a different known error vector.
    for player in range(2):
        pred['input_pair'][0, player, 17, 19] = positions[0, player, 19] - positions[0, player, 17] + torch.tensor([.25, 1.])
    for source in (17, 19):
        pred['endpoint'][0, 0, source] = future[0, 0, 2] - positions[0, 0, source] + torch.tensor([-.5, 2.])
        for destination in (0, 2):
            pred['correspondence'][0, 0, source, destination] = future[0, 0, destination] - positions[0, 0, source] + torch.tensor([.1, -1.])
    return pred, batch


def _huber(error):
    return .5 * error * error if abs(error) <= .5 else .5 * (abs(error) - .25)


@pytest.mark.parametrize('chunk_size', [1, 4, 20, 32])
def test_analytic_physical_losses_masks_weights_and_chunk_equivalence(chunk_size):
    pred, batch = _analytic_batch()
    result = extra_loss(pred, batch, chunk_size=chunk_size)
    expected_input = (_huber(.25) + _huber(1.)) / 2
    expected_endpoint = (_huber(-.5) + _huber(2.)) / 2
    expected_pair = (_huber(.1) + _huber(-1.)) / 2
    assert result.keys() == {'loss', 'input_pair_loss', 'endpoint_loss', 'correspondence_loss'}
    assert result['input_pair_loss'].item() == pytest.approx(expected_input)
    assert result['endpoint_loss'].item() == pytest.approx(expected_endpoint)
    assert result['correspondence_loss'].item() == pytest.approx(expected_pair)
    assert result['loss'].item() == pytest.approx(expected_input + .1 * expected_endpoint + .1 * expected_pair)


def test_auxiliary_gradients_ignore_poisoned_padding_and_count_all_observed_players():
    pred, batch = _analytic_batch()
    for value in pred.values():
        value.requires_grad_()
    extra_loss(pred, batch)['loss'].backward()
    for value in pred.values():
        assert torch.isfinite(value.grad).all()
        assert torch.count_nonzero(value.grad[torch.isnan(value)]) == 0
    assert torch.count_nonzero(pred['input_pair'].grad[0, 1, 17, 19]) == 2
    assert torch.count_nonzero(pred['endpoint'].grad[0, 1]) == 0
    assert torch.count_nonzero(pred['correspondence'].grad[0, 1]) == 0


def test_one_observation_has_differentiable_zero_input_pair_task():
    pred, batch = _analytic_batch()
    batch['history_mask'][0, 17] = False
    batch['positions'][0, :, 17].fill_(float('nan'))
    pred['input_pair'].fill_(float('nan'))
    pred['input_pair'].requires_grad_()
    result = extra_loss(pred, batch)
    assert result['input_pair_loss'].item() == 0
    result['loss'].backward()
    assert torch.count_nonzero(pred['input_pair'].grad) == 0
    assert torch.isfinite(pred['input_pair'].grad).all()


class _RejectHiddenPair(TorchDispatchMode):
    def __torch_dispatch__(self, function, types, args=(), kwargs=None):
        output = function(*args, **(kwargs or {}))
        values = output if isinstance(output, (tuple, list)) else (output,)
        for value in values:
            if isinstance(value, torch.Tensor):
                shape = tuple(value.shape)
                # Einsum may view its final two-coordinate output as
                # [B,P,2,T,1,H]; detect size, not the incidental last axis.
                assert not (len(shape) >= 5 and 20 in shape and 48 in shape
                            and value.numel() > 2 * 22 * 20 * 48 * 2), shape
        return output


def test_dense_pair_heads_do_not_allocate_hidden_width_correspondence_tensors():
    model = DualAuxiliaryModel(hidden_dim=32, heads=4, interaction_dim=16)
    source = torch.randn(2, 22, 20, 32, requires_grad=True)
    destination = torch.randn(2, 22, 48, 32, requires_grad=True)
    with _RejectHiddenPair():
        pair = model.correspondence_head(source, destination)
        assert pair.shape == (2, 22, 20, 48, 2)
        pair.square().mean().backward()
    assert torch.isfinite(source.grad).all()
    assert torch.isfinite(destination.grad).all()


def test_primary_is_physical_displacement_normalized_once(batch):
    model = small_model().eval()
    with torch.no_grad():
        model.primary_head.weight.zero_()
        model.primary_head.bias.copy_(torch.tensor([6., 3.]))
        pred = model(batch)
    expected = torch.tensor([1., 2.])  # ((6,3)-(2,-1))/(4,2)
    torch.testing.assert_close(pred['mean'][0, 0], expected.expand(5, 2))
    physical = pred['mean'][0, 0] * batch['target_std'] + batch['target_mean']
    torch.testing.assert_close(physical, torch.tensor([6., 3.]).expand(5, 2))


def test_dispatcher_can_override_physical_huber_delta():
    pred, batch = _analytic_batch()
    result = extra_loss(pred, batch, delta_yards=1.0)
    # Delta 1: (.25,1) -> (.03125,.5); (-.5,2) -> (.125,1.5).
    assert result['input_pair_loss'].item() == pytest.approx((.03125 + .5) / 2)
    assert result['endpoint_loss'].item() == pytest.approx((.125 + 1.5) / 2)
    assert result['correspondence_loss'].item() == pytest.approx((.005 + .5) / 2)


@pytest.mark.parametrize('problem', ['empty_future', 'valid_target_nan', 'valid_prediction_nan',
                                   'invalid_std', 'future_without_player'])
def test_invalid_auxiliary_supervision_fails_early(problem):
    pred, batch = _analytic_batch()
    if problem == 'empty_future':
        batch['target_mask'].zero_()
    elif problem == 'valid_target_nan':
        batch['target'][0, 0, 0, 0] = float('nan')
    elif problem == 'valid_prediction_nan':
        pred['endpoint'][0, 0, 19, 0] = float('nan')
    elif problem == 'invalid_std':
        batch['target_std'][0] = 0
    else:
        batch['player_mask'][0, 0] = False
    with pytest.raises(ValueError):
        extra_loss(pred, batch)


@pytest.mark.parametrize('field', ['raw_motion', 'positions', 'static', 'ball'])
def test_nonfinite_observed_input_rejected(batch, field):
    if field in ('raw_motion', 'positions'):
        batch[field][0, 0, 19, 0] = float('nan')
    elif field == 'static':
        batch[field][0, 0, 0] = float('nan')
    else:
        batch[field][0, 0] = float('nan')
    with pytest.raises(ValueError):
        small_model()(batch)
