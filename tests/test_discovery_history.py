"""Bounded CPU checks for actual all-player observed-history supervision."""
import copy

import pytest
import torch

from nfl_discovery_history import DiscoveryHistoryModel
from nfl_exploration_common import observation_inputs, request_mask


@pytest.fixture(autouse=True)
def cpu_state():
    threads, state = torch.get_num_threads(), torch.get_rng_state()
    torch.set_num_threads(1)
    torch.manual_seed(63)
    yield
    torch.set_rng_state(state)
    torch.set_num_threads(threads)


def batch():
    gen = torch.Generator().manual_seed(9)
    normal = lambda *shape: torch.randn(*shape, generator=gen)
    players = torch.tensor([[True, True, True, False], [True, True, False, False]])
    history = torch.arange(20)[None] >= torch.tensor([[3], [8]])
    observed = players[..., None] & history[:, None]
    result = dict(dynamic=normal(2, 4, 20, 10), static=normal(2, 4, 12),
                  player_mask=players, history_mask=history,
                  positions=normal(2, 4, 20, 2), velocities=normal(2, 4, 20, 2),
                  orientation=normal(2, 4, 20, 2), ball=normal(2, 2),
                  target_mean=torch.tensor([3., -2.]), target_std=torch.tensor([4., .5]),
                  requested_player_mask=torch.tensor([[True, False, False, False], [False, True, False, False]]),
                  forecast_horizon=torch.tensor([8, 6]), forecast_shift=torch.tensor([3, 9]))
    for key in ('dynamic', 'positions', 'velocities', 'orientation'):
        result[key][~observed] = torch.nan
    result['static'][~players] = torch.inf
    result['target_mask'] = request_mask(result, 8)
    result['target'] = normal(2, 4, 8, 2).masked_fill(~result['target_mask'][..., None], torch.nan)
    return result


def model(direction, **kwargs):
    return DiscoveryHistoryModel(hidden_dim=16, horizon=8, direction=direction,
                                 feature_multiplier=2, layers=1, heads=4, dropout=0,
                                 history_width=16, num_origins=2, history_horizon=3, **kwargs)


@pytest.mark.parametrize('direction', DiscoveryHistoryModel.directions)
def test_finite_backward_and_all_player_auxiliary_supervision(direction):
    net, data = model(direction), batch()
    losses = net.training_objective(data, generator=torch.Generator().manual_seed(71))
    assert all(value.ndim == 0 and torch.isfinite(value) for value in losses.values())
    torch.testing.assert_close(losses['loss'], losses['position_mse_yards2'] + .1 * losses['history_mse_yards2'])
    assert losses['history_supervised_player_frames'] > 5
    losses['loss'].backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    assert net.encoder.sequence_stem.stem.weight.grad.abs().sum() > 0
    assert net.history_cell.weight_hh.grad.abs().sum() > 0
    # Explicitly isolate auxiliary gradients for players with no post-pass label.
    data['positions'].requires_grad_()
    observed = net._layout(data)
    if direction == 'masked_history':
        hidden = torch.zeros_like(observed)
        hidden[:, :, -2:] = observed[:, :, -2:]
        prediction = net.masked_history_prediction(data, hidden)
        loss = net._mse(prediction, data['positions'].detach(), hidden)
    else:
        prediction = net.predict_from_origins(data, torch.tensor([[10], [12]]))
        loss = prediction.square().sum()
    grad = torch.autograd.grad(loss, data['positions'])[0]
    assert grad[0, 1:3].abs().sum() > 0
    assert not grad[~observed].any()


@pytest.mark.parametrize('direction', DiscoveryHistoryModel.directions)
def test_forward_label_free_inverse_and_shift_semantics(direction):
    data, net = batch(), model(direction).eval()
    clean = observation_inputs(data)
    with torch.no_grad():
        output = net(clean)
        poisoned = net(dict(clean, target=object(), target_mask=object(), auxiliary_target=object()))
        shifted = net(dict(clean, forecast_shift=torch.tensor([0, 99])))
    assert output['mean'].shape == (2, 4, 8, 2)
    torch.testing.assert_close(output['mean'], poisoned['mean'], atol=0, rtol=0)
    torch.testing.assert_close(output['mean'], shifted['mean'], atol=0, rtol=0)
    torch.testing.assert_close(output['mean'] * data['target_std'] + data['target_mean'],
                               output['physical_displacement'], atol=3e-7, rtol=1e-5)
    assert not output['physical_displacement'][~data['target_mask']].any()
    assert not output['auxiliary_mean'].any()
    assert not output['raw_variance'].any()


def test_masked_values_cannot_leak_through_any_geometry_or_source_features():
    data, net = batch(), model('masked_history').eval()
    hidden = torch.zeros(2, 4, 20, dtype=torch.bool)
    hidden[0, :3, 10:13] = True
    hidden[1, :2, 14:17] = True
    original = net.masked_history_prediction(data, hidden)
    changed = copy.deepcopy(data)
    for name in ('positions', 'velocities', 'orientation'):
        changed[name][hidden] = torch.nan
    for name in ('dynamic', 'static', 'ball', 'raw_motion'):
        changed[name] = object()
    altered = net.masked_history_prediction(changed, hidden)
    torch.testing.assert_close(original, altered, atol=0, rtol=0)
    # Actual reconstruction labels still matter to the loss.
    truth = data['positions'].clone()
    first = net._mse(original, truth, hidden)
    truth[hidden] += 100
    assert net._mse(original, truth, hidden) > first


def test_multiorigin_predictions_ignore_every_postcut_coordinate_and_boundary_feature():
    data, net = batch(), model('multiorigin_history').eval()
    origins = torch.tensor([[9, 12], [10, 13]])
    original = net.predict_from_origins(data, origins)
    for index in range(2):
        cut = origins[:, index:index + 1]
        changed = copy.deepcopy(data)
        excluded = torch.arange(20)[None, None] > cut[:, :, None]
        for name in ('positions', 'velocities', 'orientation'):
            changed[name] = changed[name].masked_fill(excluded[..., None], torch.nan)
        for name in ('dynamic', 'static', 'ball', 'raw_motion'):
            changed[name] = object()
        altered = net.predict_from_origins(changed, cut)
        torch.testing.assert_close(original[:, index:index + 1], altered, atol=0, rtol=0)
    # Changing visible prefix does change the prediction.
    changed = copy.deepcopy(data)
    changed['positions'][0, 2, 9] += 2
    assert not torch.equal(net.predict_from_origins(changed, origins), original)


def test_mask_sampler_cpu_generator_isolation_and_checkpoint_continuation():
    data, net = batch(), model('masked_history').eval()
    generator = torch.Generator().manual_seed(81)
    rng = torch.get_rng_state().clone()
    observed = net._layout(data)
    first = net._sample_hidden(observed, generator)
    assert torch.equal(rng, torch.get_rng_state())
    assert not (first & ~observed).any()
    assert first[0, :3].any(-1).all() and first[1, :2].any(-1).all()
    net.training_objective(data)
    saved = copy.deepcopy(net.state_dict())
    expected = net.training_objective(data)
    restored = model('masked_history').eval()
    restored.load_state_dict(saved)
    actual = restored.training_objective(data)
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name], atol=0, rtol=0)


@pytest.mark.parametrize('direction', DiscoveryHistoryModel.directions)
def test_exact_label_masks_and_nonfinite_labels_rejected(direction):
    data, net = batch(), model(direction)
    data['target_mask'][0, 1, 0] = True
    with pytest.raises(ValueError, match='exactly'):
        net.training_objective(data)
    data = batch()
    data['target'][0, 0, 0, 0] = torch.inf
    with pytest.raises(ValueError, match='Nonfinite'):
        net.training_objective(data)


def test_short_history_no_auxiliary_label_and_no_duplicate_origins():
    data, net = batch(), model('multiorigin_history')
    data['history_mask'][:] = False
    data['history_mask'][:, -1] = True
    # Last slots have finite values from fixture.
    assert net._origins(data).eq(-1).all()
    losses = net.training_objective(data)
    assert losses['history_supervised_player_frames'] == 0
    assert losses['history_mse_yards2'] == 0
    data['history_mask'][:, -2:] = True
    origins = net._origins(data)
    assert origins[:, 0].eq(18).all() and origins[:, 1].eq(-1).all()


def test_history_objective_is_physical_mse_in_yards():
    net = model('masked_history')
    prediction = torch.tensor([[[[2., 4.], [100., 100.]]]])
    truth = torch.tensor([[[[0., 0.], [torch.nan, torch.nan]]]])
    mask = torch.tensor([[[True, False]]])
    assert net._mse(prediction, truth, mask) == 10


@pytest.mark.parametrize('kwargs', [dict(direction='bad'), dict(horizon=49), dict(history_width=0),
                                    dict(num_origins=5), dict(history_horizon=20),
                                    dict(mask_probability=0), dict(auxiliary_weight=-1)])
def test_invalid_controls_fail(kwargs):
    with pytest.raises(ValueError):
        DiscoveryHistoryModel(hidden_dim=16, feature_multiplier=2, layers=1, heads=4, **kwargs)
