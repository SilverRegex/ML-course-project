"""CPU contracts for the independent epsilon-inspired reconstruction."""

from copy import deepcopy

import pytest
import torch

from nfl_losses import trajectory_loss
from nfl_spatiotemporal import SpatioTemporalModel


OUTPUT_CHANNELS = dict(mean=2, raw_variance=2, auxiliary_mean=4, auxiliary_raw_variance=4)
PLAYER_INPUTS = ('dynamic', 'static', 'positions', 'velocities', 'orientation')
FRAME_INPUTS = ('dynamic', 'positions', 'velocities', 'orientation')


@pytest.fixture(scope='module', autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def seeded_rng():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(31)
        yield


@pytest.fixture
def batch():
    positions = torch.randn(2, 4, 20, 2) + torch.tensor([40.0, 20.0])
    positions[:, 1, :, 0] += 3.0
    positions[:, 2, :, 0] += 8.0
    orientation = torch.randn(2, 4, 20, 2)
    orientation = orientation / orientation.norm(dim=-1, keepdim=True)
    static = torch.randn(2, 4, 12)
    static[..., :4] = torch.eye(4)[torch.tensor([[0, 1, 2, 3], [0, 2, 1, 0]])]
    return {
        'dynamic': torch.randn(2, 4, 20, 10), 'static': static,
        'player_mask': torch.tensor([[True, True, False, True], [True, False, True, False]]),
        'history_mask': torch.tensor([[False] * 6 + [True] * 14, [False] * 19 + [True]]),
        'positions': positions, 'velocities': torch.randn(2, 4, 20, 2) * 3.0,
        'orientation': orientation, 'ball': torch.tensor([[50.0, 22.0], [45.0, 30.0]]),
        'target_mean': torch.zeros(2), 'target_std': torch.full((2,), 4.0),
    }


def small_model(interaction_bias=True):
    return SpatioTemporalModel(hidden_dim=16, layers=2, heads=4, horizon=7,
                               dropout=0.05, interaction_bias=interaction_bias)


def assert_outputs_equal(left, right):
    assert left.keys() == right.keys()
    for name in left:
        torch.testing.assert_close(left[name], right[name], rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize('interaction_bias', [True, False])
def test_default_output_shapes_and_finite_masked_outputs(batch, interaction_bias):
    model = SpatioTemporalModel(interaction_bias=interaction_bias).eval()
    with torch.no_grad():
        output = model(batch)
    assert output.keys() == OUTPUT_CHANNELS.keys()
    for name, channels in OUTPUT_CHANNELS.items():
        assert output[name].shape == (2, 4, 48, channels)
        assert output[name].dtype == torch.float32
        assert torch.isfinite(output[name]).all()
        assert torch.count_nonzero(output[name][~batch['player_mask']]) == 0


@pytest.mark.parametrize('interaction_bias', [True, False])
def test_poisoned_player_and_frame_padding_preserves_predictions(batch, interaction_bias):
    model = small_model(interaction_bias).eval()
    poisoned = deepcopy(batch)
    valid = batch['player_mask'][:, :, None] & batch['history_mask'][:, None, :]
    for index, name in enumerate(FRAME_INPUTS):
        poisoned[name][~valid] = float('nan') if index % 2 else float('inf')
    poisoned['static'][~batch['player_mask']] = float('nan')
    with torch.no_grad():
        assert_outputs_equal(model(batch), model(poisoned))


@pytest.mark.parametrize('interaction_bias', [True, False])
def test_backward_is_finite_with_poisoned_padding_and_empty_play(batch, interaction_bias):
    model = small_model(interaction_bias).train()
    batch['history_mask'][1] = False
    batch['ball'][1] = float('nan')
    active = batch['player_mask'] & batch['history_mask'].any(dim=1)[:, None]
    valid = batch['player_mask'][:, :, None] & batch['history_mask'][:, None, :]
    for name in FRAME_INPUTS:
        batch[name][~valid] = float('nan')
    batch['static'][~active] = float('inf')
    for name in (*PLAYER_INPUTS, 'ball'):
        batch[name].requires_grad_()
    output = model(batch)
    for value in output.values():
        assert torch.isfinite(value).all()
        assert torch.count_nonzero(value[~active]) == 0
    loss_batch = {
        'target': torch.zeros(2, 4, 7, 2),
        'auxiliary_target': torch.zeros(2, 4, 7, 4),
        'target_mask': active[..., None].expand(2, 4, 7),
    }
    loss = trajectory_loss(output, loss_batch)
    assert torch.isfinite(loss)
    loss.backward()
    for name, parameter in model.named_parameters():
        if not interaction_bias and name.startswith('geometry_biases.'):
            assert parameter.grad is None
        else:
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name
    for name in FRAME_INPUTS:
        if not interaction_bias and name != 'dynamic':
            assert batch[name].grad is None
        else:
            assert torch.isfinite(batch[name].grad).all(), name
            assert torch.count_nonzero(batch[name].grad[~valid]) == 0
            assert torch.count_nonzero(batch[name].grad[valid]) > 0
    assert torch.isfinite(batch['static'].grad).all()
    assert torch.count_nonzero(batch['static'].grad[~active]) == 0
    assert torch.isfinite(batch['ball'].grad).all()
    assert torch.count_nonzero(batch['ball'].grad[1]) == 0


@pytest.mark.parametrize('empty', ['players', 'history'])
def test_entirely_empty_batch_has_finite_zero_outputs_and_gradients(batch, empty):
    batch['player_mask' if empty == 'players' else 'history_mask'].fill_(False)
    for name in (*PLAYER_INPUTS, 'ball'):
        batch[name].fill_(float('nan'))
    model = small_model().train()
    output = model(batch)
    for value in output.values():
        assert torch.isfinite(value).all()
        assert torch.count_nonzero(value) == 0
    sum(value.sum() for value in output.values()).backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
               for parameter in model.parameters())


@pytest.mark.parametrize('interaction_bias', [True, False])
def test_player_permutation_equivariance(batch, interaction_bias):
    model = small_model(interaction_bias).eval()
    order = torch.tensor([3, 1, 0, 2])
    permuted = dict(batch)
    for name in (*PLAYER_INPUTS, 'player_mask'):
        permuted[name] = batch[name][:, order]
    with torch.no_grad():
        expected, actual = model(batch), model(permuted)
    assert_outputs_equal({name: value[:, order] for name, value in expected.items()}, actual)


def test_adding_poisoned_player_slots_does_not_change_real_players(batch):
    model = small_model().eval()
    padded = dict(batch)
    for name in PLAYER_INPUTS:
        value = batch[name]
        extra = value.new_full((2, 2, *value.shape[2:]), float('nan'))
        padded[name] = torch.cat((value, extra), dim=1)
    padded['player_mask'] = torch.cat((batch['player_mask'], torch.zeros(2, 2, dtype=torch.bool)), dim=1)
    with torch.no_grad():
        expected, actual = model(batch), model(padded)
    assert_outputs_equal(expected, {name: value[:, :4] for name, value in actual.items()})
    assert all(torch.count_nonzero(value[:, 4:]) == 0 for value in actual.values())


def test_decoder_uses_each_players_own_temporal_tensor_without_global_pooling(batch):
    model = small_model(False).eval()
    # Remove cross-player communication to isolate the decoder's player axis.
    with torch.no_grad():
        for spatial in model.player_blocks:
            spatial.out.weight.zero_()
            spatial.out.bias.zero_()
    changed = deepcopy(batch)
    changed['dynamic'][0, 0, :, 0] += 3.0
    with torch.no_grad():
        expected, actual = model(batch), model(changed)
    assert (expected['mean'][0, 0] - actual['mean'][0, 0]).abs().max() > 1e-6
    for name in expected:
        torch.testing.assert_close(expected[name][0, 1:], actual[name][0, 1:])
        torch.testing.assert_close(expected[name][1], actual[name][1])


@pytest.mark.parametrize('geometry_name', ['positions', 'velocities', 'orientation'])
def test_geometry_intervention_acts_through_optional_bias_only(batch, geometry_name):
    enabled, disabled = small_model().eval(), small_model(False).eval()
    disabled.load_state_dict(enabled.state_dict())
    changed = deepcopy(batch)
    if geometry_name == 'positions':
        changed[geometry_name][:, 1] += torch.tensor([30.0, -10.0])
    elif geometry_name == 'velocities':
        changed[geometry_name][:, 1] += torch.tensor([-12.0, 8.0])
    else:
        changed[geometry_name] = -changed[geometry_name]
    with torch.no_grad():
        original_enabled, changed_enabled = enabled(batch), enabled(changed)
        original_disabled, changed_disabled = disabled(batch), disabled(changed)
    assert_outputs_equal(original_disabled, changed_disabled)
    assert (original_enabled['mean'] - changed_enabled['mean']).abs().max() > 1e-6
    assert (original_enabled['mean'] - original_disabled['mean']).abs().max() > 1e-6


def test_geometry_bias_closing_collision_visibility_and_team_relations():
    geometry = small_model().geometry_biases[0]
    positions = torch.tensor([[[0.0, 0.0], [4.0, 0.0], [12.0, 0.0]]], requires_grad=True)
    approaching = torch.tensor([[[2.0, 0.0], [-2.0, 0.0], [0.0, 0.0]]], requires_grad=True)
    orientation = torch.tensor([[[1.0, 0.0], [-1.0, 0.0], [-1.0, 0.0]]], requires_grad=True)
    roles = torch.tensor([[0, 1, 2]])
    valid = torch.ones(1, 3, dtype=torch.bool)
    # Set one known term at a time, checking the sign and meaning of the bias.
    with torch.no_grad():
        geometry.amplitudes.zero_()
        geometry.amplitudes[:, 1:3] = 1.0
    close = geometry(positions, approaching, orientation, roles, valid)
    separate = geometry(positions, -approaching, orientation, roles, valid)
    assert (close[:, :, 0, 1] > separate[:, :, 0, 1]).all()
    close.sum().backward()
    with torch.no_grad():
        geometry.amplitudes.zero_()
        geometry.amplitudes[:, 3] = 1.0
    facing = geometry(positions, approaching, orientation, roles, valid)
    away = geometry(positions, approaching, -orientation, roles, valid)
    assert (facing[:, :, 0, 1] > away[:, :, 0, 1]).all()
    facing.sum().backward()
    with torch.no_grad():
        geometry.amplitudes.zero_()
        geometry.amplitudes[:, 4] = 1.0
    teammates = geometry(positions, approaching, orientation, roles, valid)
    assert (teammates[:, :, 1, 2] == 1).all()
    assert (teammates[:, :, 0, 1] == 0).all()
    assert torch.count_nonzero(teammates.diagonal(dim1=-2, dim2=-1)) == 0
    teammates.sum().backward()
    for value in (positions, approaching, orientation):
        assert torch.isfinite(value.grad).all()


def test_coincident_players_and_zero_relative_speed_have_finite_backward(batch):
    batch['positions'].fill_(40.0)
    batch['positions'].requires_grad_()
    batch['velocities'].zero_()
    batch['velocities'].requires_grad_()
    output = small_model()(batch)
    sum(value.square().sum() for value in output.values()).backward()
    assert torch.isfinite(batch['positions'].grad).all()
    assert torch.isfinite(batch['velocities'].grad).all()


def test_future_labels_and_target_masks_do_not_affect_forward(batch):
    model = small_model().eval()
    contaminated = dict(batch)
    for name in ('target', 'auxiliary_target', 'target_mask', 'auxiliary_mask', 'future'):
        contaminated[name] = torch.full((3,), float('nan'), requires_grad=True)
    with torch.no_grad():
        assert_outputs_equal(model(batch), model(contaminated))


def test_affine_target_normalization_is_applied_once_after_accumulation(batch):
    model = small_model().eval()
    batch['target_mean'] = torch.tensor([2.0, -3.0])
    batch['target_std'] = torch.tensor([4.0, 2.0])
    with torch.no_grad():
        model.increment_head.weight.zero_()
        model.increment_head.bias.copy_(torch.tensor([0.25, -0.5]))
        output = model(batch)
    t = torch.arange(1, 8, dtype=torch.float32)[:, None]
    expected = t * torch.tensor([0.25, -0.5]) - torch.tensor([0.5, -1.5])
    torch.testing.assert_close(output['mean'][0, 0], expected)
    # In yards, each forecast increment is (1,-1), independent of the offset.
    yards = output['mean'][0, 0] * batch['target_std'] + batch['target_mean']
    torch.testing.assert_close(yards, t * torch.tensor([1.0, -1.0]))


@pytest.mark.parametrize('name,value', [
    ('hidden_dim', 0), ('layers', True), ('heads', 3), ('horizon', -1),
    ('dropout', 1.0), ('dropout', float('nan')), ('interaction_bias', 1),
])
def test_invalid_configuration_fails_early(name, value):
    with pytest.raises(ValueError):
        SpatioTemporalModel(**{name: value})


@pytest.mark.parametrize('problem', ['history_dtype', 'history_shape', 'positions_shape',
                                   'valid_nan', 'zero_std', 'nonfinite_mean'])
def test_invalid_inputs_fail_early(batch, problem):
    if problem == 'history_dtype':
        batch['history_mask'] = batch['history_mask'].float()
    elif problem == 'history_shape':
        batch['history_mask'] = batch['history_mask'][:, :19]
    elif problem == 'positions_shape':
        batch['positions'] = batch['positions'][..., :1]
    elif problem == 'valid_nan':
        batch['dynamic'][0, 0, -1, 0] = float('nan')
    elif problem == 'zero_std':
        batch['target_std'][0] = 0
    else:
        batch['target_mean'][0] = float('nan')
    with pytest.raises(ValueError):
        small_model()(batch)
