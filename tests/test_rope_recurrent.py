"""Synthetic CPU contracts for the T0m diagram-order reconstruction."""

import pytest
import torch

from nfl_losses import trajectory_loss
from nfl_rope_recurrent import (
    RoPERecurrentModel, SpatioTemporalEncoderBlockV1, SpatioTemporalEncoderBlockV2,
    apply_future_rope, masked_acceleration,
)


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
def preserve_cpu_rng_and_determinism():
    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(59)
            yield
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)


@pytest.fixture
def batch():
    angles = torch.randn(2, 4, 20)
    return {
        'dynamic': torch.randn(2, 4, 20, 10),
        'static': torch.randn(2, 4, 12),
        'player_mask': torch.tensor([[True, True, False, True], [True, False, True, False]]),
        'history_mask': torch.arange(20)[None] >= torch.tensor([[12], [17]]),
        'positions': torch.randn(2, 4, 20, 2) * 3 + torch.tensor([40.0, 25.0]),
        'velocities': torch.randn(2, 4, 20, 2),
        'orientation': torch.stack((angles.cos(), angles.sin()), dim=-1),
        'ball': torch.tensor([[60.0, 30.0], [35.0, 20.0]]),
        'target_mean': torch.tensor([0.3, -0.6]),
        'target_std': torch.tensor([2.0, 3.0]),
    }


def clone(batch):
    return {name: value.clone() for name, value in batch.items()}


def small_model(**controls):
    settings = dict(hidden_dim=16, decoder_dim=8, heads=4, horizon=7, dropout=0.0,
                    layers=2, final_spatial_layers=2, recurrent_layers=2, future_layers=2)
    settings.update(controls)
    return RoPERecurrentModel(**settings).cpu()


def same_outputs(actual, expected, rtol=1e-5, atol=1e-6):
    assert tuple(actual) == tuple(expected) == OUTPUTS
    for name in OUTPUTS:
        torch.testing.assert_close(actual[name], expected[name], rtol=rtol, atol=atol, msg=name)


def test_default_shapes_capacity_and_diagram_depths(batch):
    model = RoPERecurrentModel().cpu().eval()
    parameters = sum(value.numel() for value in model.parameters())
    assert 1_000_000 <= parameters <= 3_000_000
    assert len(model.v1_blocks) == 4
    assert all(isinstance(layer, SpatioTemporalEncoderBlockV1) for layer in model.v1_blocks)
    assert len(model.final_spatial_blocks) == 2
    assert model.bilstm.num_layers == model.bigru.num_layers == 2
    assert model.bilstm.bidirectional and model.bigru.bidirectional
    assert model.recurrent_projection.in_features == 4 * model.decoder_dim
    assert len(model.v2_blocks) == 2
    assert all(isinstance(layer, SpatioTemporalEncoderBlockV2) for layer in model.v2_blocks)
    # Standard serving layout; variable player counts are encoded only by masks.
    padded = clone(batch)
    for name in PLAYER_FIELDS:
        shape = (2, 18) + tuple(batch[name].shape[2:])
        extra = torch.zeros(shape, dtype=torch.bool) if name == 'player_mask' else torch.zeros(shape)
        padded[name] = torch.cat((batch[name], extra), dim=1)
    with torch.no_grad():
        output = model(padded)
    assert tuple(output) == OUTPUTS
    for name, value in output.items():
        assert value.shape == (2, 22, 48, 4 if name.startswith('auxiliary') else 2)
        assert torch.isfinite(value).all()
        assert torch.count_nonzero(value[~padded['player_mask']]) == 0


def test_named_block_execution_order_matches_image(batch):
    model = small_model(layers=4).eval()
    events, handles = [], []
    modules = []
    for index, block in enumerate(model.v1_blocks):
        modules.extend([(f'V1{index}.temporal', block.squeeze_former),
                        (f'V1{index}.player', block.player_transformer)])
    modules.extend((f'final{index}', block) for index, block in enumerate(model.final_spatial_blocks))
    modules.extend([('future_projection', model.future_projection), ('phase_projection', model.phase_projection),
                    ('bilstm', model.bilstm), ('bigru', model.bigru),
                    ('concat_projection', model.recurrent_projection)])
    for index, block in enumerate(model.v2_blocks):
        modules.extend([(f'V2{index}.temporal', block.temporal_transformer),
                        (f'V2{index}.player', block.player_transformer)])
    for name, module in modules:
        handles.append(module.register_forward_hook(lambda module, inputs, output, label=name: events.append(label)))
    try:
        with torch.no_grad():
            model(batch)
    finally:
        for handle in handles:
            handle.remove()
    assert events == [name for name, _ in modules]


@pytest.mark.parametrize('decoder', ['parallel', 'bilstm', 'bigru', 'none'])
def test_recurrent_controls_and_poisoned_padding(batch, decoder):
    model = small_model(recurrent_decoder=decoder).eval()
    poisoned = clone(batch)
    observed = batch['player_mask'][:, :, None] & batch['history_mask'][:, None, :]
    for name in HISTORY:
        poisoned[name] = poisoned[name].masked_fill(~observed[..., None], float('nan'))
    poisoned['static'] = poisoned['static'].masked_fill(~batch['player_mask'][..., None], float('inf'))
    original = clone(poisoned)
    with torch.no_grad():
        same_outputs(model(poisoned), model(batch), rtol=0, atol=0)
    for name in original:
        torch.testing.assert_close(poisoned[name], original[name], equal_nan=True, rtol=0, atol=0)
    assert (model.bilstm is not None) == (decoder in ('parallel', 'bilstm'))
    assert (model.bigru is not None) == (decoder in ('parallel', 'bigru'))


@pytest.mark.parametrize('rotary', [True, False])
def test_permutation_repeat_and_symmetric_players(batch, rotary):
    model = small_model(rotary=rotary).eval()
    permutation = torch.tensor([2, 0, 3, 1])
    permuted = clone(batch)
    for name in PLAYER_FIELDS:
        permuted[name] = batch[name][:, permutation]
    with torch.no_grad():
        original = model(batch)
        same_outputs(model(batch), original, rtol=0, atol=0)
        same_outputs(model(permuted), {name: value[:, permutation] for name, value in original.items()})
    symmetric = clone(batch)
    for name in HISTORY + ('static',):
        symmetric[name][0, 1] = symmetric[name][0, 0]
    with torch.no_grad():
        output = model(symmetric)
    for value in output.values():
        torch.testing.assert_close(value[0, 0], value[0, 1])


def test_extra_player_padding_does_not_enter_context(batch):
    model = small_model().eval()
    extended = clone(batch)
    for name in PLAYER_FIELDS:
        shape = (2, 3) + tuple(batch[name].shape[2:])
        extra = torch.zeros(shape, dtype=torch.bool) if name == 'player_mask' else torch.full(shape, float('nan'))
        extended[name] = torch.cat((batch[name], extra), dim=1)
    with torch.no_grad():
        original = model(batch)
        padded = model(extended)
    same_outputs({name: value[:, :4] for name, value in padded.items()}, original)
    assert all(torch.count_nonzero(value[:, 4:]) == 0 for value in padded.values())


def test_empty_history_empty_play_and_single_observation(batch):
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


def test_masked_velocity_acceleration_uses_only_adjacent_observations():
    velocity = torch.tensor([[[[float('nan'), float('inf')], [1.0, 2.0], [2.0, 4.0],
                               [float('nan'), float('nan')], [5.0, 6.0]]]])
    observed = torch.tensor([[[False, True, True, False, True]]])
    acceleration = masked_acceleration(velocity, observed)
    expected = torch.zeros_like(velocity)
    expected[0, 0, 2] = torch.tensor([10.0, 20.0])
    torch.testing.assert_close(acceleration, expected, rtol=0, atol=0)


def test_optional_raw_motion_uses_math_vectors_and_ignores_raw_acceleration(batch):
    physical = clone(batch)
    speed = torch.rand(2, 4, 20) * 3.0
    direction, facing = torch.randn(2, 4, 20) * 30.0, torch.randn(2, 4, 20) * 40.0
    physical['velocities'] = torch.stack((torch.deg2rad(direction).cos(), torch.deg2rad(direction).sin()), -1) * speed[..., None]
    physical['orientation'] = torch.stack((torch.deg2rad(facing).cos(), torch.deg2rad(facing).sin()), -1)
    raw = clone(physical)
    raw['raw_motion'] = torch.cat((physical['positions'], speed[..., None],
                                   torch.full_like(speed[..., None], float('nan')),
                                   direction[..., None], facing[..., None]), dim=-1)
    observed = batch['player_mask'][:, :, None] & batch['history_mask'][:, None, :]
    raw['raw_motion'] = raw['raw_motion'].masked_fill(~observed[..., None], float('inf'))
    model = small_model().eval()
    with torch.no_grad():
        same_outputs(model(raw), model(physical), rtol=0, atol=0)
    # Raw scalar a is discarded even on valid observations.
    raw['raw_motion'].requires_grad_()
    model(raw)['mean'][batch['player_mask']].sum().backward()
    gradient = raw['raw_motion'].grad
    assert torch.isfinite(gradient).all()
    assert torch.count_nonzero(gradient[..., 3]) == 0
    assert torch.count_nonzero(gradient[~observed]) == 0


def test_rope_rotation_norm_phase_zero_and_control_initialization(batch):
    features = torch.randn(3, 7, 8, dtype=torch.float64)
    numbers = torch.arange(7, dtype=torch.float64)
    rotated = apply_future_rope(features, numbers)
    torch.testing.assert_close(rotated[:, 0], features[:, 0], rtol=0, atol=0)
    torch.testing.assert_close(rotated.square().sum(-1), features.square().sum(-1))
    first = torch.tensor([[[1.0, 0.0, 0.0, 1.0]]], dtype=torch.float64)
    expected = torch.tensor([[[math_value for math_value in (torch.cos(torch.tensor(1.0)).item(),
                              torch.sin(torch.tensor(1.0)).item(),
                              -torch.sin(torch.tensor(0.01)).item(), torch.cos(torch.tensor(0.01)).item())]]], dtype=torch.float64)
    torch.testing.assert_close(apply_future_rope(first, torch.ones(1)), expected)
    torch.manual_seed(91)
    enabled = small_model(rotary=True).eval()
    torch.manual_seed(91)
    disabled = small_model(rotary=False).eval()
    assert enabled.state_dict().keys() == disabled.state_dict().keys()
    for name, value in enabled.state_dict().items():
        torch.testing.assert_close(value, disabled.state_dict()[name], rtol=0, atol=0)
    with torch.no_grad():
        assert not torch.allclose(enabled(batch)['mean'], disabled(batch)['mean'])


def test_previous_frame_physical_deltas_accumulate_and_center_once(batch):
    model = small_model().eval()
    increment = torch.tensor([0.25, -0.5])
    auxiliary = torch.tensor([1.0, -2.0, 3.0, -4.0])
    with torch.no_grad():
        for head, bias in ((model.increment_head, increment),
                           (model.raw_variance_head, torch.tensor([-2.0, 0.5])),
                           (model.auxiliary_mean_head, auxiliary),
                           (model.auxiliary_raw_variance_head, torch.tensor([-4.0, -3.0, -2.0, -1.0]))):
            head.weight.zero_()
            head.bias.copy_(bias)
        output = model(batch)
    steps = torch.arange(1, model.horizon + 1)[:, None]
    physical = steps * increment * batch['target_std']
    normalized = (physical - batch['target_mean']) / batch['target_std']
    mask = batch['player_mask']
    torch.testing.assert_close(output['mean'][mask], normalized.expand_as(output['mean'][mask]))
    restored = output['mean'][mask] * batch['target_std'] + batch['target_mean']
    torch.testing.assert_close(restored, physical.expand_as(restored))
    torch.testing.assert_close(output['auxiliary_mean'][mask], auxiliary.expand_as(output['auxiliary_mean'][mask]))
    assert not torch.allclose(normalized, steps * (increment - batch['target_mean'] / batch['target_std']))


def test_labels_future_masks_and_private_truth_are_never_inputs(batch):
    model = small_model().eval()
    extras = clone(batch)
    extras.update(target=torch.full((2, 4, 7, 2), float('nan')),
                  auxiliary_target=torch.full((2, 4, 7, 4), float('inf')),
                  target_mask=torch.zeros(2, 4, 7, dtype=torch.bool),
                  original_future=torch.full((2, 4, 7, 2), float('inf')))
    with torch.no_grad():
        same_outputs(model(extras), model(batch), rtol=0, atol=0)


def test_neighbor_ball_and_old_history_have_meaningful_influence(batch):
    model = small_model().eval()
    neighbor, ball, earlier = clone(batch), clone(batch), clone(batch)
    neighbor['dynamic'][0, 1] += 2.0
    neighbor['positions'][0, 1] += torch.tensor([10.0, -5.0])
    ball['ball'][0] += torch.tensor([-15.0, 10.0])
    earlier['dynamic'][0, 0, 12:18] += 3.0
    with torch.no_grad():
        original = model(batch)
        for changed in (neighbor, ball, earlier):
            actual = model(changed)
            assert not torch.allclose(original['mean'][0, 0], actual['mean'][0, 0])
            for name in OUTPUTS:
                torch.testing.assert_close(original[name][1], actual[name][1], rtol=0, atol=0)


@pytest.mark.parametrize('mixed_precision', [False, True])
def test_deterministic_gaussian_backward_and_padding_gradients(batch, mixed_precision):
    model = small_model().train()
    observed = batch['player_mask'][:, :, None] & batch['history_mask'][:, None, :]
    for name in HISTORY:
        batch[name] = batch[name].masked_fill(~observed[..., None], float('nan')).requires_grad_()
    batch['static'] = batch['static'].masked_fill(~batch['player_mask'][..., None], float('inf')).requires_grad_()
    batch['ball'].requires_grad_()
    target_mask = batch['player_mask'][..., None].expand(2, 4, model.horizon)
    targets = {'target': torch.randn(2, 4, model.horizon, 2),
               'auxiliary_target': torch.randn(2, 4, model.horizon, 4), 'target_mask': target_mask}
    gradients = []
    for _ in range(2):
        model.zero_grad(set_to_none=True)
        for name in HISTORY + ('static', 'ball'):
            batch[name].grad = None
        with torch.autocast('cpu', dtype=torch.bfloat16, enabled=mixed_precision):
            output = model(batch)
        assert output['mean'].dtype == torch.float32
        assert all(torch.isfinite(value).all() for value in output.values())
        loss = 0.2 * trajectory_loss(output, targets, auxiliary_weight=4.0)
        loss.backward()
        current = {}
        for name, parameter in model.named_parameters():
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name
            current[name] = parameter.grad.clone()
        gradients.append(current)
    for name in gradients[0]:
        torch.testing.assert_close(gradients[0][name], gradients[1][name], rtol=0, atol=0)
    for name in HISTORY:
        assert torch.isfinite(batch[name].grad).all()
        assert torch.count_nonzero(batch[name].grad[~observed]) == 0
    assert torch.count_nonzero(batch['static'].grad[~batch['player_mask']]) == 0


@pytest.mark.parametrize('name,value', [('history_mask', torch.ones(2, 20)),
                                     ('target_mean', torch.zeros(2, 2)),
                                     ('target_std', torch.tensor([0.0, 1.0])),
                                     ('positions', torch.zeros(2, 4, 19, 2))])
def test_invalid_contract_fails_early(batch, name, value):
    batch[name] = value
    with pytest.raises(ValueError, match=name):
        small_model()(batch)


@pytest.mark.parametrize('configuration', [{'recurrent_decoder': 'unknown'}, {'decoder_dim': 7},
                                         {'layers': 0}, {'hidden_dim': 17}, {'rotary': 1}])
def test_invalid_configuration_fails_early(configuration):
    with pytest.raises(ValueError):
        small_model(**configuration)


def test_explicit_native_recurrent_backend_preserves_cpu_rng_and_outputs(batch):
    torch.manual_seed(223)
    first = RoPERecurrentModel(hidden_dim=16, decoder_dim=8, layers=1,
                              final_spatial_layers=1, recurrent_layers=2, future_layers=1)
    torch.manual_seed(223)
    second = RoPERecurrentModel(hidden_dim=16, decoder_dim=8, layers=1,
                               final_spatial_layers=1, recurrent_layers=2, future_layers=1,
                               cudnn_recurrent=False)
    rng = torch.get_rng_state()
    a = first(batch)
    after = torch.get_rng_state()
    torch.set_rng_state(rng)
    b = second(batch)
    for key in OUTPUTS:
        torch.testing.assert_close(a[key], b[key], atol=0, rtol=0)
    assert torch.equal(after, torch.get_rng_state())
    with pytest.raises(ValueError, match='cudnn_recurrent'):
        RoPERecurrentModel(cudnn_recurrent=0)
