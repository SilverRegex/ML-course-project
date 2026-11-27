"""Receiver route semantics on CPU, including physical-unit likelihood checks."""
import copy

import pytest
import torch

from nfl_exploration_common import observation_inputs, request_mask
from nfl_receiver_response import ReceiverResponseModel


@pytest.fixture(autouse=True)
def local_rng():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(271)
        yield


def model(mode='alternatives'):
    return ReceiverResponseModel(hidden_dim=16, horizon=6, routes=3, response_width=8,
                                 response_mode=mode, feature_multiplier=2, decoder_dim=4,
                                 layers=1, heads=4, dropout=0.)


def batch():
    player = torch.tensor([[True, True, True, False], [False, True, True, True]])
    history = torch.arange(20)[None] >= torch.tensor([[4], [13]])
    observed = player[..., None] & history[:, None]
    roles = torch.tensor([[1, 0, 3, 0], [1, 2, 1, 0]])
    static = torch.randn(2, 4, 12)
    static[..., :4] = torch.nn.functional.one_hot(roles, 4).float()
    static[..., 4:10] = torch.randn(2, 1, 6)
    static[..., :4].masked_fill_(~player[..., None], 0.)
    static[..., 10:].masked_fill_(~player[..., None], 0.)
    data = dict(player_mask=player, history_mask=history, static=static, ball=torch.randn(2, 2),
                target_std=torch.tensor([2.7, .8]), target_mean=torch.tensor([-1.2, 1.8]),
                requested_player_mask=player.clone(), forecast_horizon=torch.tensor([6, 3]))
    for key, width in [('dynamic', 10), ('positions', 2), ('velocities', 2), ('orientation', 2)]:
        data[key] = torch.randn(2, 4, 20, width).masked_fill(~observed[..., None], 0.)
    data['target_mask'] = request_mask(data, 6)
    data['target'] = torch.randn(2, 4, 6, 2)
    return data


def test_route_marginal_and_control_have_same_parameters_and_different_responses():
    net, control, data = model().eval(), model('mean_only').eval(), batch()
    with torch.no_grad():
        # Three distinct bounded velocity offsets with deliberately unequal priors.
        net.route_velocity.weight.zero_()
        net.route_velocity.bias.copy_(torch.tensor([-3., 0., -3., 0., 0., 0., 0., 0., 2., 0., 2., 0.]))
        net.route_logits.weight.zero_()
        net.route_logits.bias.copy_(torch.tensor([-.5, .1, .7]))
        for param in net.response.parameters():
            param.zero_()
        net.response[0].weight[0, 2] = 10.  # x relative velocity, followed by SiLU
        net.response[-1].weight[0, 0] = .8
        control.load_state_dict(net.state_dict(), strict=True)
        full, single = net(data), control(data)
        proposal = net.backbone(data)['mean']
        physical = proposal * data['target_std'] + data['target_mean']
        receiver_path = physical[0, 0]
        routes, prior = full['route_paths_yards'][0], full['route_weights'][0]
        torch.testing.assert_close((prior[:, None, None] * routes).sum(0), receiver_path)
        assert (routes[0] - routes[2]).abs().max() > 1.

        # Independent scalar-network calculation, including the first step from the origin.
        defender_path = physical[0, 1]
        time = .1 * torch.arange(1, 7)
        def adjustment(paths):
            rel = paths[..., 0] - defender_path[:, 0]
            speed = torch.diff(rel, dim=-1, prepend=torch.zeros_like(rel[..., :1])) / .1
            return 2. * time * (.8 * torch.nn.functional.silu(speed)).tanh()

        per_route = adjustment(routes)
        actual = (full['mean'][0, 1, :, 0] - proposal[0, 1, :, 0]) * data['target_std'][0]
        torch.testing.assert_close(actual, (prior[:, None] * per_route).sum(0), rtol=2e-5, atol=2e-6)
        assert all((actual - branch).abs().max() > 1e-4 for branch in per_route)
        expected_single = adjustment(receiver_path)
        other = (single['mean'][0, 1, :, 0] - proposal[0, 1, :, 0]) * data['target_std'][0]
        torch.testing.assert_close(other, expected_single, rtol=2e-5, atol=2e-6)
        assert (actual - other).abs().max() > 1e-3
        for key in ('route_logits', 'route_paths_yards', 'route_std_yards'):
            torch.testing.assert_close(full[key], single[key], rtol=0, atol=0)


@pytest.mark.parametrize('mode', ['alternatives', 'mean_only'])
@pytest.mark.parametrize('second_receiver_labels', [False, True])
def test_single_trajectory_mixture_and_physical_defender_risk_with_partial_labels(mode, second_receiver_labels):
    net, data = model(mode).eval(), batch()
    data['target_mask'][0, 0, 1::2] = False
    data['target_mask'][1, 2, :] = False
    data['target_mask'][1, 2, 1] = second_receiver_labels
    data['target_mask'][0, 1, -1] = False
    out = net(data)
    assert all(value.dtype == torch.float32 for value in out.values() if value.is_floating_point())
    used = data['target_mask'] & (out['defender_mask'] | out['receiver_mask'])[..., None]
    data['target'][~used] = torch.nan
    result = net.training_objective(data)
    std, center = data['target_std'].double(), data['target_mean'].double()
    receiver_log_prob, count = torch.zeros((), dtype=torch.float64), 0
    for play, player in [(0, 0), (1, 2)]:
        frames = data['target_mask'][play, player]
        if not frames.any():
            continue
        truth = data['target'][play, player, frames].double() * std + center
        component = torch.distributions.Independent(torch.distributions.Normal(
            out['route_paths_yards'][play, :, frames].double(), out['route_std_yards'][play, :, frames].double()), 2)
        mixture = torch.distributions.MixtureSameFamily(
            torch.distributions.Categorical(logits=out['route_logits'][play].double()), component)
        receiver_log_prob += mixture.log_prob(truth)
        count += truth.numel()
    torch.testing.assert_close(result['receiver_nll'], -receiver_log_prob / count, rtol=1e-13, atol=1e-13)
    defense = data['target_mask'] & out['defender_mask'][..., None]
    error = (out['mean'][defense].double() - data['target'][defense].double()) * std
    torch.testing.assert_close(result['defender_mse'], error.square().mean().float())
    assert result['receiver_coordinates'] == count and result['defender_coordinates'] == error.numel()
    torch.testing.assert_close(result['loss'], result['defender_mse'] + .1 * result['receiver_nll'])


def test_only_observed_receiver_likelihood_trains_route_heads_and_defender_risk_trains_response():
    net, data = model().train(), batch()
    result = net.training_objective(data)
    result['defender_mse'].backward(retain_graph=True)
    for module in (net.route_context, net.route_logits, net.route_velocity, net.route_scale):
        assert all(p.grad is None for p in module.parameters())
    assert net.response[-1].weight.grad.abs().sum() > 0
    net.zero_grad(set_to_none=True)
    result['receiver_nll'].backward()
    for module in (net.route_context[0], net.route_logits, net.route_velocity, net.route_scale):
        assert torch.isfinite(module.weight.grad).all() and module.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in net.response.parameters())
    assert net.backbone.sequence_stem.stem.weight.grad.abs().sum() > 0
    net.zero_grad(set_to_none=True)
    data['target_mask'] &= ~net(data)['receiver_mask'][..., None]
    result = net.training_objective(data)
    result['loss'].backward()
    assert result['receiver_coordinates'] == result['receiver_nll'] == 0
    for module in (net.route_context, net.route_logits, net.route_velocity, net.route_scale):
        assert all(p.grad is None or not p.grad.any() for p in module.parameters())
    assert net.response[-1].weight.grad.abs().sum() > 0


@pytest.mark.parametrize('train', [False, True])
def test_missing_receiver_and_other_slots_preserve_source_champion_despite_poison_padding(train):
    net, data = model().train(train), batch()
    data['static'][0, 0, :4] = torch.tensor([0., 0., 0., 1.])  # absent in one play
    data['requested_player_mask'][0, 2] = False
    data['target_mask'] = request_mask(data, 6)
    baseline = copy.deepcopy(net.backbone)
    original = net(data)
    expected = baseline(data)
    altered = copy.deepcopy(data)
    invalid = ~(data['history_mask'][:, None] & data['player_mask'][..., None])
    for key, poison in [('dynamic', 800.), ('positions', torch.inf), ('velocities', torch.nan), ('orientation', -99.)]:
        altered[key].masked_fill_(invalid[..., None], poison)
    altered['static'][~data['player_mask']] = 1000.
    altered['static'][0, 3, 1] = torch.nan
    altered['target'] = altered['target_mask'] = altered['auxiliary_target'] = object()
    actual = net(altered)
    for key, value in actual.items():
        torch.testing.assert_close(value, original[key], rtol=0, atol=0)
    updated_slots = original['forecast_mask'] & original['defender_mask'][..., None]
    updated_slots[0] = False
    torch.testing.assert_close(actual['mean'][~updated_slots], expected['mean'][~updated_slots], rtol=0, atol=0)
    assert (actual['mean'][updated_slots] - expected['mean'][updated_slots]).abs().max() > 1e-5
    for key in ('raw_variance', 'auxiliary_mean', 'auxiliary_raw_variance'):
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
    assert not actual['route_weights'][0].any() and not actual['route_paths_yards'][0].any()
    assert net.training_objective(data)['defender_mse'].isfinite()


def test_eval_determinism_permutation_and_invalid_input_gradients():
    net, data = model().eval(), batch()
    data['dynamic'].requires_grad_()
    data['static'].requires_grad_()
    data['positions'].requires_grad_()
    state = torch.random.get_rng_state()
    first = net(observation_inputs(data))
    second = net(observation_inputs(data))
    assert torch.equal(torch.random.get_rng_state(), state)
    for key in first:
        torch.testing.assert_close(first[key], second[key], rtol=0, atol=0)
    first['mean'].sum().backward()
    invalid = ~(data['player_mask'][..., None] & data['history_mask'][:, None])
    assert not data['dynamic'].grad[invalid].any() and not data['positions'].grad[invalid].any()
    assert not data['static'].grad[~data['player_mask']].any()
    perm = [3, 2, 0, 1]
    changed = dict(data)
    for key in ('dynamic', 'static', 'positions', 'velocities', 'orientation', 'player_mask', 'requested_player_mask'):
        changed[key] = data[key][:, perm]
    torch.testing.assert_close(net(changed)['mean'], first['mean'][:, perm], rtol=1e-5, atol=2e-6)


@pytest.mark.parametrize('mode', ['alternatives', 'mean_only'])
def test_no_supervision_empty_and_invalid_masks_and_ambiguous_receiver(mode):
    net, data = model(mode).eval(), batch()
    data['target_mask'].zero_()
    data['target'].fill_(torch.nan)
    result = net.training_objective(data)
    assert result['loss'] == result['defender_coordinates'] == result['receiver_coordinates'] == 0
    result['loss'].backward()
    assert all(p.grad is None or torch.equal(p.grad, torch.zeros_like(p.grad)) for p in net.parameters())
    data['target_mask'][1, 3, 2] = True
    with pytest.raises(ValueError, match='Nonfinite supervised'):
        net.training_objective(data)
    data['target_mask'][1, 3, 5] = True
    with pytest.raises(ValueError, match='subset'):
        net.training_objective(data)
    data['static'][1, 1, :4] = torch.tensor([0., 1., 0., 0.])
    with pytest.raises(ValueError, match='Ambiguous'):
        net(data)
