"""CPU semantic checks on synthetic data; no forecasting/calibration claim."""

import copy
import math

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from nfl_champion_context import ChampionObservationEncoder
from nfl_discovery_intent import DiscoveryIntentModel
from nfl_exploration_common import observation_inputs, request_mask


@pytest.fixture(autouse=True)
def isolated_cpu():
    old = torch.get_num_threads()
    state = torch.random.get_rng_state()
    torch.set_num_threads(1)
    torch.random.default_generator.manual_seed(731)
    yield
    torch.random.set_rng_state(state)
    torch.set_num_threads(old)


def batch():
    gen = torch.Generator(device='cpu').manual_seed(912)
    def normal(*shape):
        return torch.randn(*shape, generator=gen)
    player = torch.tensor([[True, True, False], [True, True, True]])
    history = torch.arange(20)[None] >= torch.tensor([[3], [7]])
    result = dict(dynamic=normal(2, 3, 20, 10), static=normal(2, 3, 12),
                  player_mask=player, history_mask=history,
                  positions=normal(2, 3, 20, 2), velocities=normal(2, 3, 20, 2),
                  orientation=normal(2, 3, 20, 2), ball=normal(2, 2),
                  target_mean=torch.tensor([2.5, -1.25]), target_std=torch.tensor([4., 2.]),
                  requested_player_mask=torch.tensor([[True, False, False], [False, True, True]]),
                  forecast_horizon=torch.tensor([4, 2]), forecast_shift=torch.tensor([0, 5]))
    result['target_mask'] = request_mask(result, 4)
    result['target'] = normal(2, 3, 4, 2).masked_fill(~result['target_mask'][..., None], torch.nan)
    return result


def model(**kwargs):
    return DiscoveryIntentModel(hidden_dim=16, horizon=4, intents=3, heads=4,
                                feature_multiplier=2, layers=1, dropout=0., **kwargs)


def test_strong_encoder_finite_backward_and_real_optimizer_update():
    data, net = batch(), model().train()
    assert isinstance(net.encoder, ChampionObservationEncoder)
    generator = torch.Generator(device='cpu').manual_seed(123)
    rng = generator.get_state().clone()
    result = net.training_objective(data, generator)
    assert torch.equal(rng, generator.get_state())
    assert all(value.ndim == 0 and torch.isfinite(value) for value in result.values())
    assert result['valid_coordinate_count'] == 16
    torch.testing.assert_close(result['loss'], result['mean_mse'] + 0.1 * result['scene_nll'])
    before = net.route_velocity.weight.detach().clone()
    result['loss'].backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    assert net.encoder.sequence_stem.stem.weight.grad.abs().sum() > 0
    assert net.intent_embedding.grad.abs().sum() > 0
    assert net.scene_logits[-1].weight.grad.abs().sum() > 0
    assert net.route_raw_variance.weight.grad.abs().sum() > 0
    torch.optim.SGD(net.parameters(), lr=1e-3).step()
    assert not torch.equal(before, net.route_velocity.weight)


def test_forward_no_labels_masks_variance_and_deterministic_checkpoint():
    data, net = batch(), model().eval()
    clean = observation_inputs(data)
    poison = dict(clean, target=object(), target_mask=object(), auxiliary_target=object())
    with torch.no_grad():
        expected = net(clean)
        actual = net(poison)
    for key in expected:
        if isinstance(expected[key], torch.Tensor):
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
    mask = data['target_mask']
    assert torch.equal(actual['forecast_mask'], mask)
    assert actual['mean'].shape == (2, 3, 4, 2)
    assert actual['auxiliary_mean'].shape == (2, 3, 4, 4)
    assert actual['auxiliary_placeholders']
    assert not actual['auxiliary_mean'].any()
    assert not actual['mean'][~mask].any()
    assert not actual['variance'][~mask].any()
    assert (actual['variance'][mask] > 0).all()
    torch.testing.assert_close(F.softplus(actual['raw_variance'][mask]), actual['variance'][mask])
    clone = model().eval()
    clone.load_state_dict(copy.deepcopy(net.state_dict()))
    torch.testing.assert_close(clone(clean)['mean'], actual['mean'], rtol=0, atol=0)
    # Deterministic forward consumes no global RNG in evaluation.
    rng = torch.random.get_rng_state().clone()
    clone(clean)
    assert torch.equal(rng, torch.random.get_rng_state())


def test_weighted_physical_mean_not_argmax_and_clock_excludes_shift():
    data, net = batch(), model().eval()
    with torch.no_grad():
        net.route_velocity.weight.zero_()
        net.route_velocity.bias.copy_(torch.tensor([3., -2.]))
    output = net(data)
    physical = output['mean'] * data['target_std'] + data['target_mean']
    expected = torch.arange(1, 5)[None, None, :, None] * 0.1 * torch.tensor([3., -2.])
    torch.testing.assert_close(physical[data['target_mask']], expected.expand_as(physical)[data['target_mask']])
    # Different shift conditions cannot add spurious displacement time.
    changed = dict(data, forecast_shift=torch.tensor([40, 50]))
    torch.testing.assert_close(net(changed)['mean'], output['mean'])

    class AlternativeVelocities(nn.Module):
        def forward(self, decoded):
            v = decoded.new_tensor([[-4., -2.], [8., 6.], [12., -8.]])
            return v[None, None, :, None].expand(*decoded.shape[:-1], 2)

    net.route_velocity = AlternativeVelocities()
    with torch.no_grad():
        net.scene_logits[-1].weight.zero_()
        net.scene_logits[-1].bias.copy_(torch.tensor([.2, .3, .5]).log())
    output = net(data)
    physical = output['mean'] * data['target_std'] + data['target_mean']
    expected = torch.arange(1, 5)[None, None, :, None] * .1 * torch.tensor([7.6, -2.6])
    torch.testing.assert_close(physical[data['target_mask']], expected.expand_as(physical)[data['target_mask']])
    torch.testing.assert_close(output['scene_weights'], torch.tensor([[.2, .3, .5]]).expand(2, 3))
    assert not torch.allclose(physical[0, 0, 0], torch.tensor([1.2, -.8]))


def test_joint_scene_likelihood_matches_explicit_gaussian_density_and_mse():
    data, net = batch(), model().eval()
    output = net(data)
    loss = net.training_objective(data)
    mask = data['target_mask']
    count, scene_nll = 0, 0.
    mse = 0.
    # Independent reference with torch.distributions, one shared latent per play.
    for index in range(2):
        chosen = mask[index]
        target = data['target'][index][chosen].double() * data['target_std'].double() + data['target_mean'].double()
        component_densities = []
        for intent in range(3):
            mean = output['component_mean'][index, :, intent][chosen].double() * data['target_std'].double() + data['target_mean'].double()
            scale = output['component_variance'][index, :, intent][chosen].double().sqrt() * data['target_std'].double()
            component_densities.append(torch.distributions.Normal(mean, scale).log_prob(target).sum())
        scene_nll -= torch.logsumexp(output['scene_weights'][index].double().log() + torch.stack(component_densities), 0)
        mean = output['mean'][index][chosen].double() * data['target_std'].double() + data['target_mean'].double()
        mse += (mean - target).square().sum()
        count += target.numel()
    torch.testing.assert_close(loss['scene_nll'].double(), scene_nll / count, rtol=2e-6, atol=2e-6)
    torch.testing.assert_close(loss['mean_mse'].double(), mse / count, rtol=2e-6, atol=2e-6)


def test_missing_labels_are_never_consumed_and_masks_must_match_exactly():
    data, net = batch(), model().eval()
    reference = net.training_objective(data)
    changed = copy.deepcopy(data)
    changed['target'][~data['target_mask']] = torch.inf
    changed['auxiliary_target'] = object()
    for key, value in reference.items():
        torch.testing.assert_close(value, net.training_objective(changed)[key], rtol=0, atol=0)
    changed['target_mask'][0, 0, 0] = False
    with pytest.raises(ValueError, match='exactly match'):
        net.training_objective(changed)
    changed = copy.deepcopy(data)
    changed['target'][0, 0, 0] = torch.nan
    with pytest.raises(ValueError, match='Nonfinite requested'):
        net.training_objective(changed)


def test_context_player_changes_scene_intents_player_permutation_and_request_independence():
    data, net = batch(), model().eval()
    original = net(data)
    changed = copy.deepcopy(data)
    changed['dynamic'][0, 1] += 2.0  # Real but unrequested context player.
    changed['static'][0, 1] += 3.0
    actual = net(changed)
    assert not torch.allclose(original['scene_logits'][0], actual['scene_logits'][0], atol=1e-7, rtol=1e-7)
    assert not torch.allclose(original['mean'][0, 0], actual['mean'][0, 0], atol=1e-7, rtol=1e-7)
    changed = copy.deepcopy(data)
    changed['requested_player_mask'][0, 1] = True
    changed['forecast_horizon'][1] = 4
    extended = net(changed)
    torch.testing.assert_close(extended['scene_weights'], original['scene_weights'])
    torch.testing.assert_close(extended['mean'][data['target_mask']], original['mean'][data['target_mask']])
    permutation = torch.tensor([2, 0, 1])
    changed = copy.deepcopy(data)
    for key in ('dynamic', 'static', 'player_mask', 'requested_player_mask', 'positions', 'velocities', 'orientation'):
        changed[key] = data[key][:, permutation]
    actual = net(changed)
    torch.testing.assert_close(actual['mean'], original['mean'][:, permutation], atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(actual['scene_weights'], original['scene_weights'], atol=2e-6, rtol=2e-5)


def test_mean_risk_has_no_variance_gradient_and_no_hidden_auxiliary():
    data, net = batch(), model(scene_nll_weight=0).eval()
    result = net.training_objective(data)
    assert result['scene_nll'] == 0
    assert result['auxiliary_weight'] == 0
    result['loss'].backward()
    assert net.route_raw_variance.weight.grad is None
    assert net.route_velocity.weight.grad.abs().sum() > 0
    assert net.scene_logits[-1].weight.grad.abs().sum() > 0
    baseline = result['mean_mse'].detach()
    with torch.no_grad():
        net.route_raw_variance.bias.fill_(1000)
        net.route_raw_variance.weight.zero_()
    torch.testing.assert_close(net.training_objective(data)['mean_mse'], baseline, rtol=0, atol=0)


def test_physical_loss_invariant_to_target_normalization_and_total_variance_law():
    data, net = batch(), model().eval()
    original = net(data)
    loss = net.training_objective(data)
    std, center = data['target_std'], data['target_mean']
    physical_mean = original['mean'] * std + center
    components = original['component_mean'] * std + center
    within = original['component_variance'] * std.square()
    weights = original['scene_weights'][:, None, :, None, None]
    expected_variance = (weights * (within + (components - physical_mean[:, :, None]).square())).sum(2)
    mask = data['target_mask']
    torch.testing.assert_close((original['variance'] * std.square())[mask], expected_variance[mask])
    changed = copy.deepcopy(data)
    changed['target_std'] = torch.tensor([.7, 11.])
    changed['target_mean'] = torch.tensor([-8., 10.])
    changed['target'] = ((data['target'] * std + center - changed['target_mean'])
                         / changed['target_std'])
    actual = net(changed)
    torch.testing.assert_close((actual['mean'] * changed['target_std'] + changed['target_mean'])[mask],
                               physical_mean[mask], rtol=2e-5, atol=2e-6)
    actual_loss = net.training_objective(changed)
    for key in ('loss', 'mean_mse', 'scene_nll', 'intent_spread'):
        torch.testing.assert_close(actual_loss[key], loss[key], rtol=2e-5, atol=2e-6)


def test_padding_and_unrequested_label_gradients_are_zero_but_context_is_trainable():
    data, net = batch(), model().eval()
    observed = data['player_mask'][..., None] & data['history_mask'][:, None]
    data['dynamic'][~observed] = torch.nan
    data['static'][~data['player_mask']] = torch.inf
    data['dynamic'].requires_grad_()
    data['static'].requires_grad_()
    data['target'].requires_grad_()
    net.training_objective(data)['loss'].backward()
    assert torch.isfinite(data['dynamic'].grad).all()
    assert not data['dynamic'].grad[~observed].any()
    assert not data['static'].grad[~data['player_mask']].any()
    assert not data['target'].grad[~data['target_mask']].any()
    assert data['target'].grad[data['target_mask']].abs().sum() > 0
    assert data['dynamic'].grad[0, 1, data['history_mask'][0]].abs().sum() > 0


def test_shared_scene_prior_penalizes_incompatible_players_not_independent_choices():
    data, net = batch(), model().eval()
    # Two players require opposing modes. A joint latent cannot pick one per player.
    data['requested_player_mask'][:] = False
    data['requested_player_mask'][0, :2] = True
    data['requested_player_mask'][1, :2] = True
    data['forecast_horizon'][:] = 1
    data['target_mask'] = request_mask(data, 4)
    data['target'].zero_()
    mean = torch.zeros(2, 3, 4, 2)
    component = torch.zeros(2, 3, 3, 4, 2)
    component[:, 0, 1:] = 20
    component[:, 1, 0] = 20
    # Normalize to std=1 to make the manually specified physical density explicit.
    data['target_std'][:] = 1
    data['target_mean'][:] = 0
    fake = dict(mean=mean, component_mean=component,
                component_variance=torch.ones_like(component), scene_logits=torch.zeros(2, 3),
                scene_weights=torch.full((2, 3), 1 / 3), forecast_mask=data['target_mask'])
    net.forward = lambda _: fake
    result = net.training_objective(data)
    # Each whole-scene component has two coordinates with error 20.
    expected = .5 * math.log(2 * math.pi) + 100
    assert result['scene_nll'].item() == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize('kwargs', [dict(direction='mean_scale_separation'), dict(intents=1),
                                   dict(intents=17), dict(horizon=0), dict(horizon=257),
                                   dict(scene_nll_weight=-1), dict(mean_mse_weight=0),
                                   dict(physical_variance_floor=0)])
def test_bad_configuration_fails_fast(kwargs):
    with pytest.raises(ValueError):
        DiscoveryIntentModel(**kwargs)


def test_bad_shift_fails_and_absent_shift_is_zero():
    data, net = batch(), model().eval()
    data['forecast_shift'] = torch.zeros(2, dtype=torch.int64)
    baseline = net(data)['mean']
    del data['forecast_shift']
    torch.testing.assert_close(net(data)['mean'], baseline)
    data['forecast_shift'] = torch.tensor([-.1, .2])
    with pytest.raises(ValueError, match='forecast_shift'):
        net(data)
