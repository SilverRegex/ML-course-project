import copy

import pytest
import torch

from nfl_champion import ChampionModel
from nfl_exploration_common import request_mask
from nfl_leading_objectives import leading_objective
from nfl_role_decomposition import RoleDecompositionModel


CONFIG = dict(hidden_dim=16, horizon=6, feature_multiplier=2, decoder_dim=4, layers=1, heads=4, dropout=.2)


@pytest.fixture(autouse=True)
def isolated_rng():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(319)
        yield


def batch():
    active = torch.tensor([[True, True, True, False], [True, True, False, True]])
    history = torch.arange(20)[None] >= torch.tensor([[3], [6]])
    observed = active[..., None] & history[:, None]
    static = torch.randn(2, 4, 12)
    roles = torch.tensor([[0, 1, 3, 2], [1, 0, 2, 2]])
    static[..., :4] = torch.nn.functional.one_hot(roles, 4).float() * active[..., None]
    static[..., 4:10] = torch.randn(2, 1, 6)
    static[..., 10:].masked_fill_(~active[..., None], 0.)
    data = dict(dynamic=torch.randn(2, 4, 20, 10).masked_fill(~observed[..., None], 0.), static=static,
                player_mask=active, history_mask=history, requested_player_mask=active.clone(),
                forecast_horizon=torch.tensor([6, 4]), target_std=torch.tensor([2., 3.5]),
                target_mean=torch.tensor([1.25, -.5]))
    data['requested_player_mask'][1, 0] = False
    data['target_mask'] = request_mask(data, 6)
    data['target'] = torch.randn(2, 4, 6, 2).masked_fill(~data['target_mask'][..., None], torch.nan)
    return data


@pytest.mark.parametrize('train', [False, True])
def test_champion_and_both_controls_have_exact_initial_output_and_rng(train):
    data = batch()
    seed = torch.random.get_rng_state()
    base = ChampionModel(**CONFIG).train(train)
    after_initialization = torch.random.get_rng_state()
    expected = base(data)
    after_forward = torch.random.get_rng_state()
    states = []
    for mode in ('role', 'shared'):
        torch.random.set_rng_state(seed)
        net = RoleDecompositionModel(mode=mode, adapter_dim=5, **CONFIG).train(train)
        assert torch.equal(torch.random.get_rng_state(), after_initialization)
        actual = net(dict(data, target=object(), target_mask=object(), auxiliary_target=object()))
        assert torch.equal(torch.random.get_rng_state(), after_forward)
        assert expected.keys() == actual.keys() and all(torch.equal(actual[k], expected[k]) for k in expected)
        assert all(torch.equal(a, b) for a, b in zip(net.backbone.buffers(), base.buffers(), strict=True))
        states.append(net.state_dict())
    assert states[0].keys() == states[1].keys() and all(torch.equal(v, states[1][k]) for k, v in states[0].items())


@pytest.mark.parametrize('mode', ['role', 'shared'])
def test_actual_source_role_bits_and_request_mask_route_frame_specific_adjustments(mode):
    net, data = RoleDecompositionModel(mode=mode, **CONFIG).eval(), batch()
    with torch.no_grad():
        first = torch.arange(1, 13).float().reshape(6, 2) / 4.
        other = -2. * first.flip([0, 1])
        net.adapters['defender'][-1].bias.copy_(first.flatten())
        net.adapters['receiver'][-1].bias.copy_(other.flatten())
        base, out = net.backbone(data), net(data)
        expected = base['mean'].clone()
        for play, player, frame in data['target_mask'].nonzero().tolist():
            part = (first + other) / 2
            if mode == 'role' and data['static'][play, player, 0] == 1:
                part = first
            if mode == 'role' and data['static'][play, player, 1] == 1:
                part = other
            expected[play, player, frame] += part[frame]
        assert torch.equal(out['mean'], expected)
        assert all(torch.equal(out[key], base[key]) for key in base if key != 'mean')


@pytest.mark.parametrize('mode', ['role', 'shared'])
@pytest.mark.parametrize('role,name', [(0, 'defender'), (1, 'receiver')])
def test_physical_huber_label_masks_and_head_gradient_routing(mode, role, name):
    net, data = RoleDecompositionModel(mode=mode, **CONFIG).eval(), batch()
    data['target_mask'] &= data['static'][..., role, None].bool()
    data['target_mask'][..., 1] = False
    data['target'].masked_fill_(~data['target_mask'][..., None], torch.nan)
    # Make the feature dependence visible on this backward pass.
    for head in net.adapters.values():
        torch.nn.init.normal_(head[-1].weight, std=.02)
    expected = leading_objective(net(data), data, kind='temporal_huber', delta_yards=.5, time_decay=.03)
    result = net.training_objective(data)
    assert result.keys() == expected.keys() and torch.equal(result['loss'], expected['loss'])
    result['loss'].backward()
    for kind, head in net.adapters.items():
        used = mode == 'shared' or kind == name
        assert all(torch.isfinite(p.grad).all() for p in head.parameters())
        assert all(bool(p.grad.abs().sum()) == used for p in head.parameters())
    assert net.backbone.encoder.layers[0].linear2.weight.grad.abs().sum() > 0
    data['target_mask'][0, 3, 0] = True
    with pytest.raises(ValueError, match='subset'):
        net.training_objective(data)


@pytest.mark.parametrize('mode', ['role', 'shared'])
def test_permutation_and_detached_padding(mode):
    data = batch()
    net = RoleDecompositionModel(mode=mode, **CONFIG).eval()
    for head in net.adapters.values():
        torch.nn.init.normal_(head[-1].weight, std=.02)
    observed = data['history_mask'][:, None] & data['player_mask'][..., None]
    data['dynamic'][~observed] = torch.nan
    data['static'][~data['player_mask']] = torch.nan
    data['static'].requires_grad_()
    data['dynamic'].requires_grad_()
    out = net(data)['mean']
    assert torch.isfinite(out).all()
    out[data['target_mask']].sum().backward()
    assert not data['static'].grad[~data['player_mask']].any() and not data['dynamic'].grad[~observed].any()
    perm = [3, 0, 2, 1]
    changed = dict(data)
    for key in ['dynamic', 'static', 'player_mask', 'requested_player_mask']:
        changed[key] = data[key][:, perm]
    torch.testing.assert_close(net(changed)['mean'], out[:, perm], atol=2e-6, rtol=2e-5)


def test_signed_role_residuals_learn_with_equal_post_attention_features():
    net = RoleDecompositionModel(mode='role', adapter_dim=4, **dict(CONFIG, dropout=0.)).eval()
    data = batch()
    # Give a receiver and defender identical observations after projection. The
    # explicit final routing is the only remaining way to learn opposite signs.
    with torch.no_grad():
        net.backbone.feature_stem[0].weight[:, :4] = 0.
        data['dynamic'][:, 1] = data['dynamic'][:, 0]
        data['static'][:, 1, 4:] = data['static'][:, 0, 4:]
        data['requested_player_mask'].zero_()
        data['requested_player_mask'][:, :2] = True
        data['target_mask'] = request_mask(data, 6)
        base = net.backbone(data)['mean']
        assert torch.equal(base[:, 0], base[:, 1])
        sign = data['static'][..., 0] - data['static'][..., 1]
        data['target'] = base.clone()
        data['target'][..., 0] += sign[..., None] * torch.arange(1, 7) / (6. * data['target_std'][0])
    net.backbone.requires_grad_(False)
    shared = copy.deepcopy(net)
    shared.mode = 'shared'
    for model in (net, shared):
        optimizer = torch.optim.Adam(model.adapters.parameters(), lr=.03)
        for _ in range(45):
            optimizer.zero_grad(set_to_none=True)
            model.training_objective(data)['loss'].backward()
            optimizer.step()
    with torch.no_grad():
        physical = (net(data)['mean'] - base) * data['target_std']
        assert physical[0, 0, -1, 0] > .8 and physical[0, 1, -1, 0] < -.8
        assert torch.equal(shared(data)['mean'][:, 0], shared(data)['mean'][:, 1])
