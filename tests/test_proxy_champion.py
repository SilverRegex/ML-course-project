"""CPU checks for physical event labels, censoring and matched champion controls."""
import copy
import math
from unittest.mock import patch

import pytest
import torch

from nfl_champion import ChampionModel
from nfl_exploration_common import request_mask
from nfl_leading_objectives import leading_objective
from nfl_proxy_champion import ChampionProxyModel, PROXIES, proxy_targets


CONFIG = dict(hidden_dim=16, horizon=12, feature_multiplier=2, decoder_dim=4, layers=1, heads=4, dropout=.2)


@pytest.fixture(autouse=True)
def rng():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(738)
        yield


def batch():
    b, p, h = 4, 5, CONFIG['horizon']
    active = torch.tensor([[True, True, True, True, False]]).expand(b, -1).clone()
    static = torch.randn(b, p, 12)
    static[..., :4] = torch.eye(4)[[0, 0, 1, 2, 0]]
    history = torch.ones(b, 20, dtype=torch.bool)
    history[3, -3] = False
    pos = torch.zeros(b, p, 20, 2, dtype=torch.float64)
    pos[..., 0] = torch.arange(-19, 1).double() * .5
    pos[:, 2, :, 0] *= -1
    pos[:, 2, :, 1] += 10
    pos[:, -1] = torch.nan
    pos[3, :, -3] = torch.nan
    target = torch.zeros(b, p, h, 2)
    target[..., 0] = torch.arange(1, h + 1).float() * .5
    target[:, 2, :, 0] *= -1
    data = dict(dynamic=torch.randn(b, p, 20, 10), static=static, positions=pos,
                ball=torch.tensor([[10., 0.]]).expand(b, -1).clone(), player_mask=active,
                history_mask=history, forecast_shift=torch.tensor([0, 0, 3, 0]),
                forecast_horizon=torch.tensor([12, 10, 12, 12]),
                requested_player_mask=active & torch.tensor([True, True, True, False, False]),
                target_mean=torch.tensor([2., -1.]), target_std=torch.tensor([2., 4.]))
    data['target_mask'] = request_mask(data, h)
    data['target'] = ((target - data['target_mean']) / data['target_std']).masked_fill(~data['target_mask'][..., None], torch.nan)
    return data


def set_chords(data, chords, player=0):
    """Invert the trailing three-frame difference to prescribe exact test chords."""
    positions = list(data['positions'][0, player, -3:].unbind())
    for vx, vy in chords:
        positions.append(positions[-3] + .3 * torch.tensor([vx, vy], dtype=torch.float64))
    displacement = torch.stack(positions[3:]) - data['positions'][0, player, -1]
    data['target'] = data['target'].double()
    data['target'][0, player] = (displacement - data['target_mean']) / data['target_std']


@pytest.mark.parametrize('proxy', ['turn', 'brake'])
def test_hazard_first_sustained_event_and_confirmed_risk_prefix(proxy):
    data = batch()
    normal = (5., 0.)
    hit = (0., 5.) if proxy == 'turn' else (1., 0.)
    path = [hit, normal, normal, hit, hit, normal, hit, hit, normal, normal, normal, hit]
    set_chords(data, path)
    events, risk = proxy_targets(data, proxy)
    assert events.nonzero().tolist() == [[0, 0, 3]]  # onset frame 4, confirmed at 5
    assert risk[0, 0].tolist() == [True] * 4 + [False] * 7
    assert risk[0, 1].all() and not events[0, 1].any()
    assert not risk[1:].any() and not risk[:, 2:].any()

    data['target_mask'][0, 0, 3] = False
    data['target'][0, 0, 3] = torch.nan
    events, risk = proxy_targets(data, proxy)
    assert not events.any()
    assert risk[0, 0].tolist() == [True, True] + [False] * 9
    data['target_mask'][0, 0, 3] = True
    set_chords(data, [normal] * 10 + [hit, hit])
    events, risk = proxy_targets(data, proxy)
    assert events.nonzero().tolist() == [[0, 0, 10]] and risk[0, 0].all()


def test_heading_wrap_speed_and_release_eligibility():
    data = batch()
    # The first two headings exceed the angle cutoff but are too slow. Frames
    # 3 and 4 lie just below it. Frames 5 and 6 exceed it on opposite sides.
    def chord(angle, speed):
        return speed * math.cos(math.radians(angle)), speed * math.sin(math.radians(angle))
    set_chords(data, [(0., 1.9)] * 2 + [chord(34.99, 5.)] * 2 +
               [chord(-35.01, 2.01), chord(35.01, 2.01)] + [(5., 0.)] * 6)
    events, _ = proxy_targets(data, 'turn')
    assert events.nonzero().tolist() == [[0, 0, 4]]
    # A per-frame angle wrapping from +179 to -179 degrees is a small turn.
    data['positions'][0, 0, :, :2] = torch.arange(-19, 1).double()[:, None] * torch.tensor(chord(179, .5))
    set_chords(data, [chord(-179, 5.)] * 12)
    assert not proxy_targets(data, 'turn')[0].any()
    data['positions'][0, 0, -4, 0] = -.375  # release speed <2 (and <3)
    assert not proxy_targets(data, 'turn')[1][0, 0].any()
    assert not proxy_targets(data, 'brake')[1][0, 0].any()
    data['positions'][0, 0, -4, :2] = torch.tensor([-.75, 0.])
    assert proxy_targets(data, 'turn')[1][0, 0, 0] and not proxy_targets(data, 'brake')[1][0, 0].any()


def test_gap_residuals_and_distinct_label_requirements_in_yards():
    data = batch()
    for player, displacement in [(0, [4., 0.]), (2, [-2., -2.])]:
        data['target'][0, player, 9] = (torch.tensor(displacement) - data['target_mean']) / data['target_std']
    # Direct endpoint supervision survives an interior gap in both labels.
    data['target_mask'][0, :3, 4] = False
    data['target'][0, :3, 4] = torch.nan
    receiver, rmask = proxy_targets(data, 'receiver_gap')
    ball, bmask = proxy_targets(data, 'ball_gap')
    assert rmask.nonzero().tolist() == bmask.nonzero().tolist() == [[0, 0], [0, 1]]
    assert receiver[0, 0].item() == pytest.approx(10. - math.sqrt(200.), abs=1e-10)
    assert ball[0, 0].item() == pytest.approx(1.)
    data['target_mask'][0, 2, 9] = False
    data['target'][0, 2, 9] = torch.nan
    assert not proxy_targets(data, 'receiver_gap')[1].any()
    assert torch.equal(proxy_targets(data, 'ball_gap')[1], bmask)
    data['target_mask'][0, 0, 9] = False
    assert proxy_targets(data, 'ball_gap')[1].nonzero().tolist() == [[0, 1]]
    data['static'][0, 2, :4] = torch.tensor([0., 0., 0., 1.])
    data['target_mask'][0, 2, 9] = True
    data['target'][0, 2, 9] = 0.
    assert not proxy_targets(data, 'receiver_gap')[1].any()


@pytest.mark.parametrize('proxy', PROXIES)
def test_all_heads_matched_rng_and_forward_exactly_champion(proxy):
    data = batch()
    seed = torch.random.get_rng_state()
    direct = ChampionModel(**CONFIG)
    after_init = torch.random.get_rng_state()
    torch.random.set_rng_state(seed)
    control = ChampionProxyModel(**CONFIG)
    torch.random.set_rng_state(seed)
    net = ChampionProxyModel(**CONFIG, proxy=proxy)
    assert torch.equal(torch.random.get_rng_state(), after_init)
    for key, value in net.state_dict().items():
        assert torch.equal(value, control.state_dict()[key])
    for key, value in direct.state_dict().items():
        assert torch.equal(value, net.backbone.state_dict()[key])
    # All four heads, in every control, must be unreachable from inference.
    def forbidden(*args):
        raise AssertionError('Unexpected proxy calculation in forward')
    for head in net.proxy_heads.values():
        head.register_forward_hook(forbidden)
    data.update(target=object(), target_mask=object(), positions=object())
    with patch('nfl_proxy_champion.proxy_targets', side_effect=forbidden):
        original, actual = direct.eval()(data), net.eval()(data)
    assert original.keys() == actual.keys()
    for key in original:
        assert torch.equal(original[key], actual[key])


@pytest.mark.parametrize('proxy', PROXIES)
def test_training_exact_main_dropout_and_proxy_gradients(proxy):
    data = batch()
    net = ChampionProxyModel(**CONFIG, proxy=proxy).train()
    direct = copy.deepcopy(net.backbone)
    seed = torch.random.get_rng_state()
    original = leading_objective(direct(data), data, kind='temporal_huber')['loss']
    after = torch.random.get_rng_state()
    torch.random.set_rng_state(seed)
    result = net.training_objective(data)
    assert torch.equal(result['position_loss'], original) and torch.equal(after, torch.random.get_rng_state())
    assert all(torch.equal(a, b) for a, b in zip(direct.buffers(), net.backbone.buffers(), strict=True))
    if proxy == 'none':
        assert torch.equal(result['loss'], original) and result['proxy_count'] == 0
        result['loss'].backward()
        assert all(p.grad is None for p in net.proxy_heads.parameters())
        return
    assert result['proxy_count'] > 0
    torch.testing.assert_close(result['loss'], original + .1 * result['proxy_loss'], rtol=0, atol=0)
    result['proxy_loss'].backward()
    assert net.backbone.encoder.layers[0].linear2.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in net.backbone.pred_sequence_layer.parameters())
    for name, head in net.proxy_heads.items():
        if name == proxy:
            assert torch.isfinite(head.weight.grad).all() and head.weight.grad.abs().sum() > 0
        else:
            assert all(p.grad is None for p in head.parameters())


@pytest.mark.parametrize('proxy', PROXIES[1:])
def test_no_eligible_short_or_shifted_rows_keep_primary_loss(proxy):
    data = batch()
    data['forecast_shift'][0] = 4
    net = ChampionProxyModel(**CONFIG, proxy=proxy).eval()
    result = net.training_objective(data)
    assert result['proxy_count'] == result['proxy_loss'] == 0
    assert torch.equal(result['loss'], result['position_loss'])
    result['loss'].backward()
    assert net.backbone.head.head_mu[0].weight.grad.abs().sum() > 0
    assert not net.proxy_heads[proxy].weight.grad.any()
    data['target_mask'][0, -1, 4] = True
    with pytest.raises(ValueError, match='subset'):
        proxy_targets(data, proxy)
