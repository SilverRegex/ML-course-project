import pytest
import torch

from nfl_champion import ChampionModel
from nfl_discovery_encoder import DiscoveryEncoderModel
from nfl_exploration_common import request_mask


@pytest.fixture
def batch():
    torch.manual_seed(57)
    b, p = 2, 3
    active = torch.tensor([[True, True, False], [True, True, True]])
    history = torch.arange(20)[None] >= torch.tensor([[0], [15]])
    observed = active[..., None] & history[:, None]
    data = {'dynamic': torch.randn(b, p, 20, 10), 'static': torch.randn(b, p, 12),
            'positions': torch.randn(b, p, 20, 2), 'velocities': torch.randn(b, p, 20, 2),
            'orientation': torch.randn(b, p, 20, 2), 'ball': torch.randn(b, 2),
            'player_mask': active, 'history_mask': history,
            'requested_player_mask': active, 'forecast_horizon': torch.tensor([5, 3]),
            'target_mean': torch.tensor([.4, -.7]), 'target_std': torch.tensor([2., 3.])}
    for name in ('dynamic', 'positions', 'velocities', 'orientation'):
        data[name] = data[name].masked_fill(~observed[..., None], 0.)
    data['target_mask'] = request_mask(data, 5)
    data['target'] = torch.randn(b, p, 5, 2)
    data['auxiliary_target'] = torch.randn(b, p, 5, 4)
    return data


def model(direction):
    return DiscoveryEncoderModel(hidden_dim=16, horizon=5, direction=direction,
                                 feature_multiplier=2, decoder_dim=4, layers=1,
                                 heads=4, dropout=0, history_width=8)


@pytest.mark.parametrize('direction', ['early_interaction', 'dual_timescale', 'multi_token'])
def test_backward_and_observation_only(batch, direction):
    torch.set_num_threads(1)
    m = model(direction).eval()
    first = m(batch)['mean']
    poisoned = dict(batch, target=torch.full_like(batch['target'], float('nan')),
                    target_mask=~batch['target_mask'])
    torch.testing.assert_close(first, m(poisoned)['mean'], rtol=0, atol=0)
    out = m.training_objective(batch)
    out['loss'].backward()
    assert torch.isfinite(out['loss'])
    branch = [(n, p) for n, p in m.named_parameters() if not n.startswith('backbone.')]
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for _, p in branch)
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)


@pytest.mark.parametrize('direction', ['early_interaction', 'dual_timescale', 'multi_token'])
def test_masked_history_and_permutation(batch, direction):
    torch.set_num_threads(1)
    m = model(direction).eval()
    with torch.no_grad():
        first = m(batch)['mean']
        altered = {k: v.clone() for k, v in batch.items()}
        observed = batch['player_mask'][..., None] & batch['history_mask'][:, None]
        for k in ('dynamic', 'positions', 'velocities', 'orientation'):
            altered[k] = altered[k].masked_fill(~observed[..., None], float('nan'))
        torch.testing.assert_close(first, m(altered)['mean'], rtol=0, atol=0)
        perm = torch.tensor([2, 0, 1])
        for k in ('dynamic', 'static', 'positions', 'velocities', 'orientation',
                  'player_mask', 'requested_player_mask'):
            altered[k] = batch[k][:, perm]
        torch.testing.assert_close(first[:, perm], m(altered)['mean'], rtol=2e-5, atol=2e-5)


def test_early_interaction_responds_to_neighbor_history(batch):
    torch.set_num_threads(1)
    m = model('early_interaction').eval()
    clean = {k: v for k, v in batch.items() if k not in ('target', 'target_mask', 'auxiliary_target')}
    other = dict(clean)
    other['dynamic'] = clean['dynamic'].clone()
    other['dynamic'][:, 1, :10] += 3
    a = m._early(clean, clean['player_mask'][..., None] & clean['history_mask'][:, None])
    b = m._early(other, clean['player_mask'][..., None] & clean['history_mask'][:, None])
    assert (a[0, 0, :10] - b[0, 0, :10]).abs().max() > 1e-5


def test_wrong_request_mask_fails(batch):
    bad = dict(batch, target_mask=~batch['target_mask'])
    with pytest.raises(ValueError, match='exactly'):
        model('multi_token').training_objective(bad)


def test_zero_early_update_preserves_source_padding_training_batchnorm(batch):
    torch.set_num_threads(1)
    m = model('early_interaction').train()
    baseline = ChampionModel(hidden_dim=16, horizon=5, feature_multiplier=2,
                             decoder_dim=4, layers=1, heads=4, dropout=0).train()
    with torch.no_grad():
        m.to_features.weight.zero_()
    baseline.load_state_dict(m.backbone.state_dict())
    batch['static'][0, 2] = torch.arange(12.)
    torch.testing.assert_close(m(batch)['mean'], baseline(batch)['mean'], rtol=0, atol=0)
