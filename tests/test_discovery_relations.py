"""CPU mechanism/contract checks, not forecasting-gain evidence."""

from collections.abc import Mapping

import pytest
import torch

from nfl_champion import ChampionModel
from nfl_discovery_relations import DIRECTIONS, DiscoveryRelationsModel
from nfl_exploration_common import (
    OBSERVATION_FIELDS, observation_inputs, request_mask,
    validate_observations,
)


SMALL = dict(hidden_dim=16, horizon=5, feature_multiplier=2, decoder_dim=4,
             layers=1, heads=4, dropout=0., relation_dim=8, score_dim=4)


@pytest.fixture(scope='module', autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def rng():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2711)
        yield


@pytest.fixture
def batch():
    active = torch.tensor([[True, True, True, False], [True, False, True, False]])
    history = torch.arange(20)[None] >= torch.tensor([[12], [15]])
    observed = active[..., None] & history[:, None]
    angle = torch.randn(2, 4, 20)
    b = dict(
        dynamic=torch.randn(2, 4, 20, 10).masked_fill(~observed[..., None], 0.),
        static=torch.cat((torch.eye(4)[None].expand(2, -1, -1), torch.randn(2, 4, 8)), -1).masked_fill(~active[..., None], 0.),
        player_mask=active, history_mask=history,
        positions=(torch.randn(2, 4, 20, 2) + torch.tensor([40., 20.])).masked_fill(~observed[..., None], 0.),
        velocities=torch.randn(2, 4, 20, 2).masked_fill(~observed[..., None], 0.),
        orientation=torch.stack((angle.cos(), angle.sin()), -1).masked_fill(~observed[..., None], 0.),
        ball=torch.tensor([[50., 25.], [55., 10.]]),
        target_mean=torch.tensor([.7, -1.3]), target_std=torch.tensor([2., 5.]),
        forecast_horizon=torch.tensor([5, 3]), forecast_shift=torch.tensor([2, 0]),
        requested_player_mask=torch.tensor([[True, False, False, False], [False, False, True, False]]),
    )
    b['target_mask'] = request_mask(b, 5)
    b['target'] = torch.randn(2, 4, 5, 2).masked_fill(~b['target_mask'][..., None], float('nan'))
    return b


def clone(batch):
    return {k: v.clone() for k, v in batch.items()}


def model(direction='reliable_future', activated=True, **options):
    m = DiscoveryRelationsModel(direction=direction, **(SMALL | options)).cpu().eval()
    if activated:
        with torch.no_grad():
            m.correction_head[-1].weight.copy_(torch.linspace(-.7, .8, 16).reshape(2, 8))
    return m


class NoLabels(Mapping):
    def __init__(self, batch):
        self.batch = batch

    def __iter__(self):
        return iter(self.batch)

    def __len__(self):
        return len(self.batch)

    def __getitem__(self, key):
        if key not in OBSERVATION_FIELDS:
            raise AssertionError(f'Future-label access: {key}')
        return self.batch[key]


@pytest.mark.parametrize('direction', DIRECTIONS)
def test_no_labels_determinism_request_independence_and_dummy_heads(batch, direction):
    m = model(direction)
    before = torch.random.get_rng_state().clone()
    with torch.no_grad():
        a = m(NoLabels(batch))
        b = m(batch)
        changed = clone(batch)
        changed['requested_player_mask'] = changed['player_mask'].clone()
        c = m(changed)
    assert a['mean'].shape == (2, 4, 5, 2)
    for key in a:
        torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
        torch.testing.assert_close(a[key], c[key], rtol=0, atol=0)
        if key != 'mean':
            assert torch.count_nonzero(a[key]) == 0
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize('direction', DIRECTIONS)
def test_zero_correction_retains_full_champion(batch, direction):
    m = model(direction, activated=False)
    champion = ChampionModel(**{k: v for k, v in SMALL.items() if k not in ('relation_dim', 'score_dim')}).eval()
    champion.load_state_dict(m.backbone.state_dict())
    with torch.no_grad():
        torch.testing.assert_close(m(batch)['mean'], champion(batch)['mean'], rtol=0, atol=0)
    assert m.backbone.sequence_stem.stem.out_channels == 20


@pytest.mark.parametrize('direction', DIRECTIONS)
def test_finite_training_backward_and_active_mechanism_gradients(batch, direction):
    m = model(direction).train()
    generator = torch.Generator().manual_seed(17)
    before = generator.get_state().clone()
    parts = m.training_objective(batch, generator=generator)
    assert all(v.ndim == 0 and torch.isfinite(v) for v in parts.values())
    torch.testing.assert_close(parts['loss'], parts['physical_mse'] + .1 * parts['history_displacement_mse']
                               + m.reliability_weight * parts['history_error_calibration'])
    parts['loss'].backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
    names = ['history_edge.0.weight', 'history_relation_cell.weight_ih',
             'history_player_cell.weight_ih', 'history_predictor.weight',
             'future_relation.0.weight', 'backbone.sequence_stem.stem.weight']
    if direction == 'reliable_future':
        names += ['history_error.weight', 'reliability_gate.weight']
    if direction == 'latent_geometry':
        names += ['proposal_latent.0.weight', 'latent_key.weight']
    for name in names:
        grad = dict(m.named_parameters())[name].grad
        assert grad is not None and grad.abs().sum() > 0, name
    assert torch.equal(before, generator.get_state())


@pytest.mark.parametrize('direction', DIRECTIONS)
def test_physical_mse_uses_only_requested_coordinates(batch, direction):
    m = model(direction)
    with torch.no_grad():
        mean = m(batch)['mean']
    changed = clone(batch)
    # A known physical error [2,3] yards, despite anisotropic source scales.
    changed['target'] = (mean + torch.tensor([2., 3.]) / batch['target_std']).masked_fill(
        ~batch['target_mask'][..., None], float('nan'))
    parts = m.training_objective(changed)
    torch.testing.assert_close(parts['physical_mse'], torch.tensor(6.5))
    changed['target_mask'][0, 1, 0] = True
    with pytest.raises(ValueError, match='exactly match'):
        m.training_objective(changed)


@pytest.mark.parametrize('direction', DIRECTIONS)
def test_masked_poisoning_and_input_gradients(batch, direction):
    m = model(direction)
    changed = clone(batch)
    observed = batch['player_mask'][..., None] & batch['history_mask'][:, None]
    for key in ('dynamic', 'positions', 'velocities', 'orientation'):
        changed[key] = changed[key].masked_fill(~observed[..., None], float('nan')).requires_grad_()
    changed['static'] = changed['static'].masked_fill(~batch['player_mask'][..., None], float('nan')).requires_grad_()
    with torch.no_grad():
        torch.testing.assert_close(m(changed)['mean'], m(batch)['mean'], rtol=0, atol=0)
    m.training_objective(changed)['loss'].backward()
    for key in ('dynamic', 'positions', 'velocities', 'orientation', 'static'):
        grad = changed[key].grad
        valid = batch['player_mask'] if key == 'static' else observed
        assert torch.isfinite(grad).all(), key
        assert torch.count_nonzero(grad[~valid]) == 0, key


def history(m, batch):
    observations = observation_inputs(batch)
    clean, active, _ = validate_observations(observations)
    return m._history(observations, clean, active)


def test_historical_predictor_is_causal_interactive_and_excludes_boundary_features(batch):
    m = model()
    original = history(m, batch)
    changed = clone(batch)
    for key in ('positions', 'velocities', 'orientation'):
        changed[key][:, :, 18:] += 12.
    changed['dynamic'] += 100.
    changed['static'][..., 4:] += 100.
    changed['ball'] += 100.
    changed['forecast_shift'] += 5
    later = history(m, changed)
    torch.testing.assert_close(original['prediction'][:, :, :18], later['prediction'][:, :, :18], rtol=0, atol=0)
    torch.testing.assert_close(original['error'][:, :, :18], later['error'][:, :, :18], rtol=0, atol=0)
    changed = clone(batch)
    changed['positions'][0, 1, 14] += 15.
    interactive = history(m, changed)
    assert not torch.allclose(original['prediction'][0, 0, 14], interactive['prediction'][0, 0, 14])
    torch.testing.assert_close(original['prediction'][1], interactive['prediction'][1], rtol=0, atol=0)


def test_temporal_relation_history_changes_future_with_fixed_proposal_and_final_frame(batch):
    m = model('temporal_assignment')
    proposal = torch.zeros(2, 4, 5, 2)
    context = torch.zeros(2, 4, 16)
    m._proposal = lambda *args: ({'mean': proposal}, context)
    changed = clone(batch)
    # Final geometry, dynamic/source features, proposal and final pool identical.
    changed['positions'][0, 1, 14:17] += torch.tensor([15., -9.])
    changed['velocities'][0, 1, 14:17] += 8.
    with torch.no_grad():
        original, different = m(batch)['mean'], m(changed)['mean']
    assert not torch.allclose(original[0, 0], different[0, 0], atol=1e-7, rtol=1e-6)
    torch.testing.assert_close(original[1], different[1], rtol=0, atol=0)


@pytest.mark.parametrize('direction', ('reliable_future', 'latent_geometry'))
def test_unrequested_neighbor_proposal_has_nontrivial_effect(batch, direction):
    m = model(direction)
    proposal = torch.zeros(2, 4, 5, 2)
    m._proposal = lambda *args: ({'mean': proposal}, torch.zeros(2, 4, 16))
    with torch.no_grad():
        original = m(batch)['mean'].clone()
        proposal[0, 1, :, 0] = 8.
        different = m(batch)['mean']
    assert not torch.allclose(original[0, 0], different[0, 0], atol=1e-7, rtol=1e-6)
    torch.testing.assert_close(original[1], different[1], rtol=0, atol=0)
    if direction == 'latent_geometry':
        assert not hasattr(m, 'history_error')
        assert not hasattr(m, 'reliability_gate')


def test_reliability_controls_proposed_versus_observed_messages(batch):
    m = model()
    proposal = torch.zeros(2, 4, 5, 2)
    m._proposal = lambda *args: ({'mean': proposal}, torch.zeros(2, 4, 16))
    m._reliability = lambda hist, clock: torch.zeros(2, 5, 4, 1)
    with torch.no_grad():
        baseline = m(batch)['mean'].clone()
        proposal[0, 1, :, 0] = 20.
        ignored = m(batch)['mean']
        torch.testing.assert_close(baseline[0, 0], ignored[0, 0], rtol=0, atol=0)
        m._reliability = lambda hist, clock: torch.ones(2, 5, 4, 1)
        accepted = m(batch)['mean']
    assert not torch.allclose(ignored[0, 0], accepted[0, 0], atol=1e-7, rtol=1e-6)


@pytest.mark.parametrize('direction', DIRECTIONS)
def test_player_permutation(batch, direction):
    m = model(direction, refinements=2)
    perm = torch.tensor([2, 0, 3, 1])
    changed = clone(batch)
    for key in ('dynamic', 'static', 'positions', 'velocities', 'orientation',
                'player_mask', 'requested_player_mask', 'target', 'target_mask'):
        changed[key] = changed[key][:, perm]
    with torch.no_grad():
        torch.testing.assert_close(m(changed)['mean'], m(batch)['mean'][:, perm], atol=1e-6, rtol=1e-5)


def test_clock_shift_not_added_to_displacement_and_physical_correction(batch):
    m = model(refinements=2)
    clock = m._clock(batch) * 5.
    torch.testing.assert_close(clock[0, :, 0], torch.arange(1, 6) * .1)
    torch.testing.assert_close(clock[0, :, 1], torch.arange(1, 6) * .1 - .2)
    scenes = []
    def refine(physical, *args):
        scenes.append(physical.detach().clone())
        return torch.ones_like(physical) * torch.tensor([2., 3.])
    m._discovery_refine = refine
    with torch.no_grad():
        base = m.backbone(batch)['mean']
        out = m(batch)['mean']
    torch.testing.assert_close(scenes[0][0, 0], base[0, 0] * batch['target_std'] + batch['target_mean'])
    torch.testing.assert_close(scenes[1], scenes[0] + torch.tensor([2., 3.]))
    torch.testing.assert_close(out, base + torch.tensor([4., 6.]) / batch['target_std'])


def test_no_historical_pairs_is_finite_and_no_fake_history_labels(batch):
    batch['history_mask'][:] = False
    batch['history_mask'][:, -1] = True
    m = model()
    parts = m.training_objective(batch)
    assert parts['history_displacement_mse'] == 0
    assert parts['history_error_calibration'] == 0
    torch.testing.assert_close(parts['loss'], parts['physical_mse'])


def test_default_strong_backbone_and_state_dict_roundtrip(batch):
    m = DiscoveryRelationsModel(horizon=5, direction='temporal_assignment').cpu().eval()
    assert m.backbone.sequence_stem.stem.out_channels == 640
    assert len(m.backbone.encoder.layers) == 3
    reference = ChampionModel(horizon=5).cpu().eval()
    assert sum(p.numel() for p in m.backbone.parameters()) == sum(p.numel() for p in reference.parameters())
    small = model('reliable_future')
    restored = model('reliable_future')
    restored.load_state_dict(small.state_dict(), strict=True)
    with torch.no_grad():
        output = m(NoLabels(batch))
        assert torch.isfinite(output['mean']).all()
        torch.testing.assert_close(small(batch)['mean'], restored(batch)['mean'], rtol=0, atol=0)
        first, second = small.training_objective(batch), restored.training_objective(batch)
        for key in first:
            torch.testing.assert_close(first[key], second[key], rtol=0, atol=0)


def test_history_objective_uses_all_observed_players_and_exact_error_recipe(batch):
    m = model()
    details = history(m, batch)
    valid = (batch['player_mask'][..., None] & batch['history_mask'][:, None, :-1]
             & batch['history_mask'][:, None, 1:])
    physical_target = batch['positions'][:, :, 1:] - batch['positions'][:, :, :-1]
    errors = (details['prediction'][:, :, :-1][valid] - physical_target[valid]).square()
    calibration = (torch.log1p(details['error'][:, :, :-1][valid])
                   - torch.log1p(errors.mean(-1).detach())).square().mean()
    parts = m.training_objective(batch)
    torch.testing.assert_close(parts['history_displacement_mse'], errors.mean())
    torch.testing.assert_close(parts['history_error_calibration'], calibration)
    assert valid[0, 1].any() and not batch['requested_player_mask'][0, 1]
    # Detached error targets must not train the trajectory predictor to change
    # its errors merely to simplify reliability calibration.
    m.zero_grad(set_to_none=True)
    parts['history_error_calibration'].backward()
    assert m.history_predictor.weight.grad is None
    assert m.history_error.weight.grad.abs().sum() > 0


def test_historical_relation_compression_is_sensitive_to_order(batch):
    m = model('temporal_assignment')
    changed = clone(batch)
    for key in ('positions', 'velocities', 'orientation'):
        changed[key][0, :, 12:19] = changed[key][0, :, 12:19].flip(1)
    original, reversed_history = history(m, batch), history(m, changed)
    assert not torch.allclose(original['edges'][0], reversed_history['edges'][0])
    torch.testing.assert_close(original['edges'][1], reversed_history['edges'][1], rtol=0, atol=0)


@pytest.mark.parametrize('direction', DIRECTIONS)
def test_single_player_no_neighbor_initial_training_is_finite(batch, direction):
    batch = clone(batch)
    batch['player_mask'][:] = False
    batch['player_mask'][:, 0] = True
    batch['requested_player_mask'] = batch['player_mask'].clone()
    batch['target_mask'] = request_mask(batch, 5)
    batch['target'] = torch.zeros(2, 4, 5, 2).masked_fill(~batch['target_mask'][..., None], float('nan'))
    m = model(direction, activated=False).train()
    parts = m.training_objective(batch)
    parts['loss'].backward()
    assert torch.isfinite(parts['loss'])
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
    assert m.correction_head[-1].weight.grad.abs().sum() > 0


@pytest.mark.parametrize('options', [dict(direction='invalid'), dict(horizon=129),
    dict(relation_dim=129), dict(refinements=3), dict(history_weight=-1.),
    dict(direction='latent_geometry', reliability_weight=.1)])
def test_invalid_controls_fail_early(options):
    with pytest.raises(ValueError):
        DiscoveryRelationsModel(**(SMALL | options))
