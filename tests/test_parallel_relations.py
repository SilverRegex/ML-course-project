"""Bounded CPU contracts, not forecast accuracy measurements."""

import math
from collections.abc import Mapping

import pytest
import torch

from nfl_champion import ChampionModel
from nfl_exploration_common import OBSERVATION_FIELDS, request_mask
from nfl_leading_objectives import leading_objective
from nfl_parallel_relations import ParallelRelationsModel, _relation_features


SMALL = dict(hidden_dim=16, horizon=5, feature_multiplier=2, decoder_dim=4,
             layers=1, heads=4, dropout=0., relation_dim=8, score_dim=4)
MODES = ('dynamic', 'frozen', 'no_player', 'no_correction')
OUTPUTS = ('mean', 'raw_variance', 'auxiliary_mean', 'auxiliary_raw_variance')


@pytest.fixture(scope='module', autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def isolated_rng():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(251126)
        yield


@pytest.fixture
def batch():
    active = torch.tensor([[True, True, True, False], [True, False, True, False]])
    history = torch.arange(20)[None] >= torch.tensor([[14], [17]])
    observed = active[..., None] & history[:, None]
    angles = torch.randn(2, 4, 20)
    return {
        'dynamic': torch.randn(2, 4, 20, 10).masked_fill(~observed[..., None], 0.),
        'static': torch.cat((torch.eye(4)[None].expand(2, -1, -1),
                             torch.randn(2, 4, 8)), -1),
        'player_mask': active, 'history_mask': history,
        'positions': (torch.randn(2, 4, 20, 2) + torch.tensor([40., 20.])).masked_fill(~observed[..., None], 0.),
        'velocities': torch.randn(2, 4, 20, 2).masked_fill(~observed[..., None], 0.),
        'orientation': torch.stack((angles.cos(), angles.sin()), -1).masked_fill(~observed[..., None], 0.),
        'ball': torch.tensor([[50., 25.], [55., 10.]]),
        'target_mean': torch.tensor([0.7, -1.3]), 'target_std': torch.tensor([2., 5.]),
        'forecast_horizon': torch.tensor([5, 3]), 'forecast_shift': torch.tensor([2, 0]),
        'requested_player_mask': torch.tensor([[True, False, False, False], [False, False, True, False]]),
    }


def clone(batch):
    return {k: v.clone() for k, v in batch.items()}


def model(**kwargs):
    return ParallelRelationsModel(**(SMALL | kwargs)).cpu().eval()


def activated(**kwargs):
    m = model(**kwargs)
    with torch.no_grad():
        m.correction_head[-1].weight.copy_(torch.linspace(-0.8, 0.7, 16).reshape(2, 8))
    return m


def equal_outputs(a, b, exact=False):
    assert tuple(a) == tuple(b) == OUTPUTS
    for k in OUTPUTS:
        torch.testing.assert_close(a[k], b[k], rtol=0 if exact else 1e-5,
                                   atol=0 if exact else 1e-6, msg=k)


@pytest.mark.parametrize('mode', MODES)
@pytest.mark.parametrize('refinements', [1, 2])
def test_zero_correction_exact_champion_heads_and_no_correction_control(batch, mode, refinements):
    m = model(relation_mode=mode, refinements=refinements)
    cfg = {k: v for k, v in SMALL.items() if k not in ('relation_dim', 'score_dim')}
    champion = ChampionModel(**cfg).cpu().eval()
    champion.load_state_dict(m.backbone.state_dict(), strict=True)
    with torch.no_grad():
        for module in champion.modules():
            if isinstance(module, torch.nn.BatchNorm1d):
                module.running_mean.copy_(torch.linspace(-0.3, 0.4, module.num_features))
                module.running_var.copy_(torch.linspace(0.5, 1.5, module.num_features))
        m.backbone.load_state_dict(champion.state_dict())
        equal_outputs(m(batch), champion(batch), exact=True)
        if mode == 'no_correction':
            m.correction_head[-1].weight.fill_(1.)
            equal_outputs(m(batch), champion(batch), exact=True)


def test_default_capacity_parameter_count_and_initialization_order(batch):
    torch.random.default_generator.manual_seed(19)
    champion = ChampionModel().cpu().eval()
    torch.random.default_generator.manual_seed(19)
    m = ParallelRelationsModel().cpu().eval()
    for k, v in champion.state_dict().items():
        torch.testing.assert_close(m.backbone.state_dict()[k], v, rtol=0, atol=0)
    with torch.no_grad():
        equal_outputs(m(batch), champion(batch), exact=True)
    assert sum(p.numel() for p in champion.parameters()) == 5_005_452
    assert sum(p.numel() for p in m.parameters()) > 5_005_452
    assert m.backbone.sequence_stem.stem.out_channels == 640


@pytest.mark.parametrize('mode', MODES)
def test_permutation_with_nonzero_correction(batch, mode):
    m = activated(relation_mode=mode, refinements=2)
    perm = torch.tensor([2, 0, 3, 1])
    changed = clone(batch)
    for k in ('dynamic', 'static', 'positions', 'velocities', 'orientation',
              'player_mask', 'requested_player_mask'):
        changed[k] = changed[k][:, perm]
    with torch.no_grad():
        a, b = m(batch), m(changed)
    equal_outputs(b, {k: v[:, perm] for k, v in a.items()})


def test_synchronous_updates_consume_complete_previous_predictions(batch):
    m = activated(refinements=2, gate=False)
    scenes, deltas = [], []
    original = m._refine

    def capture(displacement, *args):
        scenes.append(displacement.detach().clone())
        result = original(displacement, *args)
        deltas.append(result.detach().clone())
        return result

    m._refine = capture
    with torch.no_grad():
        base = m.backbone(batch)
        out = m(batch)
    physical = (base['mean'] * batch['target_std'] + batch['target_mean']).masked_fill(
        ~batch['player_mask'][:, :, None, None], 0.)
    assert len(scenes) == 2
    torch.testing.assert_close(scenes[0], physical, rtol=0, atol=0)
    torch.testing.assert_close(scenes[1], physical + deltas[0], rtol=0, atol=0)
    torch.testing.assert_close(out['mean'], base['mean'] + (deltas[0] + deltas[1]) / batch['target_std'])
    # Unrequested players have real proposals and receive the same synchronous update.
    assert scenes[0][0, 1].abs().sum() > 0
    assert deltas[0][0, 1].abs().sum() > 0
    for k in OUTPUTS[1:]:
        torch.testing.assert_close(out[k], base[k], rtol=0, atol=0)


@pytest.mark.parametrize('mode', ('dynamic', 'frozen', 'no_player'))
def test_unrequested_proposal_is_real_player_context_with_identical_encoder(batch, mode):
    m = activated(relation_mode=mode, gate=False)
    context = torch.zeros(2, 4, 16)
    proposal = {k: torch.zeros(2, 4, 5, 4 if k.startswith('auxiliary') else 2)
                for k in OUTPUTS}
    m._proposal = lambda *args: (proposal, context)
    with torch.no_grad():
        original = m(batch)
        # Change an unrequested player's proposal ONLY. A mean/final-observation
        # context cannot detect this; a predicted-context path must detect it.
        proposal['mean'][0, 1, :, 0] = 10.
        changed = m(batch)
    if mode == 'no_player':
        torch.testing.assert_close(original['mean'][0, 0], changed['mean'][0, 0], rtol=0, atol=0)
    else:
        assert not torch.allclose(original['mean'][0, 0], changed['mean'][0, 0], atol=1e-7, rtol=1e-6)
    torch.testing.assert_close(original['mean'][1], changed['mean'][1], rtol=0, atol=0)


def test_frozen_exact_weights_no_player_ball_null_and_control_schema(batch):
    base = activated(refinements=2)
    outputs, weight_sets = {}, {}
    for mode in MODES:
        m = model(relation_mode=mode, refinements=2)
        m.load_state_dict(base.state_dict(), strict=True)
        captured = []
        original = m._weights

        def capture(*args):
            result = original(*args)
            captured.append(result.detach().clone())
            return result

        m._weights = capture
        with torch.no_grad():
            outputs[mode] = m(batch)
        weight_sets[mode] = captured
        assert m.state_dict().keys() == base.state_dict().keys()
    assert len(weight_sets['dynamic']) == 2
    assert len(weight_sets['frozen']) == 1
    assert weight_sets['frozen'][0].shape[1] == 1
    assert not torch.allclose(weight_sets['dynamic'][0], weight_sets['dynamic'][1])
    assert not torch.allclose(outputs['dynamic']['mean'], outputs['frozen']['mean'])
    weights = weight_sets['no_player'][0]
    assert torch.count_nonzero(weights[..., :4]) == 0
    assert (weights[:, :, 0, -2] > 0).all()  # Explicit ball access.
    assert (weights[:, :, 0, -1] > 0).all()  # Zero-value null option.
    for mode in MODES[1:]:
        for k in OUTPUTS[1:]:
            torch.testing.assert_close(outputs[mode][k], outputs['dynamic'][k], rtol=0, atol=0)


@pytest.mark.parametrize('mode', MODES)
def test_masked_poisoning_outputs_and_gradients(batch, mode):
    # Source-compatible finite padding is zero in this counterexample, so its
    # replacement with poisoned padding must preserve every valid output.
    batch['static'] = batch['static'].masked_fill(~batch['player_mask'][..., None], 0.)
    changed = clone(batch)
    valid = batch['player_mask'][..., None] & batch['history_mask'][:, None]
    for k in ('dynamic', 'positions', 'velocities', 'orientation'):
        changed[k] = changed[k].masked_fill(~valid[..., None], float('nan')).requires_grad_()
    changed['static'] = changed['static'].masked_fill(~batch['player_mask'][..., None], float('nan')).requires_grad_()
    m = activated(relation_mode=mode, refinements=2)
    with torch.no_grad():
        expected = m(batch)
        equal_outputs(m(changed), expected, exact=True)
    out = m(changed)
    equal_outputs(out, expected)
    loss = out['mean'][request_mask(batch, 5)].square().mean()
    loss.backward()
    for k in ('dynamic', 'static', 'positions', 'velocities', 'orientation'):
        gradient = changed[k].grad
        if mode == 'no_correction' and k not in ('dynamic', 'static'):
            assert gradient is None
            continue
        if mode in ('dynamic', 'no_player') and k == 'velocities':
            # These controls use parallel proposal differences, not observed
            # velocity, as future relation velocity. Frozen uses observed v.
            assert gradient is None
            continue
        assert torch.isfinite(gradient).all(), k
        mask = batch['player_mask'] if k == 'static' else valid
        assert torch.count_nonzero(gradient[~mask]) == 0, k
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())


class NoLabels(Mapping):
    def __init__(self, batch):
        self.batch = batch

    def __iter__(self):
        return iter((*self.batch, 'target', 'target_mask', 'auxiliary_target'))

    def __len__(self):
        return len(self.batch) + 3

    def __getitem__(self, name):
        if name not in OBSERVATION_FIELDS:
            raise AssertionError(f'Future label read: {name}')
        return self.batch[name]


def test_no_future_reads_request_does_not_select_nodes_and_determinism(batch):
    m = activated(refinements=2)
    before = torch.random.get_rng_state().clone()
    with torch.no_grad():
        a = m(NoLabels(batch))
        b = m(batch)
        changed = clone(batch)
        changed['requested_player_mask'][:] = changed['player_mask']
        c = m(changed)
    equal_outputs(a, b, exact=True)
    equal_outputs(a, c, exact=True)
    assert torch.equal(before, torch.random.get_rng_state())


def test_known_pass_clock_and_predicted_geometry_are_physical(batch):
    m = model()
    clock = m._clock(batch) * 5.
    torch.testing.assert_close(clock[0, 0], torch.tensor([0.1, -0.1, 0.4, 0.5, 0.3]))
    torch.testing.assert_close(clock[0, 1], torch.tensor([0.2, 0., 0.3, 0.5, 0.3]))
    torch.testing.assert_close(clock[1, 2], torch.tensor([0.3, 0.3, 0., 0.3, 0.3]))
    shifted = clone(batch)
    shifted['forecast_shift'] += 1
    torch.testing.assert_close(m._clock(shifted)[..., 0], m._clock(batch)[..., 0], rtol=0, atol=0)
    displacement = torch.arange(1, 6).float()[None, None, :, None] * torch.tensor([0.2, -0.3])
    displacement = displacement.expand(2, 4, -1, -1)
    geometry = {k: batch[k][:, :, -1] for k in ('positions', 'velocities', 'orientation')}
    positions, velocities, facing = m._predicted_geometry(displacement, geometry, batch['ball'])
    torch.testing.assert_close(positions[:, :, :4], geometry['positions'][:, None] + displacement.permute(0, 2, 1, 3))
    torch.testing.assert_close(velocities[:, :, :4], torch.tensor([2., -3.]).expand(2, 5, 4, 2))
    torch.testing.assert_close(positions[:, :, -1], batch['ball'][:, None].expand(-1, 5, -1))
    assert torch.count_nonzero(velocities[:, :, -1]) == 0
    assert torch.count_nonzero(facing[:, :, -1]) == 0


def test_known_pass_timing_changes_correction_not_proposal_and_optional_zero_shift(batch):
    m = activated()
    shifted = clone(batch)
    shifted['forecast_shift'] += 3
    with torch.no_grad():
        a, b = m(batch), m(shifted)
    assert not torch.allclose(a['mean'], b['mean'])
    for k in OUTPUTS[1:]:
        torch.testing.assert_close(a[k], b[k], rtol=0, atol=0)
    no_shift = {k: v for k, v in batch.items() if k != 'forecast_shift'}
    explicit = clone(batch)
    explicit['forecast_shift'].zero_()
    with torch.no_grad():
        equal_outputs(m(no_shift), m(explicit), exact=True)


@pytest.mark.parametrize('mode', ('dynamic', 'frozen', 'no_player'))
def test_singleton_null_and_padded_queries_finite_backward(batch, mode):
    single = clone(batch)
    single['player_mask'].zero_()
    single['player_mask'][:, 0] = True
    single['requested_player_mask'] = single['player_mask'].clone()
    m = activated(relation_mode=mode, refinements=2)
    seen = []
    hook = m.relation_score.register_forward_pre_hook(
        lambda module, args: seen.append(tuple(args[0].shape)))
    try:
        out = m(single)
        out['mean'][:, 0].square().sum().backward()
    finally:
        hook.remove()
    assert all(torch.isfinite(v).all() for v in out.values())
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
    if mode == 'frozen':
        assert seen == [(2, 1, 4, 5, 23)]
    else:
        assert seen == [(2, 5, 4, 5, 23)] * 2


def test_target_gate_changes_only_correction_and_starts_with_zero_scores_gradient(batch):
    base = model()
    base(batch)['mean'][request_mask(batch, 5)].square().mean().backward()
    assert base.correction_head[-1].weight.grad.abs().sum() > 0
    assert torch.count_nonzero(base.relation_score[0].weight.grad) == 0
    gated, ungated = activated(), activated(gate=False)
    ungated.load_state_dict(gated.state_dict(), strict=True)
    with torch.no_grad():
        a, b = gated(batch), ungated(batch)
    assert not torch.allclose(a['mean'], b['mean'])
    for k in OUTPUTS[1:]:
        torch.testing.assert_close(a[k], b[k], rtol=0, atol=0)


def test_analytic_pair_channels_coincident_backward_and_exact_null(batch):
    positions = torch.tensor([[[[0., 0.], [3., 4.], [6., 8.]]]], requires_grad=True)
    velocities = torch.tensor([[[[0., 0.], [-3., -4.], [0., 0.]]]])
    facing = torch.tensor([[[[1., 0.], [0., 1.], [0., 0.]]]])
    roles = torch.zeros(1, 3, 4)
    features = _relation_features(positions, velocities, facing, roles, torch.zeros(1, 1, 5))
    torch.testing.assert_close(features[0, 0, 0, 1, :9],
                               torch.tensor([0.12, 0.16, -0.3, -0.4, 0.2, 0.5, 0.12, 0.16, 0.]))
    assert features[0, 0, 0, -1, 17] == 1
    features.square().sum().backward()
    assert torch.isfinite(positions.grad).all()
    m = activated(gate=False)
    with torch.no_grad():
        m.null_score.weight.zero_()
        m.null_score.bias.fill_(10000.)
        equal_outputs(m(batch), m.backbone(batch), exact=True)


def test_one_bounded_optimizer_step_and_units(batch):
    m = model().train()
    out = m(NoLabels(batch))
    for k in OUTPUTS:
        out[k].retain_grad()
    mask = request_mask(batch, 5)
    labeled = clone(batch)
    labeled['target_mask'] = mask
    labeled['target'] = torch.full_like(out['mean'], float('nan'))
    labeled['target'][mask] = torch.tensor([0.2, -0.4])
    labeled['auxiliary_target'] = torch.full_like(out['auxiliary_mean'], float('nan'))
    labeled['auxiliary_target'][mask] = torch.tensor([0.1, 0.2, -0.2, -0.1])
    loss = leading_objective(out, labeled, kind='gaussian')['loss']
    loss.backward()
    assert torch.isfinite(loss)
    assert m.correction_head[-1].weight.grad.abs().sum() > 0
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
    for k in OUTPUTS:
        assert torch.count_nonzero(out[k].grad[~mask]) == 0
    before = m.correction_head[-1].weight.detach().clone()
    torch.optim.SGD(m.parameters(), lr=1e-3).step()
    assert not torch.equal(before, m.correction_head[-1].weight)
    m.eval()
    # Normalization statistics change physical proposals; isolate physical
    # correction scaling with an identical fixed proposal and scene.
    with torch.no_grad():
        context = torch.zeros(2, 4, 16)
        proposal = {k: torch.zeros_like(v) for k, v in out.items()}
        m._proposal = lambda *args: (proposal, context)
        m._refine = lambda displacement, *args: torch.tensor([1., -2.]).expand_as(displacement)
        fixed = m(batch)
    torch.testing.assert_close(fixed['mean'], (torch.tensor([1., -2.]) / batch['target_std']).expand(2, 4, 5, 2))


@pytest.mark.parametrize('fault', ['empty_history', 'bad_request', 'bad_shift', 'valid_nan'])
def test_invalid_inputs_fail_early(batch, fault):
    if fault == 'empty_history':
        batch['history_mask'][0] = False
    elif fault == 'bad_request':
        batch['requested_player_mask'][0, 3] = True
    elif fault == 'bad_shift':
        batch['forecast_shift'][0] = -1
    else:
        batch['positions'][0, 0, -1, 0] = float('nan')
    with pytest.raises(ValueError):
        model()(batch)


@pytest.mark.parametrize('kwargs', [{'refinements': 0}, {'refinements': 3},
                                   {'relation_mode': 'wrong'}, {'gate': 1},
                                   {'relation_dim': 0}, {'frame_seconds': math.nan}])
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        model(**kwargs)
