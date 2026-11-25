"""Encoder transfer, input boundaries and real gradients for paired research."""

import copy

import pytest
import torch

from nfl_champion import ChampionModel
from nfl_champion_context import ChampionObservationEncoder, copy_champion_encoder_state
from test_engineered import synthetic_batch


@pytest.fixture(scope='module', autouse=True)
def cpu_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def encoder(**kwargs):
    return ChampionObservationEncoder(hidden_dim=16, heads=4, feature_multiplier=2,
                                      layers=2, dropout=0., **kwargs)


def test_encoder_exact_source_context_and_copy_not_aliasing():
    batch = synthetic_batch()
    source = ChampionModel(hidden_dim=16, heads=4, feature_multiplier=2,
                           layers=2, dropout=0.).eval()
    target = encoder().eval()
    report = copy_champion_encoder_state(target, source)
    captured = []
    handle = source.encoder.register_forward_hook(lambda module, inputs, output: captured.append(output))
    try:
        with torch.no_grad():
            source(batch)
            actual = target(batch)
    finally:
        handle.remove()
    mask = batch['player_mask']
    assert torch.equal(actual['context'][mask], captured[0][mask])
    assert actual['history'] is None
    assert actual['observed'].shape == (2, 4, 20)
    assert not actual['context'][~mask].any()
    assert not any(name.startswith(('head.', 'pred_sequence_layer.')) for name in target.state_dict())
    assert report['copied_parameter_elements'] == sum(p.numel() for p in target.parameters())
    for name, value in target.state_dict().items():
        assert value.data_ptr() != source.state_dict()[name].data_ptr()


def test_no_future_reads_and_player_permutation():
    batch = synthetic_batch()
    model = encoder().eval()
    batch.update(target=object(), target_mask=object(), auxiliary_target=object())
    actual = model(batch)
    permutation = torch.tensor([3, 0, 2, 1])
    changed = dict(batch)
    for name in ('dynamic', 'static', 'positions', 'velocities', 'orientation',
                 'raw_motion', 'player_mask', 'requested_player_mask'):
        changed[name] = batch[name][:, permutation]
    output = model(changed)
    torch.testing.assert_close(output['context'], actual['context'][:, permutation], rtol=1e-5, atol=1e-6)


def test_poisoned_padding_is_sanitized_and_has_zero_input_gradient():
    batch = synthetic_batch()
    observed = batch['player_mask'][..., None] & batch['history_mask'][:, None]
    batch['dynamic'][~observed] = torch.nan
    batch['static'][~batch['player_mask']] = torch.inf
    batch['dynamic'].requires_grad_()
    batch['static'].requires_grad_()
    model = encoder().train()
    result = model(batch)['context']
    assert torch.isfinite(result).all()
    result.square().sum().backward()
    assert not batch['dynamic'].grad[~observed].any()
    assert not batch['static'].grad[~batch['player_mask']].any()
    assert torch.isfinite(batch['dynamic'].grad).all()
    assert batch['dynamic'].grad[observed].abs().sum() > 0
    assert model.sequence_stem.stem.weight.grad.abs().sum() > 0


def test_nonfinite_valid_input_fails_before_encoder():
    batch = synthetic_batch()
    batch['dynamic'][0, 0, -1, 0] = torch.nan
    with pytest.raises(ValueError, match='Nonfinite valid observation'):
        encoder()(batch)


def test_empty_play_and_spatial_bypass_are_explicit():
    batch = synthetic_batch()
    batch['player_mask'][0] = False
    batch['requested_player_mask'][0] = False
    spatial = encoder().eval()
    separate = encoder(spatial=False).eval()
    separate.load_state_dict(copy.deepcopy(spatial.state_dict()))
    assert set(spatial.state_dict()) == set(separate.state_dict())
    for model in (spatial, separate):
        actual = model(batch)['context']
        assert torch.isfinite(actual).all()
        assert not actual[0].any()


def test_strict_transfer_rejects_mismatched_capacity_before_mutation():
    target = encoder()
    before = copy.deepcopy(target.state_dict())
    with pytest.raises(ValueError, match='structures differ'):
        copy_champion_encoder_state(target, ChampionModel())
    for name, value in target.state_dict().items():
        assert torch.equal(value, before[name])
