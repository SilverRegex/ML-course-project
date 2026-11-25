"""CPU checks for the v13 champion architecture and player-mask contract."""

import pytest
import torch
from torch import nn

from nfl_champion import ChampionModel


OUTPUT_CHANNELS = {
    'mean': 2,
    'raw_variance': 2,
    'auxiliary_mean': 4,
    'auxiliary_raw_variance': 4,
}


@pytest.fixture(scope='module', autouse=True)
def cpu_threads():
    """Avoid excessive thread-launch overhead for these small CPU batches."""
    previous = torch.get_num_threads()
    torch.set_num_threads(min(4, previous))
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def batch():
    generator = torch.Generator().manual_seed(2026)
    return {
        'dynamic': torch.randn(2, 5, 20, 10, generator=generator),
        'static': torch.randn(2, 5, 12, generator=generator),
        # Valid players need not occupy a contiguous prefix.
        'player_mask': torch.tensor([[True, True, False, True, False],
                                     [True, False, True, True, False]]),
    }


@pytest.fixture
def small_model():
    torch.manual_seed(17)
    return ChampionModel(hidden_dim=32, feature_multiplier=2, decoder_dim=8,
                         layers=2, heads=4, dropout=0.0).eval()


@pytest.mark.parametrize('training', [False, True])
def test_default_model_outputs(batch, training):
    torch.manual_seed(17)
    model = ChampionModel().train(training)
    with torch.no_grad():
        outputs = model(batch)
    assert set(outputs) == set(OUTPUT_CHANNELS)
    for name, channels in OUTPUT_CHANNELS.items():
        assert outputs[name].shape == (2, 5, 48, channels)
        assert outputs[name].device.type == 'cpu'
        assert torch.isfinite(outputs[name]).all()
    assert len(model.encoder.layers) == 3
    assert model.encoder.layers[0].self_attn.num_heads == 8
    assert model.encoder.layers[0].linear1_w1.out_features == 1024


def test_stem_has_six_frames_and_cropped_residuals(small_model, batch):
    stem = small_model.sequence_stem
    block_inputs, block_outputs = [], []
    handles = []
    for block in stem.blocks:
        handles.append(block.register_forward_pre_hook(
            lambda module, inputs: block_inputs.append(inputs[0].detach().clone())))
        handles.append(block.register_forward_hook(
            lambda module, inputs, output: block_outputs.append(output.detach().clone())))
    try:
        dynamic = batch['dynamic'].permute(0, 1, 3, 2).reshape(10, 10, 20)
        with torch.no_grad():
            output = stem(dynamic)
    finally:
        for handle in handles:
            handle.remove()

    assert [x.shape[-1] for x in block_inputs] == [18, 14, 10]
    assert [x.shape[-1] for x in block_outputs] == [14, 10, 6]
    assert output.shape[-1] == 6
    for index, (block_input, block_output) in enumerate(zip(block_inputs, block_outputs)):
        actual = block_inputs[index + 1] if index < 2 else output
        torch.testing.assert_close(actual, block_input[:, :, 4:] + block_output)
    convolutions = [module for module in stem.modules() if isinstance(module, nn.Conv1d)]
    assert len(convolutions) == 7
    assert [conv.groups for conv in convolutions] == [10, 10, 10, 10, 10, 5, 5]
    assert all(conv.kernel_size == (3,) and conv.padding == (0,) for conv in convolutions)


def test_variances_are_raw(small_model, batch):
    with torch.no_grad():
        small_model.head.head_var[0].weight.zero_()
        small_model.head.head_var[0].bias.fill_(-2.0)
        small_model.head.head_aux_var[0].weight.zero_()
        small_model.head.head_aux_var[0].bias.fill_(-3.0)
        outputs = small_model(batch)
    torch.testing.assert_close(outputs['raw_variance'],
                               torch.full_like(outputs['raw_variance'], -2.0))
    torch.testing.assert_close(outputs['auxiliary_raw_variance'],
                               torch.full_like(outputs['auxiliary_raw_variance'], -3.0))


def test_eval_is_player_permutation_equivariant(small_model, batch):
    order = torch.tensor([[4, 0, 3, 1, 2], [2, 4, 1, 0, 3]])
    rows = torch.arange(2)[:, None]
    permuted = {name: value[rows, order] for name, value in batch.items()}
    with torch.no_grad():
        expected = small_model(batch)
        actual = small_model(permuted)
    for name in OUTPUT_CHANNELS:
        torch.testing.assert_close(actual[name], expected[name][rows, order],
                                   rtol=1e-5, atol=1e-6)


def test_eval_excludes_padded_player_values(small_model, batch):
    changed = {name: value.clone() for name, value in batch.items()}
    padding = ~batch['player_mask']
    changed['dynamic'][padding] = 25.0
    changed['static'][padding] = -30.0
    with torch.no_grad():
        expected = small_model(batch)
        actual = small_model(changed)
    for name in OUTPUT_CHANNELS:
        torch.testing.assert_close(actual[name][batch['player_mask']],
                                   expected[name][batch['player_mask']],
                                   rtol=1e-5, atol=1e-6)


def test_eval_matches_removing_padded_players(small_model, batch):
    with torch.no_grad():
        padded = small_model(batch)
        for index, valid in enumerate(batch['player_mask']):
            compact = {
                name: value[index, valid].unsqueeze(0)
                for name, value in batch.items()
            }
            actual = small_model(compact)
            for name in OUTPUT_CHANNELS:
                torch.testing.assert_close(actual[name][0], padded[name][index, valid],
                                           rtol=1e-5, atol=1e-6)


def test_training_batchnorm_includes_padded_players(small_model, batch):
    """Training retains the source's padding-dependent normalization."""
    small_model.train()
    batch['static'][~batch['player_mask']] = 20.0
    normalization = small_model.feature_stem[1]
    with torch.no_grad():
        features = small_model.feature_stem[0](batch['static'].reshape(10, 12, 1))
        expected_mean = features.mean(dim=(0, 2)) * normalization.momentum
        valid_mean = features[batch['player_mask'].reshape(-1)].mean(dim=(0, 2))
        small_model(batch)
    torch.testing.assert_close(normalization.running_mean, expected_mean)
    assert not torch.allclose(normalization.running_mean, valid_mean * normalization.momentum)


@pytest.mark.parametrize('empty', ['all', 'one_sample', 'no_slots', 'no_samples'])
def test_no_valid_players_are_rejected(small_model, batch, empty):
    if empty == 'all':
        batch['player_mask'].zero_()
    elif empty == 'one_sample':
        batch['player_mask'][1].zero_()
    elif empty == 'no_slots':
        batch = {name: value[:, :0] for name, value in batch.items()}
    else:
        batch = {name: value[:0] for name, value in batch.items()}
    with pytest.raises(ValueError, match='at least one valid player'):
        small_model(batch)


@pytest.mark.parametrize('field, replacement, error, message', [
    ('dynamic', torch.zeros(2, 5, 19, 10), ValueError, 'dynamic must have shape'),
    ('dynamic', torch.zeros(2, 5, 20, 9), ValueError, 'dynamic must have shape'),
    ('static', torch.zeros(2, 5, 11), ValueError, 'static must have shape'),
    ('player_mask', torch.ones(2, 4, dtype=torch.bool), ValueError, 'player_mask must have shape'),
    ('player_mask', torch.ones(2, 5), TypeError, 'boolean dtype'),
])
def test_invalid_batch_contract_is_rejected(small_model, batch, field, replacement,
                                          error, message):
    batch[field] = replacement
    with pytest.raises(error, match=message):
        small_model(batch)


@pytest.mark.parametrize('horizon', [1, 7])
def test_configurable_dimensions(batch, horizon):
    model = ChampionModel(dynamic_dim=6, horizon=horizon, hidden_dim=32,
                          feature_multiplier=2, decoder_dim=8, layers=1,
                          heads=4, dropout=0.0).eval()
    batch['dynamic'] = batch['dynamic'][..., :6]
    with torch.no_grad():
        outputs = model(batch)
    for name, channels in OUTPUT_CHANNELS.items():
        assert outputs[name].shape == (2, 5, horizon, channels)
        assert torch.isfinite(outputs[name]).all()
