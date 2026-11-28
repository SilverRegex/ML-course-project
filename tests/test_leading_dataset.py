"""Synthetic CPU contracts for the pinned-source leading-method data adapter.

No real CSV/cache/checkpoint is loaded. Source definitions are obtained through
the checksum-verifying AST loader, never by importing the archived notebook.
"""

import copy
import multiprocessing
import random
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from nfl_leading_dataset import LeadingPlayDataset, leading_collate, reference_rows
from nfl_losses import trajectory_loss
from nfl_reference_predict import SOURCE, _load_reference


KEYS = ['game_id', 'play_id', 'nfl_id', 'frame_id']
GEOMETRY = ('positions', 'velocities', 'orientation')


@pytest.fixture(scope='module', autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def preserve_test_rng():
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[]):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


@pytest.fixture(scope='module')
def pinned_reference():
    return _load_reference(SOURCE)


@pytest.fixture
def synthetic(pinned_reference):
    """Source-ready arrays: target players first, player-major chronological rows.

    Tiny float64 offsets in raw labels/last positions catch premature conversion
    to float32. They are separate from the source's float32 feature/target arrays.
    """
    reference, configuration = pinned_reference
    # Its source dict subclass aliases __dict__ to itself; deepcopy loses that
    # alias. Reconstruct a fresh top-level mapping before changing aug rates.
    configuration = reference['DictDotNotation'](**configuration)
    plays, data = [], {}
    for play_index, (frames, horizon, direction) in enumerate([
        (4, 3, 'right'), (14, 5, 'left'), (27, 7, 'right'),
    ]):
        game, play = str(2023100100 + play_index), str(10 + play_index)
        identity = f'{game}_{play}'
        ids = ['19', '700', '2', '7']
        info = pd.DataFrame({
            'nfl_id': ids,
            'player_role': ['Defensive Coverage', 'Targeted Receiver', 'Other Route Runner', 'Passer'],
            'player_to_predict': [True, True, False, False],
        })
        clock = np.arange(frames, dtype=np.float32)[None, :]
        player = np.arange(4, dtype=np.float32)[:, None]
        history = np.empty((4, frames, 6), dtype=np.float32)
        history[..., 0] = 33.0 + player * 4.1 + clock * 0.17 + clock**2 * 0.011
        history[..., 1] = 12.0 + player * 2.3 - clock * 0.13 + clock**2 * 0.003
        history[..., 2] = 1.3 + player * 0.2 + clock * 0.03
        history[..., 3] = 0.4 + player * 0.1 + clock * 0.01
        history[..., 4] = (23.0 + player * 41.0 + clock * 9.0) % 360.0
        history[..., 5] = (151.0 + player * 37.0 - clock * 7.0) % 360.0
        steps = np.arange(1, horizon + 1, dtype=np.float32)[None, :, None]
        future = history[:2, -1:, :2] + steps * np.array([0.23, -0.19], dtype=np.float32)
        future += steps**2 * np.array([0.008, 0.004], dtype=np.float32)
        canonical = future.astype(np.float64) + np.array([7e-9, -13e-9])
        original = np.array([120.0, 53.3]) - canonical if direction == 'left' else canonical
        last = history[:2, -1, :2].astype(np.float64) + np.array([11e-9, -17e-9])
        rows = pd.DataFrame({
            'game_id': game, 'play_id': play, 'game_play_id': identity,
            'nfl_id': np.repeat(ids[:2], horizon),
            'frame_id': np.tile(np.arange(1, horizon + 1), 2),
            'week': 5 + play_index, 'play_direction': direction,
            'x': canonical[..., 0].reshape(-1), 'y': canonical[..., 1].reshape(-1),
            'x_last': np.repeat(last[:, 0], horizon), 'y_last': np.repeat(last[:, 1], horizon),
            'original_x': original[..., 0].reshape(-1), 'original_y': original[..., 1].reshape(-1),
        })
        data[identity] = {
            'i_data': history, 'o_data': future, 'i_info_df': info, 'o_df': rows,
            'receiver_xy': history[1, :, :2].copy(), 'passer_xy': history[3, :, :2].copy(),
            'ball_land_xy': np.array([75.123, 32.456], dtype=np.float32),
        }
        plays.append({'game_play_id': identity, 'game_id': game, 'play_id': play, 'week': 5 + play_index})
    return reference, configuration, pd.DataFrame(plays), data


def force_augmentations(configuration):
    configuration.frame_shift_rate = 1.0
    configuration.angle_uni_rate = 1.0
    configuration.angle_std_rate = 0.0
    configuration.flipud_rate = 1.0
    # Keep both source translation standard deviations nonzero.
    assert configuration.x_bias_std == 1.0 and configuration.y_bias_std == 1.5


@pytest.mark.parametrize('train', [False, True])
def test_field_corners_follow_same_affine_map_as_observed_players(synthetic, train):
    reference, config, frame, data = synthetic
    force_augmentations(config)
    dataset = LeadingPlayDataset(reference, config, frame, data, train=train, seed=71)
    sample = dataset[2]
    original = data[frame.iloc[2].game_play_id]['i_data']
    if train:
        transformed = dataset.source.last_geometry[0]
        original = original[:, :transformed.shape[1]]
    else:
        transformed = original
    source = original[..., :2].reshape(-1, 2).astype(np.float64)
    target = transformed[..., :2].reshape(-1, 2).astype(np.float64)
    affine, _, rank, _ = np.linalg.lstsq(np.column_stack((source, np.ones(len(source)))), target, rcond=None)
    assert rank == 3
    corners = np.array([[0., 0.], [120., 0.], [120., 53.3], [0., 53.3]])
    expected = np.column_stack((corners, np.ones(4))) @ affine
    np.testing.assert_allclose(sample['field_corners'].numpy(), expected, rtol=0, atol=1e-3)
    axes = sample['field_axes'].numpy()
    np.testing.assert_allclose(axes @ axes.T, np.eye(2), rtol=0, atol=1e-5)
    batch = leading_collate([sample, sample])
    assert batch['field_corners'].shape == (2, 4, 2)
    assert batch['field_axes'].shape == (2, 2, 2)


def assert_samples_equal(actual, expected):
    assert actual.keys() == expected.keys()
    for name in actual:
        torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0, msg=name)


@pytest.mark.parametrize('train', [False, True])
def test_geometry_reconstructs_every_source_scaled_dynamic_channel(synthetic, train):
    reference, cfg, frame, data = synthetic
    force_augmentations(cfg)
    dataset = LeadingPlayDataset(reference, cfg, frame, data, train=train, seed=41)
    dataset.epoch = 3
    seen_positive_shift = False
    for index in range(len(dataset)):
        sample = dataset[index]
        item = data[frame.game_play_id.iloc[index]]
        history, ball = dataset.source.last_geometry if train else (item['i_data'], item['ball_land_xy'])
        players, frames = history.shape[:2]
        length = min(20, frames)
        window = history[:, -length:]
        seen_positive_shift |= frames < item['i_data'].shape[1]
        assert sample['forecast_shift'].item() == (item['i_data'].shape[1] - frames if train else 0)
        assert sample['forecast_shift'].dtype == torch.int64
        torch.testing.assert_close(sample['static'][:, 5],
                                   torch.full((22,), (sample['forecast_shift'].item() - 3.) / 3.))
        assert sample['history_mask'].tolist() == [False] * (20 - length) + [True] * length
        assert sample['player_mask'].tolist() == [True] * players + [False] * (22 - players)
        assert sample['forecast_horizon'].item() == sample['target_mask'].any(0).sum().item()
        torch.testing.assert_close(sample['requested_player_mask'], sample['target_mask'].any(1))
        np.testing.assert_array_equal(sample['positions'][:players, -length:].numpy(), window[..., :2])
        np.testing.assert_array_equal(sample['raw_motion'][:players, -length:].numpy(), window)
        assert torch.count_nonzero(sample['raw_motion'][players:]) == 0
        assert torch.count_nonzero(sample['raw_motion'][:players, :20 - length]) == 0
        np.testing.assert_array_equal(sample['ball'].numpy(), np.asarray(ball, dtype=np.float32))
        facing = np.deg2rad(window[..., 5])
        angle = np.deg2rad(window[..., 4])
        velocity = np.stack((np.cos(angle), np.sin(angle)), axis=-1) * window[..., 2:3]
        orientation = np.stack((np.cos(facing), np.sin(facing)), axis=-1)
        np.testing.assert_array_equal(sample['velocities'][:players, -length:].numpy(), velocity)
        np.testing.assert_array_equal(sample['orientation'][:players, -length:].numpy(), orientation)

        # Build physical features independently, preserving the source's float32
        # feature assignments before its float64 normalization. Ball geometry may
        # be float64 after rotation; truncating it first would lose source parity.
        receiver = item['i_info_df'].index[item['i_info_df'].player_role.eq('Targeted Receiver')][0]
        xy = sample['positions'][:players, -length:].numpy()
        physical = {
            'x': xy[..., 0], 'y': xy[..., 1],
            'ori_sin': orientation[..., 1], 'ori_cos': orientation[..., 0],
            'dir_sin_s': velocity[..., 1], 'dir_cos_s': velocity[..., 0],
            'ball_land_x_dx': ball[0] - xy[..., 0], 'ball_land_y_dy': ball[1] - xy[..., 1],
            'receiver_dx': xy[receiver, :, 0] - xy[..., 0],
            'receiver_dy': xy[receiver, :, 1] - xy[..., 1],
        }
        raw = np.stack([physical[name] for name in cfg.ext_feat_names], axis=-1).astype(np.float32)
        means = np.array([reference['feature_mean'][name] for name in cfg.ext_feat_names])
        stds = np.array([reference['feature_std'][name] for name in cfg.ext_feat_names])
        expected = ((raw - means) / stds).astype(np.float32)
        np.testing.assert_array_equal(sample['dynamic'][:players, -length:].numpy(), expected)
        for name in GEOMETRY + ('dynamic',):
            assert torch.count_nonzero(sample[name][players:]) == 0, name
            assert torch.count_nonzero(sample[name][:players, :20 - length]) == 0, name
    if train:
        assert seen_positive_shift, 'The augmented fixture must exercise a moved prediction boundary'


def test_captured_geometry_is_after_all_four_unmodified_source_transforms(synthetic):
    reference, cfg, frame, data = synthetic
    force_augmentations(cfg)
    index, seed, epoch = 1, 41, 3
    dataset = LeadingPlayDataset(reference, cfg, frame, data, train=True, seed=seed)
    dataset.epoch = epoch
    sample = dataset[index]
    observed_history, observed_ball = dataset.source.last_geometry
    original = data[frame.game_play_id.iloc[index]]
    source = reference['TrainDataset'](frame, data, cfg, is_train=True)
    history, future, ball = (original[name].copy() for name in ('i_data', 'o_data', 'ball_land_xy'))
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        sample_seed = int(np.random.SeedSequence([seed, epoch, index]).generate_state(1)[0])
        random.seed(sample_seed)
        np.random.seed(sample_seed)
        history, future, shift = source.__frame_shift__(history, future)
        assert shift > 0
        history, future, ball, angle = source.__rotation__(history, future, ball)
        assert angle != 0.0
        before_reflection = history.copy()
        history, future, ball = source.__flipud__(history, future, ball)
        np.testing.assert_array_equal(history[..., 1], 53.3 - before_reflection[..., 1])
        before_translation = history.copy()
        history, future, ball = source.__xy_shift__(history, future, ball)
        assert not np.array_equal(history[..., :2], before_translation[..., :2])
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
    np.testing.assert_array_equal(observed_history, history)
    np.testing.assert_array_equal(observed_ball, ball)
    assert sample['history_mask'].sum() == history.shape[1]
    assert sample['target_mask'].sum() == future.shape[0] * future.shape[1]
    np.testing.assert_allclose(sample['static'][0, 5].item() * 3.0 + 3.0, shift, atol=3e-7, rtol=0)
    mean = dataset.target_mean
    std = dataset.target_std
    expected = ((future - history[:2, -1:, :2] - mean) / std).astype(np.float32)
    np.testing.assert_array_equal(sample['target'][:2, :future.shape[1]].numpy(), expected)


@pytest.mark.parametrize('index,length', [(0, 4), (1, 14), (2, 20)])
def test_short_history_has_exact_right_aligned_mask_and_padding(synthetic, index, length):
    reference, cfg, frame, data = synthetic
    dataset = LeadingPlayDataset(reference, cfg, frame, data)
    sample = dataset[index]
    expected_mask = torch.zeros(20, dtype=torch.bool)
    expected_mask[-length:] = True
    torch.testing.assert_close(sample['history_mask'], expected_mask, rtol=0, atol=0)
    torch.testing.assert_close(sample['positions'][:4, -length:],
                               torch.from_numpy(data[frame.game_play_id.iloc[index]]['i_data'][:, -length:, :2]),
                               rtol=0, atol=0)
    for name in GEOMETRY + ('dynamic',):
        assert torch.count_nonzero(sample[name][:4, ~expected_mask]) == 0
        assert torch.count_nonzero(sample[name][4:]) == 0


def test_source_target_and_auxiliary_statistics_and_masks(synthetic):
    reference, cfg, frame, data = synthetic
    dataset = LeadingPlayDataset(reference, cfg, frame, data)
    mean = np.array([reference['target_mean'][name] for name in ('dx', 'dy')])
    std = np.array([reference['target_std'][name] for name in ('dx', 'dy')])
    aux_mean = np.array([reference['target_mean'][name] for name in ('sx', 'sy', 'ax', 'ay')])
    aux_std = np.array([reference['target_std'][name] for name in ('sx', 'sy', 'ax', 'ay')])
    assert mean[0] != 0 and std[0] != std[1]
    for index, play in enumerate(frame.game_play_id):
        sample, item = dataset[index], data[play]
        players, horizon = item['o_data'].shape[:2]
        displacement = item['o_data'] - item['i_data'][:players, -1:, :2]
        expected = ((displacement - mean) / std).astype(np.float32)
        motion = np.diff(np.concatenate((item['i_data'][:players, -2:, :2], item['o_data']), axis=1), axis=1)
        auxiliary = np.concatenate((motion[:, 1:], np.diff(motion, axis=1)), axis=-1)
        auxiliary = ((auxiliary - aux_mean) / aux_std).astype(np.float32)
        np.testing.assert_array_equal(sample['target'][:players, :horizon].numpy(), expected)
        np.testing.assert_array_equal(sample['auxiliary_target'][:players, :horizon].numpy(), auxiliary)
        np.testing.assert_array_equal(sample['target_mean'].numpy(), mean.astype(np.float32))
        np.testing.assert_array_equal(sample['target_std'].numpy(), std.astype(np.float32))
        mask = torch.zeros(22, 48, dtype=torch.bool)
        mask[:players, :horizon] = True
        torch.testing.assert_close(sample['target_mask'], mask, rtol=0, atol=0)
        assert torch.count_nonzero(sample['target'][~mask]) == 0
        assert torch.count_nonzero(sample['auxiliary_target'][~mask]) == 0


def test_reference_rows_uses_keyed_raw_float64_truth_and_unbatched_statistics(synthetic):
    reference, cfg, frame, data = synthetic
    # Changing the play order catches implicit sorting/concatenation assumptions.
    frame = frame.iloc[[1, 2, 0]].reset_index(drop=True)
    dataset = LeadingPlayDataset(reference, cfg, frame, data)
    predictions, expected = [], []
    for play in frame.game_play_id:
        rows = data[play]['o_df']
        players, horizon = data[play]['o_data'].shape[:2]
        original = rows[['original_x', 'original_y']].to_numpy().copy()
        offset = np.column_stack((rows['frame_id'].to_numpy() * 0.17,
                                  rows['nfl_id'].astype(int).to_numpy() * -0.001))
        desired = original + offset
        canonical = np.array([120.0, 53.3]) - desired if rows.play_direction.iloc[0] == 'left' else desired
        normalized = (canonical - rows[['x_last', 'y_last']].to_numpy() - dataset.target_mean) / dataset.target_std
        prediction = np.full((22, 48, 2), np.nan, dtype=np.float64)
        prediction[:players, :horizon] = normalized.reshape(players, horizon, 2)
        predictions.append(prediction)
        oracle = rows[KEYS + ['week', 'play_direction']].copy()
        oracle[['x', 'y']] = original
        oracle[['pred_x', 'pred_y']] = desired
        expected.append(oracle)
        # Decoding must not use future coordinates other than the independent
        # original labels; o_data supplies only the known player/horizon shape.
        data[play]['o_data'].fill(9000.0)
        rows[['x', 'y']] = -8000.0
    actual = reference_rows(dataset, predictions)
    expected = pd.concat(expected, ignore_index=True)
    pd.testing.assert_frame_equal(actual[KEYS + ['week', 'play_direction']], expected[KEYS + ['week', 'play_direction']])
    np.testing.assert_array_equal(actual[['x', 'y']].to_numpy(), expected[['x', 'y']].to_numpy())
    np.testing.assert_allclose(actual[['pred_x', 'pred_y']], expected[['pred_x', 'pred_y']], rtol=0, atol=3e-14)
    assert all(actual[name].dtype == np.float64 for name in ('x', 'y', 'pred_x', 'pred_y'))
    assert not actual.duplicated(KEYS).any()
    assert all(isinstance(value, str) for name in KEYS[:3] for value in actual[name])
    truth = actual[['x', 'y']].to_numpy()
    assert np.any(truth != truth.astype(np.float32).astype(np.float64)), 'Raw label precision was not exercised'


@pytest.mark.parametrize('problem', ['missing_prediction', 'duplicate_key', 'nonfinite'])
def test_reference_rows_rejects_incomplete_or_invalid_predictions(synthetic, problem):
    reference, cfg, frame, data = synthetic
    dataset = LeadingPlayDataset(reference, cfg, frame, data)
    predictions = [np.zeros((22, 48, 2), dtype=np.float32) for _ in range(len(dataset))]
    if problem == 'missing_prediction':
        predictions.pop()
        message = 'prediction count'
    elif problem == 'duplicate_key':
        rows = data[frame.game_play_id.iloc[0]]['o_df']
        rows.loc[1, KEYS] = rows.loc[0, KEYS].to_numpy()
        message = 'Duplicated'
    else:
        predictions[0][0, 0, 0] = np.nan
        message = 'Nonfinite'
    with pytest.raises(ValueError, match=message):
        reference_rows(dataset, predictions)


def assert_numpy_state_equal(actual, expected):
    assert actual[0] == expected[0]
    np.testing.assert_array_equal(actual[1], expected[1])
    assert actual[2:] == expected[2:]


@pytest.mark.parametrize('source_error', [False, True])
def test_sampling_preserves_parent_python_numpy_and_torch_rng(synthetic, source_error):
    reference, cfg, frame, data = synthetic
    force_augmentations(cfg)
    if source_error:
        # Unknown context-player role fails at source one-hot construction,
        # after all augmentations have consumed Python and NumPy randomness.
        data[frame.game_play_id.iloc[1]]['i_info_df'].loc[2, 'player_role'] = 'invalid role'
    dataset = LeadingPlayDataset(reference, cfg, frame, data, train=True, seed=41)
    dataset.epoch = 3
    random.seed(123)
    np.random.seed(456)
    torch.manual_seed(789)
    python_state, numpy_state, torch_state = random.getstate(), np.random.get_state(), torch.get_rng_state().clone()
    if source_error:
        with pytest.raises(KeyError, match='invalid role'):
            dataset[1]
    else:
        dataset[1]
    assert random.getstate() == python_state
    assert_numpy_state_equal(np.random.get_state(), numpy_state)
    torch.testing.assert_close(torch.get_rng_state(), torch_state, rtol=0, atol=0)


def collect_by_index(dataset, workers, order, loader_seed):
    options = {'multiprocessing_context': 'fork'} if workers else {}
    loader = DataLoader(dataset, batch_size=2, sampler=order, num_workers=workers,
                        collate_fn=leading_collate,
                        generator=torch.Generator().manual_seed(loader_seed), **options)
    result = {}
    for batch in loader:
        for offset, index in enumerate(batch['index'].tolist()):
            sample = {name: value if name in ('target_mean', 'target_std') else value[offset]
                      for name, value in batch.items()}
            if index in result:
                assert_samples_equal(sample, result[index])
            result[index] = sample
    return result


def test_epoch_index_augmentation_is_independent_of_worker_seed_and_sample_order(synthetic):
    if 'fork' not in multiprocessing.get_all_start_methods():
        pytest.skip('The shared Linux training environment uses fork workers')
    reference, cfg, frame, data = synthetic
    force_augmentations(cfg)
    original = copy.deepcopy(data)
    dataset = LeadingPlayDataset(reference, cfg, frame, data, train=True, seed=41)
    passes = {}
    for epoch in (3, 4):
        dataset.epoch = epoch
        direct = {index: dataset[index] for index in range(len(dataset))}
        sequential = collect_by_index(dataset, 0, [2, 0, 2, 1, 0], loader_seed=101)
        parallel = collect_by_index(dataset, 2, [0, 1, 2, 0, 2], loader_seed=902)
        for index in direct:
            assert_samples_equal(sequential[index], direct[index])
            assert_samples_equal(parallel[index], direct[index])
        passes[epoch] = direct
    assert any(not torch.equal(passes[3][index]['dynamic'], passes[4][index]['dynamic']) for index in passes[3])
    # Same physical play at a different index must receive that index's seed.
    repeated = pd.concat([frame.iloc[:1], frame.iloc[:1]], ignore_index=True)
    duplicated = LeadingPlayDataset(reference, cfg, repeated, data, train=True, seed=41)
    duplicated.epoch = 3
    assert not torch.equal(duplicated[0]['dynamic'], duplicated[1]['dynamic'])
    for play in original:
        for name in ('i_data', 'o_data', 'ball_land_xy', 'receiver_xy', 'passer_xy'):
            np.testing.assert_array_equal(data[play][name], original[play][name])
        for name in ('o_df', 'i_info_df'):
            pd.testing.assert_frame_equal(data[play][name], original[play][name])


@pytest.mark.parametrize('train', [False, True])
def test_poisoned_future_coordinates_cannot_change_any_model_input(synthetic, train):
    reference, cfg, frame, data = synthetic
    force_augmentations(cfg)
    poisoned = copy.deepcopy(data)
    for item in poisoned.values():
        item['o_data'][..., 0] = 12345.0
        item['o_data'][..., 1] = -9876.0
        item['o_df'][['x', 'y', 'original_x', 'original_y']] = 7777.0
    clean = LeadingPlayDataset(reference, cfg, frame, data, train=train, seed=41)
    corrupt = LeadingPlayDataset(reference, cfg, frame, poisoned, train=train, seed=41)
    clean.epoch = corrupt.epoch = 3
    for index in range(len(frame)):
        expected, actual = clean[index], corrupt[index]
        for name in expected.keys() - {'target', 'auxiliary_target'}:
            torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0, msg=name)
        assert not torch.equal(actual['target'][actual['target_mask']], expected['target'][expected['target_mask']])
        assert not torch.equal(actual['auxiliary_target'], expected['auxiliary_target'])


def test_collate_keeps_common_target_mean_std_unbatched(synthetic):
    reference, cfg, frame, data = synthetic
    dataset = LeadingPlayDataset(reference, cfg, frame, data)
    samples = [dataset[index] for index in range(len(dataset))]
    batch = leading_collate(samples)
    for name in ('target_mean', 'target_std'):
        assert batch[name].shape == (2,)
        torch.testing.assert_close(batch[name], samples[0][name], rtol=0, atol=0)
    for name in batch.keys() - {'target_mean', 'target_std'}:
        assert batch[name].shape == (len(samples),) + samples[0][name].shape
        torch.testing.assert_close(batch[name], torch.stack([sample[name] for sample in samples]), rtol=0, atol=0)


@pytest.mark.parametrize('name', ['target_mean', 'target_std'])
def test_collate_rejects_mixed_target_normalization(synthetic, name):
    reference, cfg, frame, data = synthetic
    dataset = LeadingPlayDataset(reference, cfg, frame, data)
    samples = [dataset[0], dataset[1]]
    samples[1][name] = samples[1][name].clone()
    samples[1][name][0] += 0.25
    with pytest.raises(ValueError, match='Inconsistent target normalization'):
        leading_collate(samples)


@pytest.mark.parametrize('seed', [0, 91])
def test_source_gaussian_loss_and_gradients_equal_leading_weighted_loss(pinned_reference, seed):
    reference, cfg = pinned_reference
    generator = torch.Generator().manual_seed(seed)
    outputs = {
        name: torch.randn(2, 4, 7, channels, generator=generator, requires_grad=True)
        for name, channels in [('mean', 2), ('raw_variance', 2),
                               ('auxiliary_mean', 4), ('auxiliary_raw_variance', 4)]
    }
    mask = torch.zeros(2, 4, 7, dtype=torch.bool)
    mask[0, 0, :3] = True
    mask[0, 2, 1::2] = True
    mask[1, :3, :5] = True
    batch = {'target': torch.randn(2, 4, 7, 2, generator=generator),
             'auxiliary_target': torch.randn(2, 4, 7, 4, generator=generator),
             'target_mask': mask}
    # Finite, extreme padding tests actual exclusion without the source's
    # multiply-by-zero mask encountering NaNs (which the source cannot ignore).
    batch['target'][~mask] = 1000.0
    batch['auxiliary_target'][~mask] = -1000.0
    source_context = SimpleNamespace(loss_fn=torch.nn.GaussianNLLLoss(eps=0.0, reduction='none'),
                                     aux_loss_weight=cfg.model_param.aux_loss_weight)
    channel_first = lambda value: value.permute(0, 3, 1, 2)
    source_loss = reference['Model'].__calc_loss__(
        source_context, channel_first(outputs['mean']),
        channel_first(F.softplus(outputs['raw_variance']) + cfg.model_param.min_var),
        channel_first(outputs['auxiliary_mean']),
        channel_first(F.softplus(outputs['auxiliary_raw_variance']) + cfg.model_param.min_var),
        channel_first(batch['target']), channel_first(batch['auxiliary_target']),
        mask[:, None].expand(-1, 2, -1, -1).float(),
    )
    leading_loss = 0.2 * trajectory_loss(outputs, batch, auxiliary_weight=4.0)
    assert torch.isfinite(source_loss) and torch.isfinite(leading_loss)
    torch.testing.assert_close(leading_loss, source_loss, rtol=2e-6, atol=2e-7)
    source_gradients = torch.autograd.grad(source_loss, tuple(outputs.values()), retain_graph=True)
    leading_gradients = torch.autograd.grad(leading_loss, tuple(outputs.values()))
    for actual, expected in zip(leading_gradients, source_gradients, strict=True):
        torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-7)
        assert torch.count_nonzero(actual[~mask]) == 0


def test_route_landmarks_never_see_past_the_shifted_origin(synthetic):
    reference, config, frame, data = synthetic
    force_augmentations(config)
    data_set = LeadingPlayDataset(reference,config,frame,data,train=True,seed=71,include_route_history=True)
    for epoch in range(24):
        data_set.epoch=epoch
        first=data_set[2]
        k=int(first['forecast_shift'])
        if k>0:break
    assert k>0
    item=data[frame.iloc[2].game_play_id]
    h=item['i_data']; assert data_set.source.last_geometry[0].shape[1]==h.shape[1]-k
    save=h.copy(); labels=item['o_data'].copy()
    try:
        h[:,-k:,:2]+=420.;item['o_data'][:,:,:2]-=700.
        second=data_set[2]
        assert int(second['forecast_shift'])==k
        torch.testing.assert_close(first['route_landmarks'],second['route_landmarks'],rtol=0,atol=0)
        assert not torch.equal(first['target'],second['target'])
    finally:
        h[:]=save;item['o_data'][:]=labels
    base=LeadingPlayDataset(reference,config,frame,data,train=False)
    extended=LeadingPlayDataset(reference,config,frame,data,train=False,include_route_history=True)
    for index in range(len(base)):
        short=base[index];wide=extended[index];assert 'route_landmarks' not in short
        for key in short: torch.testing.assert_close(wide[key],short[key],atol=0,rtol=0)
        for start in (0,4):torch.testing.assert_close(wide['route_landmarks'][:,-1,start:start+4],short['dynamic'][:,-1,4:8],atol=2e-6,rtol=1e-6)
