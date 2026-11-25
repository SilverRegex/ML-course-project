"""Independent geometry, time alignment, and key contracts on artificial plays."""

from copy import deepcopy

import numpy as np
import pytest
import torch

from nfl_sequence import PlayDataset, transform_play, validation_rows


# These are the documented physical units, deliberately independent of module constants.
FIELD_SIZE = np.array([120.0, 53.3], dtype=np.float32)


def _positions(steps, players=3):
    """Quadratic trajectories sampled at ten frames per second."""
    time = np.asarray(steps, dtype=np.float64)[None, :] / 10.0
    player = np.arange(players)[:, None]
    x = 30.0 + 4.0 * player + (player + 1.0) * time + 0.25 * time**2
    y = 15.0 + 3.0 * player - 0.5 * (player + 1.0) * time + 0.125 * time**2
    return np.stack([x, y], axis=-1).astype(np.float32)


def _play(history_frames=12, horizon=3, key=(101, 17), left=False):
    steps = np.arange(1 - history_frames, 1)
    time = steps[None, :] / 10.0
    player = np.arange(3)[:, None]
    history = np.empty((3, history_frames, 6), dtype=np.float32)
    history[..., :2] = _positions(steps)
    history[..., 2] = player + 1.0 + 0.5 * time
    history[..., 3] = -0.5 * (player + 1.0) + 0.25 * time
    history[..., 4:6] = np.array([[0.6, 0.8], [-0.8, 0.6], [0.0, -1.0]])[:, None]
    return {
        "key": key,
        "week": 1,
        "ids": np.array([91, 7, 64], dtype=np.int64),
        "roles": np.array([0, 1, 2], dtype=np.int64),
        "history": history,
        "future": _positions(np.arange(1, horizon + 1), players=2),
        "ball": np.array([48.0, 27.0], dtype=np.float32),
        "left": left,
    }


def _assert_sample_equal(actual, expected):
    assert actual.keys() == expected.keys()
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)


def _assert_cache_equal(actual, expected):
    assert actual.keys() == expected.keys()
    for name, value in expected.items():
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(actual[name], value)
        else:
            assert actual[name] == value


def _turn_polar(vectors, angle):
    """Analytic oracle: turn a vector's bearing while preserving its length."""
    length = np.hypot(vectors[..., 0], vectors[..., 1])
    bearing = np.arctan2(vectors[..., 1], vectors[..., 0]) + angle
    return np.stack([length * np.cos(bearing), length * np.sin(bearing)], axis=-1)


@pytest.mark.parametrize("angle", [0.0, np.pi / 2, -np.pi / 2, np.pi / 3])
@pytest.mark.parametrize("reflect", [False, True])
def test_transform_matches_analytic_motion_and_vector_bearings(angle, reflect):
    # At release the runners straddle (40, 20), independently fixing the pivot.
    center = np.array([40.0, 20.0])
    release = np.array([[38.0, 20.0], [42.0, 20.0]])
    velocity = np.array([[10.0, 5.0], [-5.0, 10.0]])
    orientation = np.array([[0.6, 0.8], [-0.8, 0.6]])
    time = np.array([-0.2, -0.1, 0.0])
    history = np.empty((2, 3, 6), dtype=np.float32)
    history[..., :2] = release[:, None] + velocity[:, None] * time[None, :, None]
    history[..., 2:4] = velocity[:, None]
    history[..., 4:6] = orientation[:, None]
    future = (release[:, None] + velocity[:, None] * np.array([0.1, 0.2])[None, :, None]).astype(np.float32)
    ball = np.array([43.0, 24.0], dtype=np.float32)
    snapshots = [array.copy() for array in (history, future, ball)]

    actual_history, actual_future, actual_ball = transform_play(
        history, future, ball, rotation=angle, reflect_y=reflect,
    )

    expected_positions = center + _turn_polar(history[..., :2] - center, angle)
    expected_future = center + _turn_polar(future - center, angle)
    expected_ball = center + _turn_polar(ball - center, angle)
    expected_velocity = _turn_polar(velocity, angle)
    expected_orientation = _turn_polar(orientation, angle)
    if reflect:
        expected_positions[..., 1] = 53.3 - expected_positions[..., 1]
        expected_future[..., 1] = 53.3 - expected_future[..., 1]
        expected_ball[1] = 53.3 - expected_ball[1]
        expected_velocity[..., 1] *= -1
        expected_orientation[..., 1] *= -1

    np.testing.assert_allclose(actual_history[..., :2], expected_positions, atol=1e-5)
    np.testing.assert_allclose(actual_future, expected_future, atol=1e-5)
    np.testing.assert_allclose(actual_ball, expected_ball, atol=1e-5)
    for frame in range(3):
        np.testing.assert_allclose(actual_history[:, frame, 2:4], expected_velocity, atol=1e-6)
        np.testing.assert_allclose(actual_history[:, frame, 4:6], expected_orientation, atol=1e-6)
    # Position derivatives must agree with the transformed physical velocity.
    np.testing.assert_allclose(
        (actual_future[:, 0] - actual_history[:, -1, :2]) / 0.1,
        expected_velocity, atol=4e-5,
    )
    for original, snapshot, result in zip(
        (history, future, ball), snapshots, (actual_history, actual_future, actual_ball),
    ):
        np.testing.assert_array_equal(original, snapshot)
        assert not np.shares_memory(original, result)


def test_dataset_shapes_roles_padding_and_unshifted_analytic_targets():
    play = _play()
    sample = PlayDataset([play], horizon=8)[0]
    assert sample["dynamic"].shape == (22, 20, 10)
    assert sample["static"].shape == (22, 12)
    assert sample["target"].shape == (22, 8, 2)
    assert sample["auxiliary_target"].shape == (22, 8, 4)
    assert sample["target_mask"].dtype == torch.bool
    assert sample["player_mask"].dtype == torch.bool
    assert sample["index"].item() == 0
    assert len(PlayDataset([play])) == 1
    assert sample["player_mask"].tolist() == [True] * 3 + [False] * 19
    expected_mask = torch.zeros(22, 8, dtype=torch.bool)
    expected_mask[:2, :3] = True
    assert torch.equal(sample["target_mask"], expected_mask)
    np.testing.assert_array_equal(sample["static"][:3, :4], [
        [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0],
    ])
    for name in ("dynamic", "static", "target", "auxiliary_target"):
        assert sample[name].dtype == torch.float32
        assert torch.isfinite(sample[name]).all()
        assert torch.count_nonzero(sample[name][3:]) == 0
    assert torch.count_nonzero(sample["dynamic"][:3, :8]) == 0
    assert torch.count_nonzero(sample["target"][~expected_mask]) == 0
    assert torch.count_nonzero(sample["auxiliary_target"][~expected_mask]) == 0
    expected = (_positions([1, 2, 3], 2) - _positions([0], 2)) / 4.0
    np.testing.assert_allclose(sample["target"][:2, :3], expected, atol=1e-6)
    decoded = sample["dynamic"][:3, -12:, :2].numpy() * 25.0 + FIELD_SIZE / 2
    np.testing.assert_allclose(decoded, _positions(np.arange(-11, 1)), atol=3e-6)
    # Feature order is orientation_y/x and velocity_y/x, in physical units.
    np.testing.assert_allclose(sample["dynamic"][0, -1, [2, 3, 8, 9]], [0.8, 0.6, -0.1, 0.2])


def test_augmentation_repeats_by_index_and_epoch_independent_of_access_order():
    plays = [_play(), _play(key=(101, 18))]
    dataset = PlayDataset(plays, train=True, seed=73, horizon=12)
    reference = PlayDataset(deepcopy(plays), train=True, seed=73, horizon=12)
    observed = {}
    for epoch in (0, 1, 7):
        dataset.epoch = reference.epoch = epoch
        second = dataset[1]
        first = dataset[0]
        _assert_sample_equal(first, dataset[0])
        _assert_sample_equal(second, dataset[1])
        _assert_sample_equal(first, reference[0])
        _assert_sample_equal(second, reference[1])
        observed[epoch] = (first, second)
    assert any(
        not torch.equal(observed[epoch][0]["dynamic"], observed[epoch][1]["dynamic"])
        for epoch in observed
    ), "Identical plays at different indices must have independent augmentation"
    assert any(
        not torch.equal(observed[0][0]["dynamic"], observed[epoch][0]["dynamic"])
        for epoch in (1, 7)
    ), "Changing epoch must refresh augmentation"
    dataset.epoch = 0
    _assert_sample_equal(dataset[0], observed[0][0])


def test_evaluation_and_explicitly_disabled_augmentation_are_stable():
    play = _play()
    evaluation = PlayDataset([play], seed=1, horizon=12)
    disabled = PlayDataset(
        [play], train=True, seed=999, horizon=12,
        frame_shift=False, rotation=False, flip=False,
    )
    expected = evaluation[0]
    for epoch in (0, 3, 19):
        evaluation.epoch = disabled.epoch = epoch
        _assert_sample_equal(evaluation[0], expected)
        _assert_sample_equal(disabled[0], expected)


def test_frame_shift_first_future_follows_last_history_without_overlap():
    play = _play()
    dataset = PlayDataset([play], train=True, seed=73, horizon=12, rotation=False, flip=False)
    seen_shifts = set()
    for epoch in range(32):
        dataset.epoch = epoch
        sample = dataset[0]
        count = int(sample["target_mask"][0].sum())
        shift = count - 3
        seen_shifts.add(shift)
        assert 0 <= shift <= 6
        expected_last = _positions([-shift], 2)
        expected_steps = np.arange(1 - shift, 4)
        expected_future = _positions(expected_steps, 2)
        decoded_last = sample["dynamic"][:2, -1:, :2].numpy() * 25.0 + FIELD_SIZE / 2
        np.testing.assert_allclose(decoded_last, expected_last, atol=4e-6)
        decoded_future = sample["target"][:2, :count].numpy() * 4.0 + expected_last
        np.testing.assert_allclose(decoded_future, expected_future, atol=3e-6)
        assert np.all(np.linalg.norm(decoded_future[:, 0] - decoded_last[:, 0], axis=-1) > 0.05)
        expected_history = _positions(np.arange(-11, 1 - shift), 2)
        decoded_history = sample["dynamic"][:2, -(12 - shift):, :2].numpy() * 25.0 + FIELD_SIZE / 2
        np.testing.assert_allclose(decoded_history, expected_history, atol=4e-6)
        # On a quadratic path, the displacement over each frame equals velocity
        # at its midpoint; acceleration is constant even across the shifted boundary.
        time = expected_steps[None, :] / 10.0
        player = np.arange(2)[:, None]
        expected_auxiliary = np.empty((2, count, 4), dtype=np.float32)
        expected_auxiliary[..., 0] = ((player + 1.0) + 0.5 * (time - 0.05)) * 0.1 / 0.4
        expected_auxiliary[..., 1] = (-0.5 * (player + 1.0) + 0.25 * (time - 0.05)) * 0.1 / 0.4
        expected_auxiliary[..., 2] = 0.005 / 0.04
        expected_auxiliary[..., 3] = 0.0025 / 0.04
        np.testing.assert_allclose(sample["auxiliary_target"][:2, :count], expected_auxiliary, atol=2e-4)
        assert torch.count_nonzero(sample["target"][:, count:]) == 0
        assert torch.count_nonzero(sample["auxiliary_target"][:, count:]) == 0
    assert 0 in seen_shifts
    assert any(shift > 0 for shift in seen_shifts), "Fixture must exercise an actual frame shift"


@pytest.mark.parametrize("history_frames,horizon", [(5, 12), (12, 3)])
def test_frame_shift_respects_short_history_and_full_future(history_frames, horizon):
    play = _play(history_frames=history_frames)
    dataset = PlayDataset([play], train=True, seed=8, horizon=horizon, rotation=False, flip=False)
    for epoch in range(12):
        dataset.epoch = epoch
        sample = dataset[0]
        assert sample["target_mask"].sum().item() == 6
        np.testing.assert_allclose(
            sample["target"][:2, :3], (_positions([1, 2, 3], 2) - _positions([0], 2)) / 4.0,
            atol=1e-6,
        )


def test_dataset_never_mutates_or_aliases_cached_arrays():
    play = _play()
    snapshot = deepcopy(play)
    # Read-only cached arrays make accidental in-place preprocessing fail immediately.
    for value in play.values():
        if isinstance(value, np.ndarray):
            value.flags.writeable = False
    dataset = PlayDataset([play], train=True, seed=73, horizon=12)
    for epoch in (0, 1, 7, 11):
        dataset.epoch = epoch
        sample = dataset[0]
        expected = {name: value.clone() for name, value in sample.items()}
        for value in sample.values():
            value.zero_()
        _assert_cache_equal(play, snapshot)
        _assert_sample_equal(dataset[0], expected)


@pytest.mark.parametrize("use_original_future", [False, True])
def test_validation_rows_restore_original_coordinates_and_explicit_keys(use_original_future):
    right = _play(key=(102, 17))
    left = _play(horizon=2, key=(101, 17), left=True)
    # Supply original truth with precision that a float32 reflection can lose.
    original_left = np.array([
        [[0.123456789012, 1.234567890123], [0.234567890123, 1.345678901234]],
        [[2.345678901234, 3.456789012345], [2.456789012345, 3.567890123456]],
    ], dtype=np.float64)
    left["future"] = (FIELD_SIZE - original_left).astype(np.float32)
    if use_original_future:
        left["original_future"] = original_left.copy()
        right["original_future"] = right["future"].copy()
    plays = [right, left]
    snapshots = deepcopy(plays)
    predictions = []
    expected_keys, expected_truth, expected_predictions = [], [], []
    for play in plays:
        # Poison padding to require slicing by actual targets and actual horizon.
        prediction = np.full((22, 8, 2), np.nan, dtype=np.float32)
        prediction[:2, :play["future"].shape[1]] = [0.25, -0.5]
        predictions.append(prediction)
        for player, nfl_id in enumerate(play["ids"][:2]):
            for frame in range(play["future"].shape[1]):
                expected_keys.append((*play["key"], int(nfl_id), frame + 1))
                truth = play.get("original_future", play["future"])[player, frame].copy()
                predicted = play["history"][player, -1, :2] + [1.0, -2.0]
                if play["left"]:
                    predicted = FIELD_SIZE - predicted
                    if "original_future" not in play:
                        truth = FIELD_SIZE - truth
                expected_truth.append(truth)
                expected_predictions.append(predicted)

    rows = validation_rows(plays, predictions)

    keys = ["game_id", "play_id", "nfl_id", "frame_id"]
    assert set(rows.columns) == set(keys + ["x", "y", "pred_x", "pred_y"])
    assert list(rows[keys].itertuples(index=False, name=None)) == expected_keys
    assert not rows.duplicated(keys).any()
    np.testing.assert_array_equal(rows[["x", "y"]].to_numpy(), expected_truth)
    np.testing.assert_allclose(rows[["pred_x", "pred_y"]], expected_predictions, atol=5e-6)
    if use_original_future:
        np.testing.assert_array_equal(rows.loc[rows.game_id == 101, ["x", "y"]], original_left.reshape(-1, 2))
    for play, snapshot in zip(plays, snapshots):
        _assert_cache_equal(play, snapshot)
    assert all(np.isnan(prediction[2:]).all() for prediction in predictions)


def test_validation_rows_reject_duplicate_keys_and_prediction_count_mismatch():
    play = _play()
    prediction = np.zeros((22, 8, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="keys"):
        validation_rows([play, deepcopy(play)], [prediction, prediction])
    with pytest.raises(ValueError):
        validation_rows([play], [])
    with pytest.raises(ValueError):
        validation_rows([play], [prediction, prediction])


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_validation_rows_reject_nonfinite_valid_predictions(value):
    prediction = np.zeros((22, 8, 2), dtype=np.float32)
    prediction[0, 0, 0] = value
    with pytest.raises(ValueError, match="coordinates"):
        validation_rows([_play()], [prediction])
