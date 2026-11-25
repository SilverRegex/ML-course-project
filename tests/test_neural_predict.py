"""Independent CPU oracles for raw-history neural serving and request alignment."""

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

import nfl_neural_predict as serving


KEYS = ['game_id', 'play_id', 'nfl_id', 'frame_id']
FIELD_SIZE = np.array([120.0, 53.3], dtype=np.float32)


class FeatureMotionModel(nn.Module):
    """Expose geometry and ordering errors without trained neural weights."""

    def __init__(self, horizon=8):
        super().__init__()
        self.horizon = horizon
        self.batches = []

    def forward(self, batch):
        assert not self.training
        assert torch.is_inference_mode_enabled()
        assert set(batch) == {'dynamic', 'static', 'player_mask'}
        assert batch['dynamic'].device.type == 'cpu'
        self.batches.append({name: value.clone() for name, value in batch.items()})
        last = batch['dynamic'][:, :, -1]
        # Independently interpretable combination of velocity, body direction,
        # receiver/ball geometry, player position, and declared horizon.
        velocity = last[..., [9, 8]] * 5.0
        orientation = last[..., [3, 2]]
        ball_delta = last[..., 4:6] * 20.0
        receiver_delta = last[..., 6:8] * 20.0
        declared_horizon = batch['static'][..., 4] * 6.0 + 12.0
        slot = torch.arange(22, dtype=last.dtype)[None, :, None]
        step = torch.arange(1, self.horizon + 1, dtype=last.dtype)[None, None, :, None]
        rate = (velocity * 0.1 + orientation * 0.2 + ball_delta * 0.01
                + receiver_delta * 0.02 + slot * 0.03 + declared_horizon[..., None] * 0.005)
        mean = rate[:, :, None, :] * step / 4.0
        return {'mean': mean, 'raw_variance': torch.zeros_like(mean)}


@pytest.fixture
def tables():
    rows, requests = [], []
    # Same play_id across games makes game alignment necessary. Context IDs
    # sort before targets, and the receiver is not the first target by ID.
    for game, play, direction, horizon, length, offset in [
        (101, 7, 'right', 3, 6, 0.0),
        (202, 7, 'left', 5, 23, 7.0),
    ]:
        players = [
            (10, 'Passer', False, 0.0, 0.0, 0.0),
            (90, 'Defensive Coverage', True, 4.0, 90.0, 180.0),
            (70, 'Targeted Receiver', True, 9.0, 270.0, 90.0),
            (20, 'Other Route Runner', False, 12.0, 180.0, 270.0),
        ]
        for player, role, predicted, separation, heading, orientation in players:
            for frame in range(4, 4 + length):
                rows.append(dict(
                    game_id=game, play_id=play, nfl_id=player, frame_id=frame,
                    x=25.0 + offset + separation + frame * 0.13,
                    y=9.0 + separation * 0.5 + frame * 0.07,
                    s=2.0 + separation * 0.1, dir=heading, o=orientation,
                    player_role=role, player_to_predict=predicted,
                    num_frames_output=horizon, play_direction=direction,
                    ball_land_x=52.0 + offset, ball_land_y=28.0,
                ))
            if predicted:
                for frame in range(1, horizon + 1):
                    requests.append(dict(game_id=game, play_id=play,
                                         nfl_id=player, frame_id=frame))
    history = pd.DataFrame(rows).sample(frac=1, random_state=12)
    requests = pd.DataFrame(requests).sample(frac=1, random_state=9)
    # Preserve row order independently of arbitrary, duplicated pandas indices.
    requests.index = np.repeat(np.arange(len(requests) // 2), 2)
    return requests, history


def _oracle(requests, history):
    result = []
    for request in requests.itertuples():
        group = history[(history.game_id == request.game_id) & (history.play_id == request.play_id)]
        release = group.sort_values('frame_id').drop_duplicates('nfl_id', keep='last')
        targets = sorted(release.loc[release.player_to_predict, 'nfl_id'])
        player = release.set_index('nfl_id').loc[request.nfl_id]
        receiver = release[release.player_role == 'Targeted Receiver'].iloc[0]
        heading, orientation = np.deg2rad([player['dir'], player.o])
        velocity = player.s * np.array([np.sin(heading), np.cos(heading)])
        body = np.array([np.sin(orientation), np.cos(orientation)])
        ball_delta = player[['ball_land_x', 'ball_land_y']].to_numpy(float) - player[['x', 'y']].to_numpy(float)
        receiver_delta = receiver[['x', 'y']].to_numpy(float) - player[['x', 'y']].to_numpy(float)
        sign = -1 if player.play_direction == 'left' else 1
        # Physical vectors and relative coordinates mirror then invert back;
        # slot/horizon offsets live in the canonical field and invert once.
        rate = (velocity * 0.1 + body * 0.2 + ball_delta * 0.01 + receiver_delta * 0.02
                + sign * (targets.index(request.nfl_id) * 0.03 + player.num_frames_output * 0.005))
        result.append(player[['x', 'y']].to_numpy(float) + rate * request.frame_id)
    return np.asarray(result)


def test_outputs_match_physical_oracle_and_preserve_request_order(tables):
    requests, history = tables
    model = FeatureMotionModel().train()
    request_snapshot, history_snapshot = requests.copy(deep=True), history.copy(deep=True)
    actual = serving.predict_requests(model, requests, history)
    assert list(actual) == ['x', 'y']
    assert len(actual) == len(requests)
    assert actual.index.equals(pd.RangeIndex(len(requests)))
    np.testing.assert_allclose(actual.to_numpy(), _oracle(requests, history), rtol=1e-6, atol=1e-5)
    assert model.training
    assert len(model.batches) == 1
    pd.testing.assert_frame_equal(requests, request_snapshot)
    pd.testing.assert_frame_equal(history, history_snapshot)


def test_batching_matches_per_play_and_input_sorting(tables):
    requests, history = tables
    batched = serving.predict_requests(FeatureMotionModel(), requests, history, batch_size=32)
    single = FeatureMotionModel().eval()
    one_at_a_time = serving.predict_requests(single, requests, history, batch_size=1)
    pd.testing.assert_frame_equal(batched, one_at_a_time)
    assert not single.training
    assert len(single.batches) == 2
    reordered = serving.predict_requests(
        FeatureMotionModel(), requests, history.sort_values(KEYS, ascending=False), batch_size=2)
    pd.testing.assert_frame_equal(batched, reordered)
    for key, group in requests.groupby(['game_id', 'play_id'], sort=False):
        observed = history[(history.game_id == key[0]) & (history.play_id == key[1])]
        actual = serving.predict_requests(FeatureMotionModel(), group, observed)
        np.testing.assert_allclose(actual, _oracle(group, observed), rtol=1e-6, atol=1e-5)


def test_features_match_independent_raw_geometry_and_padding(tables):
    requests, history = tables
    model = FeatureMotionModel()
    serving.predict_requests(model, requests, history)
    batch = model.batches[0]
    assert batch['dynamic'].shape == (2, 22, 20, 10)
    assert batch['static'].shape == (2, 22, 12)
    assert batch['player_mask'].tolist() == [[True] * 4 + [False] * 18] * 2
    # Expected order is targets 70,90 then context 10,20, regardless of input
    # sorting or whether a predicted player appears in the request subset.
    ids = [70, 90, 10, 20]
    roles = np.eye(4, dtype=np.float32)[[1, 0, 2, 3]]
    for index, game in enumerate([101, 202]):
        group = history[history.game_id == game]
        sign = -1 if game == 202 else 1
        last = group.sort_values('frame_id').drop_duplicates('nfl_id', keep='last').set_index('nfl_id')
        for slot, player_id in enumerate(ids):
            player = group[group.nfl_id == player_id].sort_values('frame_id').iloc[-20:]
            xy = player[['x', 'y']].to_numpy(float)
            canonical_xy = FIELD_SIZE - xy if sign == -1 else xy
            angle = np.deg2rad(player[['dir', 'o']].to_numpy(float))
            body = np.stack([np.cos(angle[:, 1]), np.sin(angle[:, 1])], axis=-1) * sign
            velocity = np.stack([np.cos(angle[:, 0]), np.sin(angle[:, 0])], axis=-1)
            velocity *= player.s.to_numpy()[:, None] * sign / 5.0
            receiver_xy = group[group.nfl_id == 70].sort_values('frame_id').iloc[-20:][['x', 'y']].to_numpy(float)
            ball = player[['ball_land_x', 'ball_land_y']].to_numpy(float)
            expected = np.concatenate([(canonical_xy - FIELD_SIZE / 2) / 25.0,
                                       body, (ball - xy) * sign / 20.0,
                                       (receiver_xy - xy) * sign / 20.0, velocity], axis=-1)
            actual = batch['dynamic'][index, slot].numpy()
            np.testing.assert_allclose(actual[-len(player):], expected, atol=1e-6)
            np.testing.assert_array_equal(actual[:-len(player)], 0.0)
            expected_static = np.zeros(12, np.float32)
            expected_static[:4] = roles[slot]
            expected_static[4:6] = [(last.loc[player_id].num_frames_output - 12) / 6, -1]
            passer = last.loc[10, ['x', 'y']].to_numpy(float)
            landing = last.loc[player_id, ['ball_land_x', 'ball_land_y']].to_numpy(float)
            if sign == -1:
                passer, landing = FIELD_SIZE - passer, FIELD_SIZE - landing
            expected_static[6:8] = (passer - FIELD_SIZE / 2) / 25
            expected_static[8:10] = (landing - FIELD_SIZE / 2) / 25
            expected_static[10:12] = (canonical_xy[-1] - FIELD_SIZE / 2) / 25
            np.testing.assert_allclose(batch['static'][index, slot], expected_static, atol=1e-6)
        assert torch.count_nonzero(batch['dynamic'][index, 4:]) == 0
        assert torch.count_nonzero(batch['static'][index, 4:]) == 0


def test_request_coordinates_never_become_labels_or_choose_players(tables, monkeypatch):
    requests, history = tables
    requests = requests[requests.nfl_id == 90].copy()
    expected = _oracle(requests, history)
    requests['x'], requests['y'] = np.nan, -999999.0
    dataset_class = serving.PlayDataset
    captured = []

    def dataset(plays, **kwargs):
        assert kwargs['train'] is False
        for play in plays:
            assert play['ids'].tolist() == [70, 90, 10, 20]
            assert play['future'].shape[0] == 2
            np.testing.assert_array_equal(
                play['future'], np.repeat(play['history'][:2, -1:, :2], play['future'].shape[1], axis=1))
        captured.extend(plays)
        return dataset_class(plays, **kwargs)

    monkeypatch.setattr(serving, 'PlayDataset', dataset)
    actual = serving.predict_requests(FeatureMotionModel(), requests, history)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-5)
    assert len(captured) == 2


@pytest.mark.parametrize('problem', [
    'duplicate', 'null_key', 'orphan_player', 'context_player', 'orphan_play',
    'beyond_horizon', 'zero_frame', 'fractional_frame', 'infinite_frame',
    'string_frame', 'missing_key', 'unused_history_play',
])
def test_invalid_requests_fail_before_model_call(tables, problem):
    requests, history = tables
    requests = requests.reset_index(drop=True)
    if problem == 'duplicate':
        requests = pd.concat([requests, requests.iloc[:1]], ignore_index=True)
    elif problem == 'null_key':
        requests.loc[0, 'nfl_id'] = np.nan
    elif problem == 'orphan_player':
        requests.loc[0, 'nfl_id'] = 999
    elif problem == 'context_player':
        requests.loc[0, 'nfl_id'] = 10
    elif problem == 'orphan_play':
        requests.loc[0, 'play_id'] = 999
    elif problem == 'beyond_horizon':
        requests.loc[0, 'frame_id'] = 7
    elif problem in {'zero_frame', 'fractional_frame', 'infinite_frame'}:
        requests['frame_id'] = requests.frame_id.astype(float)
        requests.loc[0, 'frame_id'] = {'zero_frame': 0, 'fractional_frame': 1.5,
                                      'infinite_frame': np.inf}[problem]
    elif problem == 'string_frame':
        requests['frame_id'] = requests.frame_id.astype(str)
    elif problem == 'missing_key':
        requests = requests.drop(columns='nfl_id')
    else:
        requests = requests[requests.game_id == 101]
    model = FeatureMotionModel()
    with pytest.raises(ValueError):
        serving.predict_requests(model, requests, history)
    assert model.batches == []


@pytest.mark.parametrize('problem', [
    'duplicate', 'missing_observation', 'gapped_clock', 'short_history',
    'changing_flag', 'invalid_flag', 'changing_horizon', 'different_player_horizon',
    'zero_horizon', 'fractional_horizon', 'unsupported_horizon',
    'changing_role', 'missing_passer', 'duplicate_receiver', 'unknown_role',
    'no_targets', 'different_direction', 'unknown_direction', 'changing_ball',
    'missing_column', 'too_many_players',
])
def test_invalid_history_fails_before_model_call(tables, problem):
    requests, history = tables
    history = history.reset_index(drop=True)
    if problem == 'duplicate':
        history = pd.concat([history, history.iloc[:1]], ignore_index=True)
    elif problem == 'missing_observation':
        history = history.drop(index=0)
    elif problem == 'gapped_clock':
        history = history[history.frame_id != 6]
    elif problem == 'short_history':
        history = history[history.frame_id == 4]
    elif problem == 'changing_flag':
        history.loc[0, 'player_to_predict'] = not history.loc[0, 'player_to_predict']
    elif problem == 'invalid_flag':
        history['player_to_predict'] = history.player_to_predict.astype(object)
        history.loc[0, 'player_to_predict'] = 'True'
    elif problem == 'changing_horizon':
        history.loc[0, 'num_frames_output'] = 2
    elif problem == 'different_player_horizon':
        history.loc[history.nfl_id == 90, 'num_frames_output'] = 2
    elif problem in {'zero_horizon', 'fractional_horizon', 'unsupported_horizon'}:
        history['num_frames_output'] = {'zero_horizon': 0, 'fractional_horizon': 1.5,
                                        'unsupported_horizon': 49}[problem]
    elif problem == 'changing_role':
        history.loc[0, 'player_role'] = 'Other Route Runner'
        history.loc[1, 'player_role'] = 'Other Route Runner'
    elif problem == 'missing_passer':
        history.loc[history.nfl_id == 10, 'player_role'] = 'Other Route Runner'
    elif problem == 'duplicate_receiver':
        history.loc[history.nfl_id == 20, 'player_role'] = 'Targeted Receiver'
    elif problem == 'unknown_role':
        history.loc[0, 'player_role'] = 'Unknown'
    elif problem == 'no_targets':
        history['player_to_predict'] = False
    elif problem == 'different_direction':
        history.loc[history.nfl_id == 20, 'play_direction'] = 'left'
    elif problem == 'unknown_direction':
        history['play_direction'] = 'up'
    elif problem == 'changing_ball':
        history.loc[0, 'ball_land_x'] += 1
    elif problem == 'missing_column':
        history = history.drop(columns='o')
    else:
        extras = []
        player = history[history.nfl_id == 20]
        for player_id in range(100, 119):
            extras.append(player.assign(nfl_id=player_id))
        history = pd.concat([history, *extras], ignore_index=True)
    model = FeatureMotionModel()
    with pytest.raises(ValueError):
        serving.predict_requests(model, requests, history)
    assert model.batches == []


@pytest.mark.parametrize('column', ['dir', 'o', 's', 'x', 'ball_land_y'])
@pytest.mark.parametrize('invalid', [np.nan, np.inf, -np.inf])
def test_nonfinite_angles_and_physical_inputs_are_rejected(tables, column, invalid):
    requests, history = tables
    history = history.reset_index(drop=True)
    history.loc[0, column] = invalid
    with pytest.raises(ValueError, match='finite'):
        serving.predict_requests(FeatureMotionModel(), requests, history)


@pytest.mark.parametrize('heading, orientation', [(0, 90), (90, 180), (180, 270),
                                                 (270, 360), (359, 1), (360, 0)])
def test_raw_heading_convention_and_angle_wrap(tables, heading, orientation):
    requests, history = tables
    history['dir'], history['o'] = float(heading), float(orientation)
    actual = serving.predict_requests(FeatureMotionModel(), requests, history)
    np.testing.assert_allclose(actual, _oracle(requests, history), rtol=1e-6, atol=1e-5)


@pytest.mark.parametrize('bad_output', ['missing_mean', 'not_mapping', 'not_tensor',
                                        'wrong_channels', 'wrong_horizon', 'wrong_batch',
                                        'wrong_players', 'integer', 'nan', 'raises'])
@pytest.mark.parametrize('training', [False, True])
def test_invalid_model_outputs_restore_training_flag(tables, bad_output, training):
    requests, history = tables

    class InvalidModel(FeatureMotionModel):
        def forward(self, batch):
            output = super().forward(batch)
            mean = output['mean']
            if bad_output == 'missing_mean':
                return {}
            if bad_output == 'not_mapping':
                return mean
            if bad_output == 'not_tensor':
                return {'mean': mean.cpu().numpy()}
            if bad_output == 'wrong_channels':
                output['mean'] = mean[..., :1]
            elif bad_output == 'wrong_horizon':
                output['mean'] = mean[:, :, :-1]
            elif bad_output == 'wrong_batch':
                output['mean'] = mean[:1]
            elif bad_output == 'wrong_players':
                output['mean'] = mean[:, :4]
            elif bad_output == 'integer':
                output['mean'] = mean.long()
            elif bad_output == 'nan':
                output['mean'][0, 0, 0, 0] = float('nan')
            else:
                raise RuntimeError('deliberate model failure')
            return output

    model = InvalidModel().train(training)
    with pytest.raises(RuntimeError if bad_output == 'raises' else ValueError):
        serving.predict_requests(model, requests, history)
    assert model.training == training


@pytest.mark.parametrize('batch_size', [0, -1, 1.5, True])
def test_invalid_batch_size_is_rejected(tables, batch_size):
    requests, history = tables
    with pytest.raises(ValueError, match='batch_size'):
        serving.predict_requests(FeatureMotionModel(), requests, history, batch_size=batch_size)


def test_declared_horizon_must_fit_model(tables):
    requests, history = tables
    with pytest.raises(ValueError, match='model horizon'):
        serving.predict_requests(FeatureMotionModel(horizon=4), requests, history)


def test_empty_requests_return_only_empty_coordinates(tables):
    requests, history = tables
    model = FeatureMotionModel().train()
    actual = serving.predict_requests(model, requests.iloc[:0], history)
    assert list(actual) == ['x', 'y']
    assert actual.empty
    assert model.batches == []
    assert model.training
