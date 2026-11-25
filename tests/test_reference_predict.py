"""Small CPU checks for source-faithful serving without future labels."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

import nfl_reference_predict as serving


class SourceMotionModel(nn.Module):
    """Decode source-scaled features and return an analytic normalized path."""

    def __init__(self, reference, cfg):
        super().__init__()
        self.reference, self.cfg = reference, cfg
        self.calls = []

    def inference(self, batch):
        assert not self.training and torch.is_inference_mode_enabled()
        assert set(batch) == set(serving.MODEL_INPUTS)
        self.calls.append({name: value.clone() for name, value in batch.items()})
        dynamic, static = batch['dynamic_feat'], batch['static_feat']
        names = self.cfg.ext_feat_names
        means, stds = self.reference['feature_mean'], self.reference['feature_std']

        def feature(name):
            return dynamic[:, names.index(name), :, -1] * stds[name] + means[name]

        velocity = torch.stack([feature('dir_cos_s'), feature('dir_sin_s')], dim=-1)
        orientation = torch.stack([feature('ori_cos'), feature('ori_sin')], dim=-1)
        ball = torch.stack([feature('ball_land_x_dx'), feature('ball_land_y_dy')], dim=-1)
        receiver = torch.stack([feature('receiver_dx'), feature('receiver_dy')], dim=-1)
        horizon = static[..., 4] * stds['num_frame_output'] + means['num_frame_output']
        slot = torch.arange(22, dtype=dynamic.dtype)[None, :, None]
        rate = velocity * 0.1 + orientation * 0.2 + ball * 0.01 + receiver * 0.02
        rate = rate + slot * 0.03 + horizon[..., None] * 0.005
        steps = torch.arange(1, 49, dtype=dynamic.dtype)[None, None, :, None]
        displacement = rate[:, :, None, :] * steps
        mean = torch.tensor([2.4863890033680556, -0.0003338034874301969])
        scale = torch.tensor([3.9917733048457364, 3.728388769750037])
        return ((displacement - mean) / scale).permute(0, 3, 1, 2).contiguous()


@pytest.fixture(scope='module', autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(min(4, previous))
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope='module')
def checkpoint(tmp_path_factory):
    reference, cfg = serving._load_reference(serving.SOURCE)
    cfg.model_param.update(dim1=32, dim2=8, input_dim_multiplier=2,
                           tfm_nhead=4, dim_feedforward=128, num_layers=1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        model = reference['Model'](10, 48, None, cfg.model_param)
    payload = {
        'state_dict': model.state_dict(),
        'conditions': {'source_version': 13, 'source_sha256': serving.SOURCE_SHA256,
                       'source_configuration': json.loads(json.dumps(cfg))},
    }
    path = tmp_path_factory.mktemp('reference-serving') / 'model.pt'
    torch.save(payload, path)
    return path


@pytest.fixture
def predictor(checkpoint):
    predictor = serving.ReferencePredictor(checkpoint)
    assert type(predictor.model) is predictor.reference['Model']
    assert predictor.model.dim1 == 32
    predictor.model = SourceMotionModel(predictor.reference, predictor.cfg).train()
    return predictor


@pytest.fixture
def tables():
    rows, requests = [], []
    for game, direction, horizon, frames in [(101, 'right', 3, 6), (202, 'left', 5, 23)]:
        for player, role, target, offset, heading, orientation in [
            (7, 'Passer', False, 0, 0, 90),
            (90, 'Defensive Coverage', True, 4, 90, 180),
            (700, 'Targeted Receiver', True, 9, 359, 1),
            (2, 'Other Route Runner', False, 12, 270, 360),
        ]:
            for frame in range(4, 4 + frames):
                rows.append(dict(game_id=game, play_id=7, nfl_id=player, frame_id=frame,
                                 x=25.0 + offset + frame * 0.13,
                                 y=9.0 + offset * 0.5 + frame * 0.07,
                                 s=2.0 + offset * 0.1, a=0.5, dir=float(heading), o=float(orientation),
                                 player_role=role, player_to_predict=target, num_frames_output=horizon,
                                 play_direction=direction, ball_land_x=52.0, ball_land_y=28.0))
            if target:
                requests.extend(dict(game_id=game, play_id=7, nfl_id=player, frame_id=frame)
                                for frame in range(1, horizon + 1))
    history = pd.DataFrame(rows).sample(frac=1, random_state=12)
    requests = pd.DataFrame(requests).sample(frac=1, random_state=9)
    requests.index = np.zeros(len(requests), dtype=int)
    return requests, history


def _oracle(requests, history):
    result = []
    for row in requests.itertuples():
        group = history[(history.game_id == row.game_id) & (history.play_id == row.play_id)]
        last = group.sort_values('frame_id').drop_duplicates('nfl_id', keep='last').set_index('nfl_id')
        player, receiver = last.loc[row.nfl_id], last.loc[700]
        ids = sorted(last.index[last.player_to_predict], key=str)
        direction, orientation = np.deg2rad([player['dir'], player.o])
        velocity = player.s * np.array([np.sin(direction), np.cos(direction)])
        body = np.array([np.sin(orientation), np.cos(orientation)])
        xy = player[['x', 'y']].to_numpy(float)
        ball = player[['ball_land_x', 'ball_land_y']].to_numpy(float) - xy
        receiver_delta = receiver[['x', 'y']].to_numpy(float) - xy
        sign = -1 if player.play_direction == 'left' else 1
        rate = velocity * 0.1 + body * 0.2 + ball * 0.01 + receiver_delta * 0.02
        rate += sign * (ids.index(row.nfl_id) * 0.03 + player.num_frames_output * 0.005)
        result.append(xy + rate * row.frame_id)
    return np.array(result)


def test_source_scaling_angles_order_and_broadcast_padding(predictor, tables):
    requests, history = tables
    snapshot = history.copy(deep=True)
    actual = predictor.predict(requests, history)
    assert list(actual) == ['x', 'y'] and actual.index.equals(pd.RangeIndex(len(requests)))
    np.testing.assert_allclose(actual, _oracle(requests, history), rtol=1e-6, atol=1e-5)
    assert predictor.model.training
    batch = predictor.model.calls[0]
    assert batch['dynamic_feat'].shape == (2, 10, 22, 20)
    assert batch['num_player_input'].tolist() == [4, 4]
    for index in range(2):
        static = batch['static_feat'][index]
        np.testing.assert_array_equal(static[:4, :4], np.eye(4)[[1, 0, 3, 2]])
        torch.testing.assert_close(static[4:, 4:10], static[:1, 4:10].expand(18, 6))
        assert torch.count_nonzero(static[4:, :4]) == 0
        assert torch.count_nonzero(static[4:, 10:]) == 0
    assert torch.count_nonzero(batch['dynamic_feat'][:, :, 4:]) == 0
    assert torch.count_nonzero(batch['dynamic_feat'][0, :, :4, :14]) == 0
    pd.testing.assert_frame_equal(history, snapshot)


def test_subset_never_supplies_labels_and_batch_matches_per_play(predictor, tables):
    requests, history = tables
    expected = predictor.predict(requests, history, batch_size=2)
    actual = predictor.predict(requests, history.sort_values(serving.KEYS), batch_size=1)
    pd.testing.assert_frame_equal(actual, expected)
    subset = requests[requests.nfl_id == 90].copy()
    subset['x'], subset['y'] = np.nan, -99999.0
    np.testing.assert_allclose(predictor.predict(subset, history), _oracle(subset, history), atol=1e-5)
    _, data = predictor._build_data(history)
    for item in data.values():
        assert item['i_info_df'].nfl_id.tolist() == ['700', '90', '2', '7']
        np.testing.assert_array_equal(item['o_data'], np.repeat(
            item['i_data'][:2, -1:, :2], item['o_data'].shape[1], axis=1))
    for game in [101, 202]:
        selected = requests[requests.game_id == game]
        observed = history[history.game_id == game]
        np.testing.assert_allclose(predictor.predict(selected, observed), _oracle(selected, observed), atol=1e-5)
    strings = requests.copy()
    strings[serving.PLAYER_KEY] = strings[serving.PLAYER_KEY].astype(str)
    pd.testing.assert_frame_equal(predictor.predict(strings, history), expected)


@pytest.mark.parametrize('problem', ['duplicate_request', 'null_key', 'orphan_player', 'context_player',
                                     'orphan_play', 'beyond_horizon', 'fractional_frame',
                                     'missing_history', 'gapped_clock', 'changing_flag',
                                     'changing_horizon', 'unsupported_horizon', 'no_passer',
                                     'no_receiver', 'changing_ball', 'nonfinite_angle'])
def test_invalid_inputs_fail_before_inference(predictor, tables, problem):
    requests, history = (frame.reset_index(drop=True).copy() for frame in tables)
    if problem == 'duplicate_request':
        requests = pd.concat([requests, requests.iloc[:1]], ignore_index=True)
    elif problem == 'null_key':
        requests.loc[0, 'nfl_id'] = np.nan
    elif problem in {'orphan_player', 'context_player'}:
        requests.loc[0, 'nfl_id'] = 999 if problem == 'orphan_player' else 7
    elif problem == 'orphan_play':
        requests.loc[0, 'play_id'] = 999
    elif problem == 'beyond_horizon':
        requests.loc[0, 'frame_id'] = 49
    elif problem == 'fractional_frame':
        requests['frame_id'] = requests.frame_id.astype(float)
        requests.loc[0, 'frame_id'] = 1.5
    elif problem == 'missing_history':
        history = history.drop(index=0)
    elif problem == 'gapped_clock':
        history = history[history.frame_id != 6]
    elif problem == 'changing_flag':
        history.loc[0, 'player_to_predict'] = not history.loc[0, 'player_to_predict']
    elif problem == 'changing_horizon':
        history.loc[0, 'num_frames_output'] = 2
    elif problem == 'unsupported_horizon':
        history['num_frames_output'] = 49
    elif problem in {'no_passer', 'no_receiver'}:
        history.loc[history.nfl_id == (7 if problem == 'no_passer' else 700), 'player_role'] = 'Other Route Runner'
    elif problem == 'changing_ball':
        history.loc[0, 'ball_land_x'] += 1
    else:
        history.loc[0, 'o'] = np.nan
    with pytest.raises(ValueError):
        predictor.predict(requests, history)
    assert predictor.model.calls == []


def test_checkpoint_and_source_are_pinned(checkpoint, tmp_path):
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    payload['conditions']['source_sha256'] = 'invalid'
    invalid = tmp_path / 'invalid.pt'
    torch.save(payload, invalid)
    with pytest.raises(ValueError, match='checksum'):
        serving.ReferencePredictor(invalid)
    source = tmp_path / 'source.py'
    source.write_bytes(serving.SOURCE.read_bytes() + b'\n')
    with pytest.raises(ValueError, match='checksum'):
        serving.ReferencePredictor(checkpoint, source_path=source)


def test_source_smoke_checkpoint_on_cpu(tables):
    checkpoint = Path(__file__).resolve().parents[1] / 'out/neural/reference_smoke_fixed/best.pt'
    if not checkpoint.is_file():
        pytest.skip('Optional source-faithful smoke checkpoint is absent')
    requests, history = tables
    predictor = serving.ReferencePredictor(checkpoint, device='cpu')
    actual = predictor.predict(requests, history)
    assert actual.shape == (len(requests), 2) and np.isfinite(actual).all().all()
