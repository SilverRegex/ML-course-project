"""The gateway contract, including complete play requests and original field axes."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import polars as pl
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.role_corridor_serving.predictor import KEYS, RoleCorridorPredictor, parse_play


@pytest.fixture(scope='module')
def server():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield RoleCorridorPredictor()
    finally:
        torch.set_num_threads(previous)


@pytest.fixture(scope='module')
def frames():
    req = pd.read_csv(ROOT/'data/raw/test.csv')
    hist = pd.read_csv(ROOT/'data/raw/test_input.csv')
    first = req.iloc[0]
    def one_play(frame):
        return frame.loc[(frame.game_id == first.game_id) & (frame.play_id == first.play_id)].reset_index(drop=True)
    return one_play(req), one_play(hist)


def test_keyed_order_and_observation_allowlist(server, frames):
    req, hist = frames
    expected = server.predict(req, hist)
    assert list(expected.columns) == ['x','y'] and np.isfinite(expected.to_numpy()).all()
    order = np.random.default_rng(17).permutation(len(req))
    # Deliberately poison extra columns. Labels cannot contribute to the callback.
    other = req.assign(x=np.inf, y=np.nan).iloc[order].reset_index(drop=True)
    h = hist.sample(frac=1, random_state=9).assign(irrelevant_model_output=-np.inf)
    actual = server.predict(pl.from_pandas(other), pl.from_pandas(h))
    np.testing.assert_array_equal(actual.to_numpy(), expected.to_numpy()[order])


def test_flip_play_direction_restores_original_field_coordinates(server, frames):
    req, hist = frames
    expected = server.predict(req, hist).to_numpy()
    reflected = hist.copy()
    reflected['play_direction'] = 'right' if hist.play_direction.iloc[0] == 'left' else 'left'
    for key, size in [('x',120.), ('y',53.3), ('ball_land_x',120.), ('ball_land_y',53.3)]:
        reflected[key] = size - hist[key]
    for key in ('dir','o'):
        reflected[key] = (hist[key] + 180.) % 360.
    actual = server.predict(req, reflected).to_numpy()
    np.testing.assert_allclose(actual, np.array([120.,53.3]) - expected, atol=2e-5, rtol=0)


@pytest.mark.parametrize('case,match', [
    ('missing_column','missing'), ('missing_future_row','Missing or unexpected'),
    ('duplicate_future_row','Duplicate request player/frame'), ('duplicate_id','duplicate request id'),
    ('duplicate_history_row','Duplicate history'), ('missing_history_row','Incomplete'),
    ('different_play','play keys differ'), ('outside_horizon','unexpected'),
    ('missing_receiver','one observed passer'), ('two_passers','one observed passer'),
    ('missing_landing','tracking values'), ('changed_horizon','request horizon'),
])
def test_invalid_input_fails_before_model_forward(frames, case, match):
    req, hist = (f.copy() for f in frames)
    if case == 'missing_column': req = req.drop(columns='nfl_id')
    elif case == 'missing_future_row': req = req.iloc[:-1]
    elif case == 'duplicate_future_row': req.loc[1,KEYS] = req.loc[0,KEYS].to_numpy()
    elif case == 'duplicate_id': req.loc[1,'id'] = req.loc[0,'id']
    elif case == 'duplicate_history_row': hist = pd.concat([hist, hist.iloc[:1]])
    elif case == 'missing_history_row': hist = hist.iloc[1:]
    elif case == 'different_play': req['play_id'] += 1
    elif case == 'outside_horizon': req.loc[0,'frame_id'] = 49
    elif case == 'missing_receiver': hist.loc[hist.player_role == 'Targeted Receiver','player_role'] = 'Other Route Runner'
    elif case == 'two_passers':
        pid = hist.loc[hist.player_role=='Defensive Coverage','nfl_id'].iloc[0]
        hist.loc[hist.nfl_id==pid,'player_role'] = 'Passer'
    elif case == 'missing_landing': hist.loc[0,'ball_land_x'] = np.nan
    elif case == 'changed_horizon': hist.loc[0,'num_frames_output'] += 1
    with pytest.raises(ValueError,match=match): parse_play(req,hist)


def test_wrong_weight_file_rejected_before_deserialization(tmp_path):
    wrong = tmp_path/'role.pt'
    wrong.write_bytes(b'invalid weight bytes')
    with pytest.raises(ValueError,match='checksum'): RoleCorridorPredictor(role_path=wrong)
