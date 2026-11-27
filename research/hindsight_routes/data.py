"""Construct a training example from canonical, observed pre-pass tracking."""

import numpy as np
import pandas as pd


def _nfl_id(value):
    if isinstance(value, str) and value.isascii() and value.isdecimal():
        value = int(value)
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value <= 0:
        raise ValueError('NFL IDs must be positive integers or decimal strings')
    return int(value)


def make_virtual(item, horizon, runner_id, end, ball_offset):
    """Return a fresh archived-format training item, or raise ValueError if ineligible.

    `end` is exclusive in canonical `i_data`. The new history is [:end-horizon]
    and its last frame determines which defenders are nearest to `runner_id`.
    `ball_offset` is a canonical (x, y) displacement in yards from the runner at
    end-1. The synthetic output rows use canonical coordinates and have missing
    game/play/week identities. Only i_data and i_info_df are read from `item`.
    """
    history = np.asarray(item['i_data'])
    info = item['i_info_df']
    columns = ['nfl_id', 'player_role', 'player_to_predict']
    if (history.ndim != 3 or history.shape[2] != 6 or history.dtype.kind not in 'fiu'
            or not 1 <= history.shape[0] <= 22):
        raise ValueError('Expected canonical numeric i_data of shape [1..22 players, frames, 6]')
    if (not isinstance(info, pd.DataFrame) or len(info) != len(history)
            or not info.columns.is_unique or not set(columns).issubset(info.columns)):
        raise ValueError('Expected one aligned i_info_df row per player with ID, role and prediction flag')
    for name, value in (('horizon', horizon), ('end', end)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise ValueError(f'{name} must be an integer frame count')
    horizon, end = int(horizon), int(end)
    origin = end - horizon
    if not 1 <= horizon <= 48 or origin < 5 or end > history.shape[1]:
        raise ValueError('Require 1 <= horizon <= 48, end - horizon >= 5 and end within observed history')
    offset = np.asarray(ball_offset)
    if offset.shape != (2,) or offset.dtype.kind not in 'fiu' or not np.isfinite(offset).all():
        raise ValueError('ball_offset must be a finite numeric (x, y) pair')

    ids = [_nfl_id(value) for value in info['nfl_id']]
    if len(set(ids)) != len(ids):
        raise ValueError('Player rows must have unique numeric NFL IDs')
    roles = info['player_role']
    if not roles.isin(('Defensive Coverage', 'Targeted Receiver', 'Passer', 'Other Route Runner')).all():
        raise ValueError('Unknown player role')
    roles = roles.tolist()
    if roles.count('Passer') != 1 or roles.count('Targeted Receiver') != 1:
        raise ValueError('A unique passer and original targeted receiver are required')
    requested_id = _nfl_id(runner_id)
    if requested_id not in ids or roles[ids.index(requested_id)] != 'Other Route Runner':
        raise ValueError('runner_id must identify an observed Other Route Runner')
    runner = ids.index(requested_id)
    defenders = [i for i, role in enumerate(roles) if role == 'Defensive Coverage']
    if len(defenders) < 2:
        raise ValueError('At least two Defensive Coverage players are required')

    prefix = history[:, :origin]
    if not np.isfinite(prefix).all():
        raise ValueError('Nonfinite player observations in the virtual history')
    release = prefix[:, -1, :2].astype(np.float64)
    delta = release[defenders] - release[runner]
    distances = np.hypot(delta[:, 0], delta[:, 1])
    nearest = sorted(zip(distances, defenders), key=lambda pair: (pair[0], ids[pair[1]]))[:2]
    selected = [runner, nearest[0][1], nearest[1][1]]
    order = selected + [i for i in range(len(ids)) if i not in selected]
    with np.errstate(over='ignore', invalid='ignore'):
        inputs = np.ascontiguousarray(prefix[order], dtype=np.float32)
        outputs = np.ascontiguousarray(history[selected, origin:end, :2], dtype=np.float32)
        ball = (history[runner, end-1, :2].astype(np.float64) + offset.astype(np.float64)).astype(np.float32)
    if not all(np.isfinite(array).all() for array in (inputs, outputs, ball)):
        raise ValueError('Virtual history, selected targets and landing point must be finite in FP32')

    metadata = info.iloc[order][columns].reset_index(drop=True).copy()
    roles[roles.index('Targeted Receiver')] = 'Other Route Runner'
    roles[runner] = 'Targeted Receiver'
    metadata['player_role'] = [roles[i] for i in order]
    metadata['player_to_predict'] = np.arange(len(order)) < len(selected)
    xy = outputs.reshape(-1, 2).astype(np.float64)
    last_xy = np.repeat(inputs[:len(selected), -1, :2], horizon, axis=0).astype(np.float64)
    rows = pd.DataFrame({
        'game_id': pd.NA, 'play_id': pd.NA, 'nfl_id': np.repeat(metadata.nfl_id.to_numpy()[:len(selected)], horizon),
        'frame_id': np.tile(np.arange(1, horizon+1), len(selected)), 'x': xy[:, 0], 'y': xy[:, 1],
        'game_play_id': pd.NA, 'play_direction': 'right', 'x_last': last_xy[:, 0], 'y_last': last_xy[:, 1],
        'original_x': xy[:, 0], 'original_y': xy[:, 1], 'week': pd.NA,
    })
    return {'i_data': inputs, 'i_info_df': metadata, 'o_data': outputs, 'o_df': rows, 'ball_land_xy': ball,
            'receiver_xy': inputs[0, :, :2].copy(), 'passer_xy': inputs[order.index(roles.index('Passer')), :, :2].copy()}
