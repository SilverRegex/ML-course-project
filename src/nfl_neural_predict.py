"""Request-aligned inference for the controlled champion and GRU models.

Inputs are raw competition history and forecast request tables. Feature math
and padding come from nfl_sequence.PlayDataset; future coordinates are never
read. Dummy futures encode the declared horizon and prediction-player mask.
Only model inputs are forwarded, and results are joined by explicit forecast
keys rather than relying on request, player, or history row order.
"""

from collections.abc import Mapping

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import nfl_data as nd
from nfl_sequence import FIELD, ROLES, TARGET_SCALE, PlayDataset


PLAY_KEY = ['game_id', 'play_id']
MODEL_INPUTS = ('dynamic', 'static', 'player_mask')
HISTORY_COLUMNS = nd.FRAME_KEY + [
    'x', 'y', 's', 'dir', 'o', 'player_role', 'player_to_predict',
    'num_frames_output', 'play_direction', 'ball_land_x', 'ball_land_y',
]


def _require_columns(rows: pd.DataFrame, columns: list[str], name: str) -> None:
    if not rows.columns.is_unique:
        raise ValueError(f'{name} must have unique column names')
    missing = sorted(set(columns) - set(rows.columns))
    if missing:
        raise ValueError(f'{name} is missing required columns: {missing}')


def _positive_integers(values: pd.Series, name: str) -> np.ndarray:
    if (not pd.api.types.is_numeric_dtype(values.dtype)
            or pd.api.types.is_bool_dtype(values.dtype)):
        raise ValueError(f'{name} must contain positive integers')
    numbers = values.to_numpy(dtype=np.float64, na_value=np.nan)
    if (not np.isfinite(numbers).all() or (numbers < 1).any()
            or (numbers % 1 != 0).any()
            or (numbers >= float(np.iinfo(np.int64).max)).any()):
        raise ValueError(f'{name} must contain positive integers')
    return numbers.astype(np.int64)


def _validate_keys(rows: pd.DataFrame, name: str) -> None:
    if rows[nd.FRAME_KEY].isna().any().any() or rows.duplicated(nd.FRAME_KEY).any():
        raise ValueError(f'{name} must have non-null, unique player-frame keys')
    for column in nd.FRAME_KEY:
        _positive_integers(rows[column], f'{name} {column}')


def _build_plays(history: pd.DataFrame, model_horizon: int) -> list[dict]:
    """Reproduce cache alignment, raw vectors, and left normalization exactly."""
    _require_columns(history, HISTORY_COLUMNS, 'history')
    if history.empty:
        raise ValueError('history must contain every requested play')
    _validate_keys(history, 'history')
    numeric = ['x', 'y', 's', 'dir', 'o', 'ball_land_x', 'ball_land_y']
    try:
        finite = np.isfinite(history[numeric].to_numpy(dtype=np.float32)).all()
    except (TypeError, ValueError) as error:
        raise ValueError('History coordinates, speed, and angles must be finite numbers') from error
    if not finite:
        raise ValueError('History coordinates, speed, and angles must be finite numbers')
    if not history.player_to_predict.isin([True, False]).all():
        raise ValueError('player_to_predict must contain Boolean prediction flags')
    horizons = _positive_integers(history.num_frames_output, 'Prediction horizons')
    if (horizons > min(48, model_horizon)).any():
        raise ValueError('Prediction horizons exceed the supported model horizon')
    if not history.play_direction.isin(['left', 'right']).all():
        raise ValueError('play_direction must be left or right')
    if not history.player_role.isin(ROLES).all():
        raise ValueError('Unknown or missing player_role')

    plays = []
    metadata = ['player_role', 'player_to_predict', 'num_frames_output', 'play_direction']
    for key, group in history.groupby(PLAY_KEY, sort=True):
        group = group.sort_values(['nfl_id', 'frame_id'])
        if group.groupby('nfl_id')[metadata].nunique(dropna=False).gt(1).any().any():
            raise ValueError(f'Changing player metadata in play {key}')
        info = group.drop_duplicates('nfl_id', keep='last').copy()
        if info.play_direction.nunique() != 1 or info.num_frames_output.nunique() != 1:
            raise ValueError(f'Inconsistent play direction or horizon in play {key}')
        info['player_to_predict'] = info.player_to_predict.astype(bool)
        info = info.sort_values(['player_to_predict', 'nfl_id'], ascending=[False, True])
        ids = info.nfl_id.to_numpy(dtype=np.int64)
        frames = np.sort(group.frame_id.unique())
        if not 1 <= len(ids) <= 22 or len(frames) < 2:
            raise ValueError(f'Unsupported player count or history length in play {key}')
        if not np.equal(np.diff(frames), 1).all():
            raise ValueError(f'Gapped historical clock in play {key}')
        index = pd.MultiIndex.from_product([ids, frames], names=['nfl_id', 'frame_id'])
        aligned = group.set_index(['nfl_id', 'frame_id']).reindex(index)
        if aligned.x.isna().any():
            raise ValueError(f'Incomplete player histories in play {key}')
        roles = info.player_role.map({role: index for index, role in enumerate(ROLES)})
        if roles.eq(2).sum() != 1 or roles.eq(1).sum() != 1:
            raise ValueError(f'Each play needs exactly one passer and one receiver: {key}')
        targets = int(info.player_to_predict.sum())
        if targets == 0:
            raise ValueError(f'No prediction players in play {key}')
        horizon = int(info.num_frames_output.iloc[0])
        ball_values = group[['ball_land_x', 'ball_land_y']].drop_duplicates().to_numpy(np.float32)
        if len(ball_values) != 1:
            raise ValueError(f'Inconsistent landing point in play {key}')
        ball = ball_values[0].copy()

        raw = aligned[['x', 'y', 's', 'dir', 'o']].to_numpy(np.float32)
        raw = raw.reshape(len(ids), len(frames), 5)
        angle = np.deg2rad(raw[..., 3:5])
        motion = np.stack([np.sin(angle[..., 0]), np.cos(angle[..., 0])], axis=-1) * raw[..., 2:3]
        orientation = np.stack([np.sin(angle[..., 1]), np.cos(angle[..., 1])], axis=-1)
        canonical = np.concatenate([raw[..., :2], motion, orientation], axis=-1)
        left = info.play_direction.iloc[0] == 'left'
        if left:
            canonical[..., :2] = FIELD - canonical[..., :2]
            canonical[..., 2:6] *= -1
            ball = FIELD - ball
        # Stationary synthetic futures provide shapes/masks only. No request
        # coordinates or actual future labels enter feature construction.
        dummy_future = np.repeat(canonical[:targets, -1:, :2], horizon, axis=1)
        plays.append({
            'key': tuple(int(value) for value in key), 'ids': ids,
            'history': canonical, 'future': dummy_future,
            'roles': roles.to_numpy(np.int64), 'ball': ball, 'left': bool(left),
        })
    return plays


def predict_requests(model: torch.nn.Module, requests: pd.DataFrame,
                     history: pd.DataFrame, device='cpu', batch_size: int = 32) -> pd.DataFrame:
    """Return only x/y, with a fresh index and the exact request row order.

    Request keys are game_id/play_id/nfl_id/frame_id, where forecast frame_id
    starts at one. Requests may select a subset of a play's predicted players
    and frames; player_to_predict always determines dataset player order.
    Request and history play sets must match, and every request must identify
    a prediction player within the declared per-play horizon (at most 48).
    Histories must contain complete, contiguous, shared player/frame grids.

    The model is moved to device, evaluated under inference_mode, and its
    previous training flag is restored even when model inference fails.
    The model must expose horizon and return a mapping containing mean with
    shape [batch, 22, horizon, 2], as both controlled neural models do.
    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError('batch_size must be a positive integer')
    _require_columns(requests, nd.FRAME_KEY, 'requests')
    _validate_keys(requests, 'requests')
    if requests.empty:
        return pd.DataFrame({name: pd.Series(dtype=np.float32) for name in ['x', 'y']})
    model_horizon = model.horizon
    if (isinstance(model_horizon, bool) or not isinstance(model_horizon, int)
            or model_horizon < 1):
        raise ValueError('model.horizon must be a positive integer')
    plays = _build_plays(history, model_horizon)
    requested_plays = set(requests[PLAY_KEY].itertuples(index=False, name=None))
    historical_plays = {play['key'] for play in plays}
    if requested_plays != historical_plays:
        raise ValueError('Request and history play keys must match; orphan plays are forbidden')

    player_rows = []
    for play in plays:
        targets, horizon, _ = play['future'].shape
        player_rows.append(pd.DataFrame({
            'game_id': play['key'][0], 'play_id': play['key'][1],
            'nfl_id': play['ids'][:targets], 'num_frames_output': horizon,
        }))
    ordered = requests[nd.FRAME_KEY].copy().reset_index(drop=True)
    ordered['_request_order'] = np.arange(len(ordered))
    checked = ordered.merge(pd.concat(player_rows, ignore_index=True), on=nd.PLAYER_KEY,
                            how='left', validate='many_to_one', indicator=True)
    if checked['_merge'].ne('both').any():
        raise ValueError('Every request must identify a player_to_predict player in history')
    if checked.frame_id.gt(checked.num_frames_output).any():
        raise ValueError('Requested frame_id exceeds the player prediction horizon')

    loader = DataLoader(PlayDataset(plays, train=False, horizon=model_horizon),
                        batch_size=batch_size, shuffle=False, num_workers=0)
    predictions = []
    was_training = model.training
    try:
        model.to(device)
        model.eval()
        with torch.inference_mode():
            for batch in loader:
                inputs = {name: batch[name].to(device) for name in MODEL_INPUTS}
                result = model(inputs)
                if not isinstance(result, Mapping) or not isinstance(result.get('mean'), torch.Tensor):
                    raise ValueError('Model must return a mapping containing a mean tensor')
                mean = result['mean']
                expected_shape = (len(batch['index']), 22, model_horizon, 2)
                if tuple(mean.shape) != expected_shape or not mean.is_floating_point():
                    raise ValueError(f'Model mean must be floating-point with shape {expected_shape}')
                if not torch.isfinite(mean).all():
                    raise ValueError('Model mean must contain finite predictions')
                means = mean.float().cpu().numpy()
                for index, prediction in zip(batch['index'].tolist(), means, strict=True):
                    play = plays[index]
                    targets, horizon, _ = play['future'].shape
                    coordinates = (prediction[:targets, :horizon] * TARGET_SCALE
                                   + play['history'][:targets, -1:, :2])
                    if play['left']:
                        coordinates = FIELD - coordinates
                    predictions.append(pd.DataFrame({
                        'game_id': play['key'][0], 'play_id': play['key'][1],
                        'nfl_id': np.repeat(play['ids'][:targets], horizon),
                        'frame_id': np.tile(np.arange(1, horizon + 1), targets),
                        'x': coordinates[..., 0].reshape(-1),
                        'y': coordinates[..., 1].reshape(-1),
                    }))
    finally:
        model.train(was_training)

    aligned = ordered.merge(pd.concat(predictions, ignore_index=True), on=nd.FRAME_KEY,
                            how='left', validate='one_to_one', indicator=True)
    if aligned['_merge'].ne('both').any() or not np.isfinite(aligned[['x', 'y']]).all().all():
        raise ValueError('Every request must have exactly one finite coordinate prediction')
    return aligned.sort_values('_request_order')[['x', 'y']].reset_index(drop=True)
