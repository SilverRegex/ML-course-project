"""Dataset assembly: expands release-frame features over the prediction horizon."""
import numpy as np
import pandas as pd
import nfl_feats as nf

DT = nf.DT
PLAYER_KEY = ['game_id', 'play_id', 'nfl_id']
FRAME_KEY = PLAYER_KEY + ['frame_id']


def prediction_players(feats: pd.DataFrame) -> pd.DataFrame:
    """Validate the release table and select players designated for prediction."""
    if feats[PLAYER_KEY].isna().any().any() or feats.duplicated(PLAYER_KEY).any():
        raise ValueError('Release features must have non-null, unique player keys')
    if not feats.player_to_predict.isin([True, False]).all():
        raise ValueError('player_to_predict must contain Boolean prediction flags')
    players = feats.loc[feats.player_to_predict.astype(bool)].copy()
    horizons = players.num_frames_output.to_numpy()
    if (not np.isfinite(horizons).all() or (horizons < 1).any()
            or (horizons % 1 != 0).any()):
        raise ValueError('Prediction horizons must contain positive integers')
    return players


def validate_frame_keys(rows: pd.DataFrame) -> None:
    """Reject missing, duplicated or invalid forecast keys before any join."""
    if rows[FRAME_KEY].isna().any().any() or rows.duplicated(FRAME_KEY).any():
        raise ValueError('Forecast rows must have non-null, unique player-frame keys')
    frames = rows.frame_id.to_numpy()
    if not np.isfinite(frames).all() or (frames < 1).any() or (frames % 1 != 0).any():
        raise ValueError('Forecast frame_id must contain positive integers')


def future_keys(feats: pd.DataFrame) -> pd.DataFrame:
    """Requested keys use the future clock 1..H for each prediction player."""
    players = prediction_players(feats).reset_index(drop=True)
    horizons = players.num_frames_output.to_numpy(dtype=np.int64)
    keys = players[PLAYER_KEY].iloc[np.repeat(np.arange(len(players)), horizons)].copy()
    starts = np.repeat(np.cumsum(horizons) - horizons, horizons)
    keys['frame_id'] = np.arange(len(keys)) - starts + 1
    return keys.reset_index(drop=True)


def target_coverage(feats: pd.DataFrame, out: pd.DataFrame) -> dict:
    """Compare expected and actual future keys in both directions."""
    validate_frame_keys(out)
    expected = future_keys(feats)
    comparison = expected.merge(out[FRAME_KEY], on=FRAME_KEY, how='outer',
                                indicator=True, validate='one_to_one')
    horizons = prediction_players(feats)[PLAYER_KEY + ['num_frames_output']]
    actual = out[FRAME_KEY].merge(horizons, on=PLAYER_KEY, how='left', validate='many_to_one')
    return {
        'pred_frames_total': int(len(expected)),
        'pred_frames_unmatched': int(comparison['_merge'].eq('left_only').sum()),
        'out_rows_unrequested': int(comparison['_merge'].eq('right_only').sum()),
        'out_rows_beyond_nfo': int(actual.frame_id.gt(actual.num_frames_output).sum()),
    }


def validate_target_coverage(feats: pd.DataFrame, out: pd.DataFrame) -> dict:
    """Require every future target exactly once and reject extra target keys."""
    coverage = target_coverage(feats, out)
    if coverage['pred_frames_unmatched'] or coverage['out_rows_unrequested']:
        raise ValueError(
            'Targets must exactly cover the requested future keys '
            f"(missing={coverage['pred_frames_unmatched']}, "
            f"unexpected={coverage['out_rows_unrequested']})")
    return coverage


def add_forecast_features(rows: pd.DataFrame) -> pd.DataFrame:
    """Attach the shared forecast clock and constant-velocity coordinates."""
    if rows.frame_id.gt(rows.num_frames_output).any():
        raise ValueError('Forecast frame_id exceeds the player prediction horizon')
    if not np.isfinite(rows[['x0', 'y0', 'vx', 'vy']].to_numpy()).all():
        raise ValueError('Release coordinates and velocities must be finite')
    rows['t'] = rows.frame_id.astype(np.float32)
    rows['t_norm'] = rows.t / rows.num_frames_output
    rows['cv_x'] = rows.x0 + DT * rows.t * rows.vx
    rows['cv_y'] = rows.y0 + DT * rows.t * rows.vy
    if not np.isfinite(rows[['cv_x', 'cv_y']].to_numpy()).all():
        raise ValueError('Constant-velocity predictions must be finite')
    return rows


def build_split(inp: pd.DataFrame) -> pd.DataFrame:
    """Feature table for all observed players of every play in `inp`."""
    last = nf.build_play_frame(inp)
    nbr = nf.add_neighbour_feats(last)
    return last.merge(nbr, on=['game_id', 'play_id', 'nfl_id'], how='left', validate='one_to_one')


def build_targets(feats: pd.DataFrame, out: pd.DataFrame) -> pd.DataFrame:
    """Join targets onto predicted players and attach the constant-velocity path."""
    validate_target_coverage(feats, out)
    if not np.isfinite(out[['x', 'y']].to_numpy()).all():
        raise ValueError('Target coordinates must be finite')
    tgt = prediction_players(feats)
    tgt = tgt.merge(out, on=PLAYER_KEY, suffixes=('', '_true'), validate='one_to_many')
    # `frame_id` from the input is the release frame; `frame_id_true` restarts at 1
    # for the prediction window and is the forecast step t in Eq. 2.
    tgt = tgt.rename(columns={'x': 'x0', 'y': 'y0', 'x_true': 'x', 'y_true': 'y',
                              'frame_id': 'frame_release', 'frame_id_true': 'frame_id'})
    return add_forecast_features(tgt)


def window_split(weeks, mode, val_weeks=(17, 18)):
    """Temporal split: train on earlier weeks, validate on the last two."""
    if mode == 'train':
        return [w for w in weeks if w not in val_weeks]
    if mode == 'val':
        return list(val_weeks)
    raise ValueError(mode)
