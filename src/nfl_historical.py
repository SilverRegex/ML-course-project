"""Deterministic 2018 pass-flight reconstruction from the NFL 2021 edition.

Physical canonical output, not a shared training cache. Target selection is an
explicit local policy; historical labels and arrival-derived roles stay within
the historical training partition. No acquisition, imputation or model fitting.
"""

from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


WORKSPACE = Path(__file__).resolve().parents[1]
SOURCE_EDITION = 'nfl-big-data-bowl-2021'
SEASON = 2018
COORDINATE_SYSTEM = 'rightward_xy_yards_math_angles_degrees'
TRACKING_COLUMNS = ('gameId', 'playId', 'nflId', 'frameId', 'event', 'team',
                    'playDirection', 'x', 'y', 's', 'a', 'dir', 'o')
INPUT_COLUMNS = ('game_id', 'play_id', 'nfl_id', 'frame_id', 'player_to_predict',
                 'player_side', 'player_role', 'player_position', 'x', 'y', 's', 'a',
                 'dir', 'o', 'num_frames_output', 'ball_land_x', 'ball_land_y',
                 'week', 'season', 'source_play_direction', 'coordinate_system')
OUTPUT_COLUMNS = ('game_id', 'play_id', 'nfl_id', 'frame_id', 'source_frame_id', 'x', 'y')
PLAY_COLUMNS = ('game_id', 'play_id', 'game_play_id', 'week', 'season',
                'snap_frame', 'release_frame', 'arrival_frame', 'history_frames',
                'num_frames_output', 'input_players', 'target_players', 'passer_id',
                'receiver_id', 'ball_land_x', 'ball_land_y', 'source_play_direction',
                'coordinate_system', 'target_policy')
EXCLUSION_COLUMNS = ('game_id', 'play_id', 'reason', 'detail')
POLICIES = ('all_tracked_players', 'receiver_and_defenders')


@dataclass
class HistoricalTables:
    inputs: pd.DataFrame
    outputs: pd.DataFrame
    plays: pd.DataFrame
    exclusions: pd.DataFrame


class _RejectedPlay(ValueError):
    def __init__(self, reason, detail):
        super().__init__(detail)
        self.reason = reason


def _require_columns(frame, columns, name):
    if frame.columns.duplicated().any():
        raise ValueError(f'{name} has duplicate column names')
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f'{name} missing required columns: {sorted(missing)}')


def _integer_column(frame, name, label):
    if frame[name].map(lambda value: isinstance(value, (bool, np.bool_))).any():
        raise ValueError(f'{label}.{name} must contain positive integer keys, not booleans')
    values = pd.to_numeric(frame[name], errors='raise')
    if (not np.isfinite(values.to_numpy(dtype=np.float64)).all() or
            (values <= 0).any() or (values % 1 != 0).any() or
            any(int(value) > np.iinfo(np.int64).max for value in values)):
        raise ValueError(f'{label}.{name} must contain positive integer keys')
    frame[name] = values.astype(np.int64)


def normalize_validation_game_ids(identities):
    """Materialize an iterable once, validate without truncation, then sort/deduplicate."""
    if isinstance(identities, (str, bytes)):
        raise ValueError('validation_game_ids must be an iterable of positive integer keys')
    values = list(identities)
    if not values:
        raise ValueError('Explicit nonempty validation_game_ids required for the leakage guard')
    result = set()
    for value in values:
        # Do not send textual fractions through float64, which can round them
        # to a reserved integer before the leakage check notices the fraction.
        if isinstance(value, (bool, np.bool_)):
            raise ValueError('validation.game_id must contain positive integer keys, not booleans')
        if isinstance(value, str) and value.isdecimal():
            identity = int(value)
        elif isinstance(value, (int, np.integer)):
            identity = int(value)
        elif isinstance(value, (float, np.floating)) and np.isfinite(value) and value % 1 == 0:
            identity = int(value)
        else:
            raise ValueError('validation.game_id must contain positive integer keys')
        if not 0 < identity <= np.iinfo(np.int64).max:
            raise ValueError('validation.game_id must contain positive integer keys')
        result.add(identity)
    return tuple(sorted(result))


def validation_games_from_split(path):
    """Read saved validation key pairs or mappings with strict game identifiers."""
    payload = json.loads(Path(path).read_text())
    rows = payload['validation']
    if not isinstance(rows, list) or not rows:
        raise ValueError('Validation split must have a nonempty validation list')
    identities = []
    for row in rows:
        if isinstance(row, dict) and 'game_id' in row:
            identities.append(row['game_id'])
        elif isinstance(row, (list, tuple)) and len(row) == 2:
            identities.append(row[0])
        else:
            raise ValueError('Validation entries must have game_id or [game_id,play_id]')
    return set(normalize_validation_game_ids(identities))


def _workspace_destination(path):
    destination = Path(path).resolve()
    if not destination.is_relative_to(WORKSPACE):
        raise ValueError('Historical output must remain inside the project workspace')
    return destination


def _metadata(frame, columns, keys, name):
    _require_columns(frame, columns, name)
    result = frame.copy()
    for key in keys:
        _integer_column(result, key, name)
    if result.duplicated(list(keys)).any():
        raise ValueError(f'Duplicate {name} metadata keys')
    return result.set_index(list(keys), drop=False)


def _typed(frame, kind):
    integer = {'game_id', 'play_id', 'nfl_id', 'frame_id', 'source_frame_id', 'week',
               'season', 'snap_frame', 'release_frame', 'arrival_frame', 'history_frames',
               'num_frames_output', 'input_players', 'target_players', 'passer_id', 'receiver_id'}
    physical = {'x', 'y', 's', 'a', 'dir', 'o', 'ball_land_x', 'ball_land_y'}
    columns = {'inputs': INPUT_COLUMNS, 'outputs': OUTPUT_COLUMNS,
               'plays': PLAY_COLUMNS, 'exclusions': EXCLUSION_COLUMNS}[kind]
    frame = frame.reindex(columns=columns)
    for name in columns:
        if name in integer:
            frame[name] = frame[name].astype(np.int64)
        elif name in physical:
            frame[name] = frame[name].astype(np.float64)
        elif name == 'player_to_predict':
            frame[name] = frame[name].astype(bool)
        else:
            frame[name] = frame[name].astype('string')
    return frame


def _canonical_xy(values, left):
    values = values.astype(np.float64, copy=True)
    return np.array([120.0, 53.3]) - values if left else values


def _one_play(group, player_info, play_info, game_info, target_policy,
              min_history_frames, max_horizon):
    def reject(reason, detail):
        raise _RejectedPlay(reason, detail)

    key = (int(group.gameId.iloc[0]), int(group.playId.iloc[0]))
    if key not in play_info.index or key[0] not in game_info.index:
        reject('missing_play_or_game_metadata', 'No unique play/game metadata for tracking key')
    play, game = play_info.loc[key], game_info.loc[key[0]]
    events = {}
    for event in ('ball_snap', 'pass_forward', 'pass_arrived'):
        frames = np.sort(group.loc[group.event == event, 'frameId'].unique())
        if len(frames) != 1:
            reject('invalid_event_chain', f'{event}: expected one unique frame, got {frames.tolist()}')
        events[event] = int(frames[0])
    snap, release, arrival = (events[event] for event in ('ball_snap', 'pass_forward', 'pass_arrived'))
    if not snap < release < arrival:
        reject('invalid_event_order', f'snap={snap}, release={release}, arrival={arrival}')
    history_frames, horizon = release - snap + 1, arrival - release
    if history_frames < min_history_frames:
        reject('short_history', f'{history_frames} observed frames; require {min_history_frames}')
    if horizon > max_horizon:
        reject('excessive_horizon', f'{horizon} future frames; capacity {max_horizon}; no truncation')
    direction = group.playDirection.dropna().unique()
    if group.playDirection.isna().any() or len(direction) != 1 or direction[0] not in ('left', 'right'):
        reject('invalid_play_direction', 'Expected one left/right direction for the play')
    left = direction[0] == 'left'
    if group.team.isna().any() or not group.team.isin(('home', 'away', 'football')).all():
        reject('invalid_team', 'Tracking team must be home, away or football')
    ball_rows = group[group.team == 'football']
    if ball_rows.nflId.notna().any():
        reject('invalid_ball_identity', 'Football rows must not carry a player nflId')
    if ball_rows.frameId.duplicated().any():
        reject('duplicate_ball_frame', 'Football frame keys are not unique')
    landing = ball_rows.loc[ball_rows.frameId == arrival, ['x', 'y']]
    if len(landing) != 1 or not np.isfinite(landing.to_numpy(dtype=np.float64)).all():
        reject('missing_ball_landing', 'Need one finite football coordinate at pass_arrived')
    ball = landing.to_numpy(dtype=np.float64)[0]
    if not (0 <= ball[0] <= 120 and 0 <= ball[1] <= 53.3):
        reject('invalid_ball_landing', 'Football landing lies outside field bounds')
    roster = group[group.team != 'football'].copy()
    if roster.empty or roster.nflId.isna().any():
        reject('invalid_player_identity', 'Non-football tracking must have nflId')
    try:
        _integer_column(roster, 'nflId', 'tracking')
    except ValueError as error:
        reject('invalid_player_identity', str(error))
    if roster.duplicated(['nflId', 'frameId']).any():
        reject('duplicate_player_frame', 'Repeated player/frame tracking key')
    if roster.groupby('nflId').team.nunique().gt(1).any():
        reject('changing_player_team', 'A player changes home/away team within a play')
    ids = np.sort(roster.nflId.unique())
    if not 2 <= len(ids) <= 22 or not set(ids).issubset(player_info.index):
        reject('invalid_roster', 'Need 2..22 tracked players with player metadata')
    segment = roster[roster.frameId.between(snap, arrival)].copy()
    expected = pd.MultiIndex.from_product([ids, np.arange(snap, arrival + 1)], names=['nflId', 'frameId'])
    actual = pd.MultiIndex.from_frame(segment[['nflId', 'frameId']])
    if len(actual) != len(expected) or len(expected.difference(actual)):
        reject('missing_player_frames', 'Every tracked player must cover every snap..arrival frame')
    segment = segment.set_index(['nflId', 'frameId']).reindex(expected).reset_index()
    if not np.isfinite(segment[['x', 'y', 's', 'a', 'dir', 'o']].to_numpy(dtype=np.float64)).all():
        reject('nonfinite_motion', 'Player motion has nonfinite values within snap..arrival')
    if (segment.s < 0).any() or not segment.x.between(0, 120).all() or not segment.y.between(0, 53.3).all():
        reject('invalid_motion', 'Negative speed or out-of-field player coordinates')
    # Team metadata determine possession; no future motion is used for offense.
    possession = play.possessionTeam
    if any(pd.isna(value) or not str(value).strip() for value in
           (possession, game.homeTeamAbbr, game.visitorTeamAbbr)):
        reject('invalid_possession', 'Missing possession or game team abbreviation')
    if game.homeTeamAbbr == game.visitorTeamAbbr:
        reject('invalid_possession', 'Home and visitor abbreviations must differ')
    if possession == game.homeTeamAbbr:
        offense = 'home'
    elif possession == game.visitorTeamAbbr:
        offense = 'away'
    else:
        reject('invalid_possession', 'possessionTeam matches neither game team; no guessed alias')
    team = roster.drop_duplicates('nflId').set_index('nflId').team
    positions = player_info.loc[ids, 'position']
    if positions.isna().any() or positions.astype(str).str.strip().eq('').any():
        reject('missing_player_position', 'Player position metadata are required')
    offense_ids = [int(identity) for identity in ids if team.loc[identity] == offense]
    defense_ids = [int(identity) for identity in ids if team.loc[identity] != offense]
    qbs = [identity for identity in offense_ids if positions.loc[identity] == 'QB']
    if len(qbs) != 1:
        reject('ambiguous_or_missing_qb', f'Need one offensive QB; found {len(qbs)}')
    passer = qbs[0]
    candidates = [identity for identity in offense_ids if identity != passer]
    if not candidates or not defense_ids:
        reject('missing_receiver_or_defense', 'Need non-QB offensive candidate and defender')
    at_arrival = segment[segment.frameId == arrival].set_index('nflId')
    # This role is inferred from historical future labels, not an observed assignment.
    distances = ((at_arrival.loc[candidates, ['x', 'y']].to_numpy(dtype=np.float64) - ball) ** 2).sum(axis=1)
    receiver = min(zip(distances, candidates), key=lambda item: (item[0], item[1]))[1]
    roles = {identity: ('Passer' if identity == passer else 'Targeted Receiver' if identity == receiver
                       else 'Defensive Coverage' if identity in defense_ids else 'Other Route Runner') for identity in ids}
    targets = set(int(identity) for identity in ids) if target_policy == 'all_tracked_players' else {receiver, *defense_ids}
    xy = _canonical_xy(segment[['x', 'y']].to_numpy(dtype=np.float64), left)
    segment[['x', 'y']] = xy
    segment[['dir', 'o']] = ((90.0 - segment[['dir', 'o']]) + (180.0 if left else 0.0)) % 360.0
    ball = _canonical_xy(ball, left)
    inputs = pd.DataFrame({
        'game_id': key[0], 'play_id': key[1], 'nfl_id': segment.nflId,
        'frame_id': segment.frameId, 'player_to_predict': segment.nflId.isin(targets),
        'player_side': segment.team.map(lambda value: 'Offense' if value == offense else 'Defense'),
        'player_role': segment.nflId.map(roles), 'player_position': segment.nflId.map(positions),
        **{name: segment[name] for name in ('x', 'y', 's', 'a', 'dir', 'o')},
        'num_frames_output': horizon, 'ball_land_x': ball[0], 'ball_land_y': ball[1],
        'week': int(game.week), 'season': SEASON, 'source_play_direction': direction[0],
        'coordinate_system': COORDINATE_SYSTEM,
    }).loc[segment.frameId <= release].reset_index(drop=True)
    future = segment[(segment.frameId > release) & segment.nflId.isin(targets)]
    outputs = pd.DataFrame({'game_id': key[0], 'play_id': key[1], 'nfl_id': future.nflId,
                            'frame_id': future.frameId - release, 'source_frame_id': future.frameId,
                            'x': future.x, 'y': future.y}).reset_index(drop=True)
    record = dict(game_id=key[0], play_id=key[1], game_play_id=f'{key[0]}_{key[1]}',
                  week=int(game.week), season=SEASON, snap_frame=snap, release_frame=release,
                  arrival_frame=arrival, history_frames=history_frames, num_frames_output=horizon,
                  input_players=len(ids), target_players=len(targets), passer_id=passer,
                  receiver_id=receiver, ball_land_x=ball[0], ball_land_y=ball[1],
                  source_play_direction=direction[0], coordinate_system=COORDINATE_SYSTEM,
                  target_policy=target_policy)
    return inputs, outputs, record


def build_historical_tables(tracking, players, plays, games, *, target_policy,
                            validation_game_ids, source_edition=SOURCE_EDITION,
                            min_history_frames=2, max_horizon=48):
    """Build canonical 2018 training rows, retaining an audit of excluded plays.

    Target policy is REQUIRED: all_tracked_players or receiver_and_defenders.
    Expected bad plays are excluded with reasons; malformed schemas/metadata,
    foreign tracking seasons and unsupported editions fail the whole build.
    """
    if source_edition != SOURCE_EDITION:
        raise ValueError('Only the 2021 edition / 2018 season is supported; 2023-edition ball imputation is unresolved')
    if target_policy not in POLICIES:
        raise ValueError(f'Explicit target_policy required: {POLICIES}')
    if type(min_history_frames) is not int or min_history_frames < 2 or type(max_horizon) is not int or max_horizon < 1:
        raise ValueError('Require min_history_frames >= 2 and max_horizon >= 1')
    reserved = set(normalize_validation_game_ids(validation_game_ids))
    player_info = _metadata(players, ('nflId', 'position'), ('nflId',), 'players')
    play_info = _metadata(plays, ('gameId', 'playId', 'possessionTeam'), ('gameId', 'playId'), 'plays')
    game_info = _metadata(games, ('gameId', 'week', 'homeTeamAbbr', 'visitorTeamAbbr'), ('gameId',), 'games')
    _integer_column(game_info, 'week', 'games')
    if game_info.week.gt(17).any():
        raise ValueError('2018 games.week must be in 1..17')
    _require_columns(tracking, TRACKING_COLUMNS, 'tracking')
    if 'coordinate_system' in tracking and tracking.coordinate_system.eq(COORDINATE_SYSTEM).any():
        raise ValueError('Already canonical tracking cannot receive the raw NFL angle conversion again')
    tracking = tracking.copy()
    if tracking.empty:
        raise ValueError('Tracking table is empty')
    for name in ('gameId', 'playId', 'frameId'):
        _integer_column(tracking, name, 'tracking')
    if not (tracking.gameId // 1_000_000 == SEASON).all():
        raise ValueError('Historical training tracking must contain only season-2018 game IDs')
    included_inputs, included_outputs, included_plays, rejected = [], [], [], []
    for (game, play), group in tracking.groupby(['gameId', 'playId'], sort=True):
        if int(game) in reserved:
            rejected.append(dict(game_id=game, play_id=play, reason='reserved_validation_game',
                                 detail='Whole game excluded before historical role or target construction'))
            continue
        try:
            inp, out, record = _one_play(group, player_info, play_info, game_info, target_policy,
                                         min_history_frames, max_horizon)
        except _RejectedPlay as error:
            rejected.append(dict(game_id=game, play_id=play, reason=error.reason, detail=str(error)))
            continue
        included_inputs.append(inp)
        included_outputs.append(out)
        included_plays.append(record)
    def combine(frames):
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    result = HistoricalTables(_typed(combine(included_inputs), 'inputs'),
                              _typed(combine(included_outputs), 'outputs'),
                              _typed(pd.DataFrame(included_plays), 'plays'),
                              _typed(pd.DataFrame(rejected), 'exclusions'))
    for frame in (result.inputs, result.outputs):
        if frame.duplicated(['game_id', 'play_id', 'nfl_id', 'frame_id']).any():
            raise ValueError('Reconstructed player/frame keys are not unique')
    if set(result.plays.game_id) & reserved:
        raise ValueError('Historical reconstruction leaked a validation game')
    return result


def canonical_play_arrays(inputs, outputs):
    """One canonical play -> source-shaped i_data/o_data, with no angle conversion.

    Physical arrays are float32; parquet rows keep float64 labels. This helper
    is not the current raw-NFL CSV loader, which would rotate/convert twice.
    """
    _require_columns(inputs, INPUT_COLUMNS, 'canonical input')
    _require_columns(outputs, OUTPUT_COLUMNS, 'canonical output')
    if inputs.empty or outputs.empty or inputs[['game_id', 'play_id']].drop_duplicates().shape[0] != 1:
        raise ValueError('Expected one nonempty canonical input/output play')
    if not inputs.coordinate_system.eq(COORDINATE_SYSTEM).all():
        raise ValueError('Unknown canonical coordinate/angle convention')
    inputs, outputs = inputs.copy(), outputs.copy()
    for frame, columns in ((inputs, ('game_id', 'play_id', 'nfl_id', 'frame_id', 'num_frames_output', 'week', 'season')),
                           (outputs, ('game_id', 'play_id', 'nfl_id', 'frame_id', 'source_frame_id'))):
        for name in columns:
            _integer_column(frame, name, 'canonical')
    if not inputs.player_to_predict.map(lambda value: isinstance(value, (bool, np.bool_))).all():
        raise ValueError('Canonical target flags must be booleans')
    for name in ('num_frames_output', 'week', 'season', 'source_play_direction'):
        if inputs[name].isna().any() or inputs[name].nunique() != 1:
            raise ValueError(f'Changing canonical play metadata: {name}')
    if not inputs.season.eq(SEASON).all() or not (inputs.game_id // 1_000_000).eq(SEASON).all():
        raise ValueError('Canonical historical play must be season 2018')
    if not inputs.week.between(1, 17).all() or not inputs.source_play_direction.isin(('left', 'right')).all():
        raise ValueError('Invalid canonical week or source direction')
    metadata = inputs[['nfl_id', 'player_to_predict', 'player_role', 'player_side', 'player_position']].drop_duplicates()
    if metadata.isna().any().any():
        raise ValueError('Missing canonical player metadata')
    if metadata.nfl_id.duplicated().any():
        raise ValueError('Changing player metadata')
    metadata = metadata.sort_values(['player_to_predict', 'nfl_id'], ascending=[False, True]).reset_index(drop=True)
    ids = metadata.nfl_id.to_numpy(dtype=np.int64)
    selected = metadata.loc[metadata.player_to_predict, 'nfl_id'].to_numpy(dtype=np.int64)
    if not len(selected) or not 2 <= len(ids) <= 22:
        raise ValueError('Invalid canonical target count or horizon')
    horizon = int(inputs.num_frames_output.iloc[0])
    frames = np.sort(inputs.frame_id.unique())
    if len(frames) < 2 or not np.array_equal(frames, np.arange(frames[0], frames[-1] + 1)):
        raise ValueError('Gapped canonical observed clock')
    input_index = pd.MultiIndex.from_product([ids, frames], names=['nfl_id', 'frame_id'])
    output_index = pd.MultiIndex.from_product([selected, np.arange(1, horizon + 1)], names=['nfl_id', 'frame_id'])
    for frame, index, name in ((inputs, input_index, 'input'), (outputs, output_index, 'output')):
        if frame.duplicated(['nfl_id', 'frame_id']).any():
            raise ValueError(f'Duplicate canonical {name} frame')
        actual = pd.MultiIndex.from_frame(frame[['nfl_id', 'frame_id']])
        if len(actual) != len(index) or len(index.difference(actual)):
            raise ValueError(f'Incomplete canonical {name} frame coverage')
    key = tuple(inputs[['game_id', 'play_id']].iloc[0])
    if not ((outputs.game_id == key[0]) & (outputs.play_id == key[1])).all():
        raise ValueError('Canonical input/output play mismatch')
    if not outputs.source_frame_id.eq(frames[-1] + outputs.frame_id).all():
        raise ValueError('Canonical source future clock must equal release frame + future frame')
    if (inputs.s.lt(0).any() or not inputs.x.between(0, 120).all() or
            not inputs.y.between(0, 53.3).all() or not outputs.x.between(0, 120).all() or
            not outputs.y.between(0, 53.3).all() or
            not inputs[['dir', 'o']].ge(0).all().all() or
            not inputs[['dir', 'o']].lt(360).all().all()):
        raise ValueError('Invalid canonical physical values or mathematical angles')
    ordered_input = inputs.set_index(['nfl_id', 'frame_id']).reindex(input_index)
    ordered_output = outputs.set_index(['nfl_id', 'frame_id']).reindex(output_index)
    i_data = ordered_input[['x', 'y', 's', 'a', 'dir', 'o']].to_numpy(np.float32).reshape(len(ids), len(frames), 6)
    o_data = ordered_output[['x', 'y']].to_numpy(np.float32).reshape(len(selected), horizon, 2)
    landing = inputs[['ball_land_x', 'ball_land_y']].drop_duplicates().to_numpy(np.float32)
    if len(landing) != 1 or not all(np.isfinite(value).all() for value in (i_data, o_data, landing)):
        raise ValueError('Nonfinite canonical arrays or inconsistent landing point')
    passer = np.flatnonzero(metadata.player_role.eq('Passer'))
    receiver = np.flatnonzero(metadata.player_role.eq('Targeted Receiver'))
    if len(passer) != 1 or len(receiver) != 1:
        raise ValueError('Canonical play needs one passer and one receiver')
    if (not metadata.player_side.isin(('Offense', 'Defense')).all() or
            not metadata.player_role.isin(('Passer', 'Targeted Receiver', 'Other Route Runner', 'Defensive Coverage')).all() or
            not metadata.loc[metadata.player_role.ne('Defensive Coverage'), 'player_side'].eq('Offense').all() or
            not metadata.loc[metadata.player_role.eq('Defensive Coverage'), 'player_side'].eq('Defense').all() or
            metadata.player_position.iloc[passer[0]] != 'QB' or
            metadata.player_position.iloc[receiver[0]] == 'QB' or
            not metadata.player_to_predict.iloc[receiver[0]] or
            not (0 <= landing[0, 0] <= 120 and 0 <= landing[0, 1] <= 53.3)):
        raise ValueError('Inconsistent canonical roles, sides or landing point')
    # Match the dictionary metadata shape expected by existing source adapters.
    metadata = metadata[['nfl_id', 'player_to_predict', 'player_role']]
    return {'i_data': i_data, 'o_data': o_data, 'i_info_df': metadata,
            'i_nfl_ids': ids, 'o_nfl_ids': selected, 'ball_land_xy': landing[0],
            'passer_xy': i_data[passer[0], :, :2], 'receiver_xy': i_data[receiver[0], :, :2],
            'o_df': ordered_output.reset_index(), 'coordinate_system': COORDINATE_SYSTEM}


def _sha256(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def _source_record(path):
    with path.open(newline='', encoding='utf-8-sig') as stream:
        columns = next(csv.reader(stream), [])
    if not columns or any(not name.strip() for name in columns) or len(set(columns)) != len(columns):
        raise ValueError('Local CSV header has absent or duplicate column names')
    return {'path': str(path.resolve()), 'bytes': path.stat().st_size,
            'sha256': _sha256(path), 'columns': columns}


def build_historical_directory(raw_directory, output_directory, *, weeks, target_policy,
                                validation_game_ids, source_edition=SOURCE_EDITION,
                                min_history_frames=2, max_horizon=48,
                                validation_split_path=None):
    """Read only local weekly CSVs; write immutable per-week canonical parquet.

    An incomplete build has no completion manifest. Source hashes, actual CSV
    headers, excluded-play reasons and target/coordinate policies are retained.
    No files are downloaded and no shared cache or normalization is constructed.
    """
    if source_edition != SOURCE_EDITION:
        raise ValueError('2023-edition construction is unsupported: ball-coordinate imputation unresolved')
    raw, destination = Path(raw_directory).resolve(), _workspace_destination(output_directory)
    reserved = normalize_validation_game_ids(validation_game_ids)
    if target_policy not in POLICIES:
        raise ValueError(f'Explicit target_policy required: {POLICIES}')
    if type(min_history_frames) is not int or min_history_frames < 2 or type(max_horizon) is not int or max_horizon < 1:
        raise ValueError('Require min_history_frames >= 2 and max_horizon >= 1')
    split_path = Path(validation_split_path).resolve() if validation_split_path is not None else None
    split_hash = _sha256(split_path) if split_path is not None else None
    if split_path is not None and validation_games_from_split(split_path) != set(reserved):
        raise ValueError('Validation split disagrees with reserved validation_game_ids')
    weeks = list(weeks)
    if not weeks or any(type(week) is not int or not 1 <= week <= 17 for week in weeks) or len(set(weeks)) != len(weeks):
        raise ValueError('Choose unique 2018 weeks in 1..17')
    paths = [raw / name for name in ('players.csv', 'plays.csv', 'games.csv')]
    paths += [raw / f'week{week}.csv' for week in sorted(weeks)]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f'Required local CSV not present: {path}; builder performs no download')
    if destination.exists():
        raise FileExistsError(f'Output already exists; refuse overwrite: {destination}')
    # Snapshot before parsing, so metadata cannot change between parsing and hashing.
    records = [_source_record(path) for path in paths]
    if any('coordinate_system' in record['columns'] for record in records[3:]):
        raise ValueError('Raw historical CSV must not carry a canonical coordinate_system marker')
    players, plays, games = (pd.read_csv(path, float_precision='round_trip') for path in paths[:3])
    destination.mkdir(parents=True, exist_ok=False)
    outputs, exclusions, totals, seen = [], Counter(), Counter(), set()
    for week, path in zip(sorted(weeks), paths[3:]):
        tracking = pd.read_csv(path, usecols=list(TRACKING_COLUMNS), float_precision='round_trip')
        keys = set(map(tuple, tracking[['gameId', 'playId']].drop_duplicates().to_numpy()))
        if seen & keys:
            raise ValueError('Tracking play duplicated across weekly source files')
        seen |= keys
        tables = build_historical_tables(tracking, players, plays, games, target_policy=target_policy,
                                          validation_game_ids=reserved,
                                          min_history_frames=min_history_frames, max_horizon=max_horizon)
        if not tables.plays.empty and not tables.plays.week.eq(week).all():
            raise ValueError('Tracking filename week disagrees with games metadata')
        folder = destination / f'week{week:02d}'
        folder.mkdir()
        counts = {}
        for name in ('inputs', 'outputs', 'plays', 'exclusions'):
            frame = getattr(tables, name)
            target = folder / f'{name}.parquet'
            frame.to_parquet(target, index=False)
            outputs.append({'path': str(target.relative_to(destination)), 'rows': len(frame),
                            'sha256': _sha256(target), 'bytes': target.stat().st_size})
            counts[name] = len(frame)
            totals[name] += len(frame)
        exclusions.update(tables.exclusions.reason.tolist())
        print(json.dumps({'event': 'historical_week_complete', 'week': week, **counts}), flush=True)
    if not totals['plays']:
        raise ValueError('No historical plays retained; inspect exclusions before proceeding')
    # Hash again to reject mixed versions while shared acquisition is in progress.
    if any(_sha256(record['path']) != record['sha256'] for record in records):
        raise ValueError('Local source changed during historical reconstruction')
    if split_path is not None and _sha256(split_path) != split_hash:
        raise ValueError('Validation split changed during historical reconstruction')
    manifest = {'format_version': 1, 'status': 'complete', 'source_edition': SOURCE_EDITION,
                'historical_season': SEASON, 'partition': 'training_only',
                'coordinate_system': COORDINATE_SYSTEM, 'target_policy': target_policy,
                'receiver_definition': 'nearest non-QB offensive tracked player at pass_arrived; nflId breaks ties',
                'max_horizon': max_horizon, 'min_history_frames': min_history_frames,
                'validation_games_excluded': list(reserved),
                'input_clock': 'original frameId from snap through release inclusive',
                'output_clock': '1..H from release+1 through arrival inclusive',
                'angle_transform': '(90 - raw_heading + (180 if left else 0)) % 360; applied once',
                'label_precision': 'float64 parquet parsed from supplied CSV; optional source-shaped arrays float32',
                'source_schema_status': 'expected 2021 columns checked against supplied local CSV headers; authenticity unverified',
                'source_version': 'local content SHA-256 only; no independently verified upstream version/checksum',
                'real_historical_source_verified': False,
                'files': records, 'artifacts': outputs, 'totals': dict(totals),
                'exclusion_reasons': dict(sorted(exclusions.items())),
                'builder_source_sha256': _sha256(__file__), 'downloads': False,
                'dependencies': {'numpy': np.__version__, 'pandas': pd.__version__}}
    import pyarrow
    manifest['dependencies']['pyarrow'] = pyarrow.__version__
    if split_path is not None:
        manifest.update(validation_split=str(split_path), validation_split_sha256=split_hash)
    with (destination / 'manifest.json').open('x') as stream:
        stream.write(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    return manifest
