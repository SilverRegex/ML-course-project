"""Retrieve observed train-only trajectory corrections and score a frozen forecast on CPU."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import pyarrow
import scipy
from scipy.spatial.distance import cdist

from analyze_leading import (KEYS, align_predictions, finite_coordinates, normalize_keys,
                             paired_game_bootstrap, pooled_rmse, split_fingerprints, squared_errors)

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'research/route_memory_probe'
CACHE = ROOT / 'data/cache'
LEADING = CACHE / 'leading_reference'
CHAMPION = ROOT / 'out/neural/top_places_round_20261125/runs/champion_physical_huber_seed0'
PROTOCOL = OUTPUT / 'protocol.json'
PINS = {
    PROTOCOL: '72719c51c485af84640c95936b30336b0b4c5dc91288c3fc88f3a5200ba32358',
    LEADING / 'manifest.json': 'cd12c663f1a9205544bf151e216eb9c0fd4829ac033c6c1fcf2d9ddb7e4c1d45',
    LEADING / 'split.json': 'c0c979e0572556c80ade0f72bff93551b122d3b1900e326a132ab0989d6ea48a',
    CACHE / 'feats_train.parquet': 'cabffc88aae0cc9cbd18f316d01c9ab3be1016351cbd1ac8fac20b8b6135fdbc',
    CACHE / 'feats_val.parquet': '02f06a7f73bdb75236fb24e11ea070caeb6eae3e59cee7d2f2fc21b0bfb964ea',
    CHAMPION / 'result.json': '663c83ee069f1c13279affc59e66090cedd7cf3dbf7e76e9e6034df63adfd964',
    CHAMPION / 'split.json': 'd15003dd4e0f0648ae03092247cff70a6dd62e38a3004abcfb47663e3fe488bd',
}
PLAY = KEYS[:2]
PLAYER = KEYS[:3]
RELEASE = PLAYER + ['week', 'player_role', 'player_to_predict', 'play_direction', 'num_frames_output',
                    'x', 'y', 'vx', 'vy', 'n_5', 'frame_id', 'n_obs', 'dx_net_5', 'dy_net_5', 'ball_land_x', 'ball_land_y']
DT = 0.1


def sha(data):
    return hashlib.sha256(data).hexdigest()


def source(path, ledger, expected=None):
    data = path.read_bytes()
    checksum = sha(data)
    if checksum != (expected or PINS[path]):
        raise ValueError(f'Source digest mismatch for {path}')
    ledger[str(path.relative_to(ROOT))] = checksum
    return data


def json_data(value):
    return (json.dumps(value, indent=2, allow_nan=False) + '\n').encode()


def publish(path, data):
    """Publish complete artifacts. An identical rerun verifies the existing file."""
    with NamedTemporaryFile(dir=path.parent) as temp:
        temp.write(data)
        temp.flush()
        try:
            path.hardlink_to(temp.name)
        except FileExistsError:
            if path.read_bytes() != data:
                raise ValueError(f'Existing artifact differs on reproduction: {path}') from None


def retained(release, split, weeks, complete):
    """The archive omits a few training plays. Every validation play must match."""
    keys = PLAY + ['week']
    wanted = normalize_keys(pd.DataFrame(split)[keys], 'retained play', PLAY)
    observed = normalize_keys(release[keys].drop_duplicates(), 'release play', PLAY)
    if set(release.week.unique()) != set(weeks) or set(wanted.week.unique()) != set(weeks):
        raise ValueError('Unexpected weeks in release cache or retained split')
    membership = wanted.merge(observed, on=keys, how='outer', indicator=True)
    if membership._merge.eq('left_only').any() or (complete and membership._merge.ne('both').any()):
        raise ValueError('Requested split and observed play/week keys differ')
    return release.merge(wanted, on=keys, validate='many_to_one')


def player_context(release, excluded=frozenset()):
    if release.duplicated(PLAYER).any() or not pd.api.types.is_bool_dtype(release.player_to_predict):
        raise ValueError('Invalid input player identities or prediction flags')
    receivers = release.loc[release.player_role.eq('Targeted Receiver'), PLAYER + ['x', 'y', 'vx', 'vy']]
    receivers = receivers.rename(columns={c: 'receiver_' + c for c in ['nfl_id', 'x', 'y', 'vx', 'vy']})
    players = release.loc[release.player_to_predict].merge(receivers, on=PLAY, how='left', validate='many_to_one')
    if players.receiver_nfl_id.isna().any():
        raise ValueError('Missing targeted receiver at release')
    eligible = ~players.nfl_id.isin(excluded) & ~players.receiver_nfl_id.isin(excluded)
    return normalize_keys(players.loc[eligible], 'eligible release players', PLAYER)


def aligned_features(players, scales):
    """Assemble only release-time vectors. Basis rows project raw xy to local coordinates."""
    xy = finite_coordinates(players, ['x', 'y'], 'anchor')
    velocity = finite_coordinates(players, ['vx', 'vy'], 'velocity')
    receiver = finite_coordinates(players, ['receiver_x', 'receiver_y'], 'receiver') - xy
    ball = finite_coordinates(players, ['ball_land_x', 'ball_land_y'], 'ball') - xy
    horizon = players.num_frames_output.to_numpy(np.int64)
    count = players.n_5.to_numpy()
    if (not np.array_equal(horizon, players.num_frames_output) or (horizon <= 0).any()
            or not np.isin(count, np.arange(1, 6)).all() or not players.play_direction.isin(['right', 'left']).all()):
        raise ValueError('Invalid horizon, history window or play direction')
    seconds = horizon * DT
    offense = np.zeros_like(xy)
    offense[:, 0] = np.where(players.play_direction.eq('right'), 1., -1.)
    forward = np.where((np.linalg.norm(velocity, axis=1) > 0.5)[:, None], velocity, ball)
    forward = np.where((np.linalg.norm(forward, axis=1) > 0)[:, None], forward, offense)
    forward = forward / np.linalg.norm(forward, axis=1, keepdims=True)
    lateral = np.column_stack((-forward[:, 1], forward[:, 0]))
    side = (lateral * ball).sum(axis=1)
    for tie in (receiver, offense):
        side = np.where(np.abs(side) <= 1e-10, (lateral * tie).sum(axis=1), side)
    lateral = lateral * np.where(side < -1e-10, -1., 1.)[:, None]
    basis = np.stack((forward, lateral), axis=1)
    # Positive unique historical frame IDs and n_obs == last frame imply contiguity.
    if (not np.array_equal(players.n_obs, players.frame_id)
            or not np.array_equal(count, np.minimum(players.n_obs, 5))):
        raise ValueError('Historical secant requires contiguous release frames')
    recent = finite_coordinates(players, ['dx_net_5', 'dy_net_5'], 'history') / (DT * np.maximum(count - 1, 1)[:, None])
    recent = np.where((count > 1)[:, None], recent, velocity)
    vectors = {
        'release_velocity': velocity,
        'recent_minus_release_velocity': recent - velocity,
        'ball_endpoint_residual_velocity': (ball - velocity * seconds[:, None]) / np.maximum(seconds, 0.5)[:, None],
        'receiver_offset': receiver,
        'receiver_relative_velocity': finite_coordinates(players, ['receiver_vx', 'receiver_vy'], 'receiver velocity') - velocity,
    }
    columns = {'horizon_seconds': seconds}
    for name, vector in vectors.items():
        local = np.einsum('nij,nj->ni', basis, vector)
        columns[name + '_forward'], columns[name + '_lateral'] = local.T
    if columns.keys() != scales.keys() or any(s <= 0 for s in scales.values()):
        raise ValueError('Invalid descriptor scale contract')
    features = np.column_stack([columns[name] / scale for name, scale in scales.items()])
    return features, basis


def request_rows(players):
    # Construct every request from player flags and supplied horizon alone.
    horizons = players.num_frames_output.to_numpy(np.int64)
    player_index = np.repeat(np.arange(len(players)), horizons)
    rows = players.iloc[player_index][PLAYER + ['week', 'player_role', 'play_direction']].reset_index(drop=True)
    rows['frame_id'] = np.arange(len(rows)) - np.repeat(np.cumsum(horizons) - horizons, horizons) + 1
    return rows, player_index


def raw_outputs(weeks, file_hashes, ledger):
    frames = []
    for week in weeks:
        path = ROOT / f'data/raw/train/output_2023_w{week:02}.csv'
        payload = source(path, ledger, file_hashes[str(path.relative_to(ROOT))])
        frame = pd.read_csv(io.BytesIO(payload), usecols=KEYS + ['x', 'y'], float_precision='round_trip')
        frames.append(frame.assign(week=week))
    return normalize_keys(pd.concat(frames, ignore_index=True), 'raw output')


def donor_paths(players, targets, basis):
    rows, index = request_rows(players)
    selected = targets.merge(players[PLAYER], on=PLAYER, validate='many_to_one').sort_values(KEYS).reset_index(drop=True)
    if not rows[KEYS + ['week']].equals(selected[KEYS + ['week']].astype({'week': rows.week.dtype})):
        raise ValueError('Donor paths must cover exactly the expected train-only frames and weeks')
    raw = finite_coordinates(selected, ['x', 'y'], 'donor labels')
    anchor = players[['x', 'y']].to_numpy(np.float64)[index]
    velocity = players[['vx', 'vy']].to_numpy(np.float64)[index]
    step = rows.frame_id.to_numpy()
    correction = raw - (anchor + (step * DT)[:, None] * velocity)
    table = np.full((len(players), step.max() + 1, 2), np.nan)
    table[:, 0] = 0.
    table[index, step] = np.einsum('nij,nj->ni', basis[index], correction)
    return table


def select_neighbors(donors, queries, donor_features, query_features, k):
    """Exact matching; multiple defenders from a play occupy at most one slot."""
    if set(donors.game_id) & set(queries.game_id):
        raise ValueError('A donor and query share a game')
    if (set(donors.nfl_id) | set(donors.receiver_nfl_id)) & (set(queries.nfl_id) | set(queries.receiver_nfl_id)):
        raise ValueError('A donor and query share an athlete')
    play_codes = donors.groupby(PLAY, sort=False).ngroup().to_numpy()
    neighbors = np.empty((len(queries), k), dtype=np.int64)
    distances = np.empty_like(neighbors, dtype=np.float64)
    for role, query_index in queries.groupby('player_role', sort=False).indices.items():
        train_index = np.flatnonzero(donors.player_role.eq(role))
        if np.unique(play_codes[train_index]).size < k:
            raise ValueError(f'Insufficient distinct donor plays for role {role}')
        for start in range(0, len(query_index), 256):
            batch = query_index[start:start + 256]
            distance = cdist(query_features[batch], donor_features[train_index], metric='sqeuclidean')
            for row, query in enumerate(batch):
                order = np.argsort(distance[row], kind='stable')
                _, first = np.unique(play_codes[train_index[order]], return_index=True)
                keep = order[np.sort(first)[:k]]
                neighbors[query] = train_index[keep]
                distances[query] = distance[row, keep]
    weights = 1. / (0.25 + distances)
    return neighbors, weights / weights.sum(axis=1, keepdims=True)


def transfer(queries, query_basis, donor_horizons, paths, neighbors, weights):
    rows, index = request_rows(queries)
    step = rows.frame_id.to_numpy()
    query_h = queries.num_frames_output.to_numpy(np.int64)[index, None]
    cv = (queries[['x', 'y']].to_numpy(np.float64)[index]
          + (DT * step)[:, None] * queries[['vx', 'vy']].to_numpy(np.float64)[index])
    forecast = cv.copy()
    for start in range(0, len(rows), 4096):
        sl = slice(start, start + 4096)
        players = index[sl]
        selected = neighbors[players]
        h = donor_horizons[selected]
        # Integer arithmetic includes exact endpoints and avoids any extrapolation.
        left, remainder = np.divmod(step[sl, None] * h, query_h[sl])
        right = np.minimum(left + 1, h)
        fraction = (remainder / query_h[sl])[:, :, None]
        interpolated = (1. - fraction) * paths[selected, left] + fraction * paths[selected, right]
        scale = weights[players] * (query_h[sl] / h)
        correction = np.einsum('nk,nkd->nd', scale, interpolated)
        forecast[sl] += np.einsum('ni,nij->nj', correction, query_basis[players])
    if not np.isfinite(forecast).all():
        raise ValueError('Unfilled donor trajectory or nonfinite retrieval forecast')
    return rows.assign(cv_x=cv[:, 0], cv_y=cv[:, 1], retrieval_x=forecast[:, 0], retrieval_y=forecast[:, 1])


def forecast(output):
    ledger = {}
    protocol = json.loads(source(PROTOCOL, ledger))
    manifest = json.loads(source(LEADING / 'manifest.json', ledger))
    file_hashes = {item['path']: item['sha256'] for item in manifest['dataset_files']}
    split = json.loads(source(LEADING / 'split.json', ledger))
    fingerprints = split_fingerprints(split, 'retained')
    train, val = [pd.read_parquet(io.BytesIO(source(CACHE / f'feats_{name}.parquet', ledger)), columns=RELEASE)
                  for name in ('train', 'val')]
    train = retained(train, split['training'], range(1, 17), False)
    val = retained(val, split['validation'], range(17, 19), True)
    excluded = set(val.nfl_id)
    donors = player_context(train, excluded)
    queries = player_context(val)
    used_athletes = set(donors.nfl_id) | set(donors.receiver_nfl_id)
    if used_athletes & excluded:
        raise ValueError('Holdout athlete found in memory')
    print(f'Memory contains {len(donors)} eligible donor trajectories for {len(queries)} queries.', flush=True)
    features, basis = aligned_features(donors, protocol['feature_scales'])
    query_features, query_basis = aligned_features(queries, protocol['feature_scales'])
    training_targets = raw_outputs(range(1, 17), file_hashes, ledger)
    paths = donor_paths(donors, training_targets, basis)
    neighbors, weights = select_neighbors(donors, queries, features, query_features, protocol['k_distinct_plays'])
    rows = transfer(queries, query_basis, donors.num_frames_output.to_numpy(), paths, neighbors, weights)
    output.mkdir(exist_ok=True, parents=True)
    payload = rows.to_parquet(index=False)
    publish(output / 'forecasts.parquet', payload)
    for relative in ['scripts/probe_route_memory.py', 'scripts/analyze_leading.py', 'scripts/build_cache.py',
                     'scripts/build_parquet.py', 'src/nfl_feats.py', 'src/nfl_data.py']:
        ledger[relative] = sha((ROOT / relative).read_bytes())
    evidence = {
        'sources_sha256': ledger, 'forecast_sha256': sha(payload), 'split_fingerprints': fingerprints,
        'versions': {'python': sys.version.split()[0], 'numpy': np.__version__, 'scipy': scipy.__version__,
                     'pandas': pd.__version__, 'pyarrow': pyarrow.__version__},
        'training_games_before_exclusion': train.game_id.nunique(), 'training_requested_players_before_exclusion': int(train.player_to_predict.sum()),
        'donor_games': donors.game_id.nunique(), 'donor_plays': donors.groupby(PLAY).ngroups,
        'donor_trajectories': len(donors), 'donor_observed_future_rows': int(donors.num_frames_output.sum()),
        'donor_forecast_or_receiver_athletes': len(used_athletes), 'excluded_input_roster_athletes': len(excluded),
        'cross_split_context_athlete_overlap': len(used_athletes & excluded), 'cross_split_game_overlap': len(set(donors.game_id) & set(val.game_id)),
        'donors_by_role': donors.player_role.value_counts().to_dict(), 'validation_games': val.game_id.nunique(),
        'validation_plays': val.groupby(PLAY).ngroups, 'validation_athletes_requested': queries.nfl_id.nunique(),
        'query_trajectories': len(queries), 'query_rows_from_input': len(rows),
        'ordered_donor_player_keys_sha256': sha(donors[PLAYER + ['receiver_nfl_id']].to_csv(index=False).encode()),
        'neighbor_indices_sha256': sha(neighbors.astype('<i8').tobytes()),
    }
    publish(output / 'forecast_receipt.json', json_data(evidence))
    print(f'Froze {len(rows)} predictions before opening validation outputs or champion forecasts. SHA-256 {sha(payload)}', flush=True)


def score(output):
    ledger = {}
    receipt = json.loads((output / 'forecast_receipt.json').read_bytes())
    payload = (output / 'forecasts.parquet').read_bytes()
    if sha(payload) != receipt['forecast_sha256'] or receipt['sources_sha256'][str(PROTOCOL.relative_to(ROOT))] != PINS[PROTOCOL]:
        raise ValueError('Forecast or frozen protocol digest mismatch')
    predicted = normalize_keys(pd.read_parquet(io.BytesIO(payload)), 'frozen forecasts')
    manifest = json.loads(source(LEADING / 'manifest.json', ledger))
    files = {item['path']: item['sha256'] for item in manifest['dataset_files']}
    truth = raw_outputs((17, 18), files, ledger)
    if (not truth[KEYS].equals(predicted[KEYS]) or not np.array_equal(truth.week, predicted.week)
            or len(truth) != 62758 or truth.game_id.nunique() != 32):
        raise ValueError('Validation forecasts must cover all original requested rows and weeks')
    truth['play_direction'] = predicted.play_direction
    labels = finite_coordinates(truth, ['x', 'y'], 'original validation')
    champ_result = json.loads(source(CHAMPION / 'result.json', ledger))
    champ_split = json.loads(source(CHAMPION / 'split.json', ledger))
    if split_fingerprints(champ_split, 'archived champion') != receipt['split_fingerprints']:
        raise ValueError('Historical champion split mismatch')
    champ_bytes = source(CHAMPION / 'validation_predictions.parquet', ledger, champ_result['prediction_sha256'])
    champion, _, _ = align_predictions(truth, pd.read_parquet(io.BytesIO(champ_bytes)), 'historical Huber')
    retrieval = finite_coordinates(predicted, ['retrieval_x', 'retrieval_y'], 'retrieval')
    controls = {'constant_velocity': finite_coordinates(predicted, ['cv_x', 'cv_y'], 'constant velocity'),
                'retrieval': retrieval, 'champion': champion, 'diagnostic_blend': 0.9 * champion + 0.1 * retrieval}
    errors = {name: squared_errors(values - labels) for name, values in controls.items()}
    metrics = {name: pooled_rmse(e) for name, e in errors.items()}
    if abs(metrics['champion'] - champ_result['best_rmse_yards']) > 1e-12:
        raise ValueError('Historical champion RMSE mismatch')
    grouped = pd.DataFrame(errors).assign(game_id=truth.game_id, rows=1).groupby('game_id').sum()
    game_bytes = grouped.to_csv(float_format='%.17g').encode()
    comparisons = {}
    for candidate, baseline in [('retrieval', 'constant_velocity'), ('diagnostic_blend', 'champion')]:
        comparison = paired_game_bootstrap(errors[candidate], errors[baseline], truth.game_id, resamples=2000, seed=0)
        comparison['games_improved'] = int((grouped[candidate] < grouped[baseline]).sum())
        comparisons[f'{candidate}_vs_{baseline}'] = comparison
    roles = {role: {'rows': len(idx), **{name: pooled_rmse(e[idx]) for name, e in errors.items()}}
             for role, idx in predicted.groupby('player_role').indices.items()}
    pursue = (comparisons['retrieval_vs_constant_velocity']['ci95_low_yards'] > 0 and
              comparisons['diagnostic_blend_vs_champion']['improvement_yards'] > 0)
    args = champ_result['conditions']['arguments']
    result = {'forecast_sha256': sha(payload), 'forecast_receipt_sha256': sha((output / 'forecast_receipt.json').read_bytes()),
              'scoring_sources_sha256': ledger, 'rows': len(truth), 'game_clusters': truth.game_id.nunique(),
              'pooled_coordinate_rmse_yards': metrics, 'paired_game_bootstrap': comparisons,
              'per_game_error_sums_sha256': sha(game_bytes), 'role_rmse_yards': roles,
              'champion_conditions': {k: args[k] for k in ['model', 'loss', 'seed', 'batch_size', 'epochs']},
              'champion_development_selected_pass': champ_result['best_pass'], 'pursue_learned_retrieval_for_champion': pursue}
    publish(output / 'per_game_error_sums.csv', game_bytes)
    publish(output / 'results.json', json_data(result))
    print(json.dumps({'rmse_yards': metrics, 'comparisons': comparisons, 'pursue_learned_retrieval': pursue}, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=('forecast', 'score'))
    p.add_argument('--output', type=Path, default=OUTPUT)
    args = p.parse_args()
    (forecast if args.phase == 'forecast' else score)(args.output)
