"""Compare leading-method checkpoints against identical independently read labels.

CPU-only artifact analysis; never constructs a model or runs training/inference.
All blends use fixed equal weights. See docs/leading_analysis_metrics.md.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import io
from itertools import combinations
import json
import math
from pathlib import Path
import pickle

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[1]
KEYS = ['game_id', 'play_id', 'nfl_id', 'frame_id']
ROLES = ('Defensive Coverage', 'Targeted Receiver', 'Passer', 'Other Route Runner')
LABEL_TOLERANCE = 1e-9
RESAMPLES, BOOTSTRAP_SEED = 2000, 0
ATTRIBUTION = {
    'champion': 'Champion v13 architecture under the common source-numerical runner.',
    'target_interaction': 'Fourth-place writeup-inspired reconstruction; not the unavailable author training pipeline.',
    'spatiotemporal': 'Final nineteenth-place epsilon inference-inspired reconstruction with local adaptations.',
    'coarse_to_fine': 'Twenty-third-place writeup-inspired reconstruction; common Gaussian objective differs from the described author loss.',
    'selective': 'New selective late-interaction hypothesis and paired controls; not a public winning solution or an established improvement.',
    'recurrent_delta': 'Recurrent-delta reconstruction of leading-solution ideas; not a verified original author training pipeline.',
    'rope_recurrent': 'Rotary recurrent reconstruction of leading-solution ideas; not a verified original author training pipeline.',
    'dual_auxiliary': 'Dual-auxiliary reconstruction of leading-solution ideas; not a verified original author training pipeline.',
    'dynamic_relations': 'New compact historical and future relation hypothesis; complete-system comparison changes the encoder and decoder as well as interactions.',
    'geometric': 'Local invariant-scalar/vector dynamics; pure model excludes absolute field features, an information restriction distinct from symmetry.',
    'probabilistic': 'Local shared-encoder distribution controls; consult encoder_kind and mean-risk weights before attributing an effect to the likelihood.',
    'generative': 'Local conditional flow/diffusion distribution hypothesis; evaluation uses a seeded sample mean, not a truth-selected sample.',
    'path': 'Local shared-encoder path-function/switching hypotheses; basis capacity and known-horizon access remain explicit controls.',
    'engineered': 'Champion encoder/decoder with controlled late target context; local engineering hypothesis, not an original winning pipeline.',
}


class SnapshotUnavailable(ValueError):
    """A running writer has not published a coherent best checkpoint yet."""


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def stamp(path):
    value = path.stat()
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns


def json_bytes(payload):
    def invalid(value):
        raise ValueError(f'Nonfinite JSON number: {value}')
    return json.loads(payload, parse_constant=invalid)


def normalize_keys(frame, label, keys=KEYS):
    """Normalize decimal strings/int64 keys without rounding fractional IDs."""
    missing = set(keys) - set(frame)
    if missing or frame.empty:
        raise ValueError(f'{label}: empty table or missing key columns {sorted(missing)}')
    result = frame.copy()
    for key in keys:
        values = result[key]
        if values.isna().any() or pd.api.types.is_bool_dtype(values):
            raise ValueError(f'{label}: null or invalid {key}')
        if values.dtype == object or pd.api.types.is_string_dtype(values):
            text = values.astype(str)
            if not text.str.fullmatch(r'[0-9]+').all():
                raise ValueError(f'{label}: {key} must contain positive decimal integers')
            values = text
        else:
            numeric = values.to_numpy()
            if not np.isfinite(numeric).all() or not np.equal(numeric, np.floor(numeric)).all():
                raise ValueError(f'{label}: noninteger/nonfinite {key}')
        try:
            integers = values.astype(np.int64)
        except (ValueError, OverflowError, TypeError) as error:
            raise ValueError(f'{label}: {key} is outside int64') from error
        if not integers.gt(0).all():
            raise ValueError(f'{label}: {key} must be positive int64')
        # Unsigned values larger than int64 max must not wrap to a positive ID.
        if pd.api.types.is_numeric_dtype(values) and not np.equal(values, integers).all():
            raise ValueError(f'{label}: {key} cannot be represented as int64')
        result[key] = integers
    if result.duplicated(keys).any():
        raise ValueError(f'{label}: duplicate forecast keys after numeric normalization')
    return result.sort_values(keys).reset_index(drop=True)


def finite_coordinates(frame, columns, label):
    if not set(columns) <= set(frame):
        raise ValueError(f'{label}: missing coordinate columns')
    values = frame[list(columns)].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f'{label}: nonfinite coordinates')
    return values


def align_predictions(truth, frame, label):
    """Require exactly the same keys; score raw truth, never stored model labels."""
    canonical = normalize_keys(truth, 'raw truth')
    aligned = normalize_keys(frame, label)
    if not canonical[KEYS].equals(aligned[KEYS]):
        raise ValueError(f'{label}: forecast keys differ from complete raw validation; no subset join allowed')
    expected = finite_coordinates(canonical, ('x', 'y'), 'raw truth')
    stored = finite_coordinates(aligned, ('x', 'y'), label)
    delta = float(np.max(np.abs(stored - expected)))
    if delta > LABEL_TOLERANCE:
        raise ValueError(f'{label}: target label mismatch ({delta} yards)')
    for column in ('week', 'play_direction'):
        if column not in aligned or not np.array_equal(aligned[column].to_numpy(), canonical[column].to_numpy()):
            raise ValueError(f'{label}: {column} metadata mismatch')
    predictions = finite_coordinates(aligned, ('pred_x', 'pred_y'), label)
    residual = predictions - expected
    if not np.isfinite(residual).all():
        raise ValueError(f'{label}: residual overflow')
    return predictions, residual, delta


def squared_errors(residual):
    with np.errstate(over='ignore'):
        values = np.square(np.asarray(residual, dtype=np.float64)).sum(axis=1)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('Invalid squared errors')
    return values


def pooled_rmse(errors):
    errors = np.asarray(errors, dtype=np.float64)
    if errors.ndim != 1 or not len(errors) or not np.isfinite(errors).all() or (errors < 0).any():
        raise ValueError('Pooled RMSE requires nonempty finite nonnegative per-row x/y squared-error sums')
    return float(np.sqrt(errors.sum() / (2 * len(errors))))


def equal_blend(first, second):
    """Prediction-only arithmetic: no labels, fitting or weight selection."""
    first, second = np.asarray(first, dtype=np.float64), np.asarray(second, dtype=np.float64)
    if first.shape != second.shape or first.ndim != 2 or first.shape[1] != 2:
        raise ValueError('Equal blend requires matching [rows, 2] predictions')
    if not np.isfinite(first).all() or not np.isfinite(second).all():
        raise ValueError('Equal blend requires finite predictions')
    return first * 0.5 + second * 0.5


def paired_game_bootstrap(first, second, games, resamples=RESAMPLES, seed=BOOTSTRAP_SEED):
    """Positive difference means first improves on second; resample whole games."""
    first, second = np.asarray(first, dtype=np.float64), np.asarray(second, dtype=np.float64)
    games = np.asarray(games)
    if first.shape != second.shape or first.shape != games.shape or resamples < 1:
        raise ValueError('Bootstrap inputs must share a nonempty row axis')
    pooled_rmse(first)
    pooled_rmse(second)
    if pd.isna(games).any():
        raise ValueError('Bootstrap game IDs must be non-null')
    identities, inverse = np.unique(games, return_inverse=True)
    count = np.bincount(inverse).astype(np.float64)
    first_sums = np.bincount(inverse, weights=first)
    second_sums = np.bincount(inverse, weights=second)
    rng = np.random.default_rng(seed)
    selected = rng.integers(0, len(identities), size=(resamples, len(identities)))
    denominator = 2 * count[selected].sum(axis=1)
    improvements = (np.sqrt(second_sums[selected].sum(axis=1) / denominator)
                    - np.sqrt(first_sums[selected].sum(axis=1) / denominator))
    return {'improvement_yards': pooled_rmse(second) - pooled_rmse(first),
            'ci95_low_yards': float(np.quantile(improvements, 0.025)),
            'ci95_high_yards': float(np.quantile(improvements, 0.975)),
            'game_clusters': len(identities), 'resamples': resamples, 'seed': seed}


def grouped_errors(truth, errors, columns):
    rows = truth[list(columns)].copy()
    rows['squared_error_sum'] = errors
    result = rows.groupby(list(columns), sort=True, observed=True, dropna=False).agg(
        target_rows=('squared_error_sum', 'size'), squared_error_sum=('squared_error_sum', 'sum')).reset_index()
    result['coordinate_count'] = 2 * result['target_rows']
    result['rmse_yards'] = np.sqrt(result['squared_error_sum'] / result['coordinate_count'])
    total = float(np.sum(errors))
    result['total_squared_error_share'] = result['squared_error_sum'] / total if total else 0.0
    return result


def worst_tail(errors, plays):
    total = float(np.sum(errors))
    records = []
    for unit, values in [('rows', np.asarray(errors)), ('plays', plays['squared_error_sum'].to_numpy())]:
        ordered = np.sort(values)[::-1]
        for fraction in (0.01, 0.05, 0.10):
            count = max(1, math.ceil(len(values) * fraction))
            records.append({'unit': unit, 'ranking': 'squared_error_sum', 'requested_fraction': fraction,
                            'selected_count': count, 'total_count': len(values),
                            'squared_error_share': float(ordered[:count].sum() / total) if total else 0.0})
    return records


def correlation(first, second):
    first, second = np.asarray(first).reshape(-1), np.asarray(second).reshape(-1)
    if len(first) < 2 or np.ptp(first) == 0 or np.ptp(second) == 0:
        return None  # Pearson correlation is undefined for constant residuals.
    return float(np.corrcoef(first, second)[0, 1])


def snapshot_files(directory, names):
    """Snapshot bytes and reject changes to any artifact during the read window."""
    paths = {name: directory / name for name in names}
    before = {name: stamp(path) for name, path in paths.items()}
    payload = {name: path.read_bytes() for name, path in paths.items()}
    after = {name: stamp(path) for name, path in paths.items()}
    if before != after or any(len(payload[name]) != before[name][2] for name in names):
        raise SnapshotUnavailable('Artifacts changed during byte snapshot; retry analysis later')
    return payload


def split_fingerprints(split, label):
    """Validate complete play identities and hash sorted splits without copying lists into reports."""
    result, games = {}, {}
    for name in ('training', 'validation'):
        if name not in split:
            raise ValueError(f'{label}: missing {name} split')
        frame = normalize_keys(pd.DataFrame(split[name]), f'{label} {name}', KEYS[:2])
        if 'week' not in frame:
            raise ValueError(f'{label}: {name} split lacks week')
        frame = normalize_keys(frame, f'{label} {name}', KEYS[:2] + ['week'])
        if 'game_play_id' in frame:
            identity = frame['game_id'].astype(str) + '_' + frame['play_id'].astype(str)
            if not frame['game_play_id'].astype(str).eq(identity).all():
                raise ValueError(f'{label}: inconsistent game_play_id in {name} split')
        canonical = frame[KEYS[:2] + ['week']].to_csv(index=False).encode()
        result[name] = {'plays': len(frame), 'sha256': digest(canonical)}
        games[name] = set(frame['game_id'])
    if games['training'] & games['validation']:
        raise ValueError(f'{label}: training and validation games overlap')
    return result


def run_labels(conditions):
    """Expose recorded model/loss/seed; never infer a loss from a model name."""
    arguments = conditions['arguments']
    configured_loss = arguments.get('loss')
    return {'model_name': arguments['model'], 'seed': arguments['seed'],
            'loss_name': configured_loss if configured_loss is not None else conditions.get('loss'),
            'loss_description': conditions.get('loss'),
            'loss_label_source': 'arguments.loss' if configured_loss is not None else
                                 'conditions.loss' if conditions.get('loss') is not None else 'not_recorded'}


def load_run(directory, allow_running=False):
    """Read a coherent checkpoint/prediction pair or explicitly report a skip."""
    name = directory.name
    status_path = directory / 'status.json'
    if not status_path.is_file():
        return None, {'run': name, 'reason': 'status.json absent; no published pass'}
    status = json_bytes(status_path.read_bytes())
    state = status.get('state')
    if state != 'complete' and (not allow_running or state != 'running'):
        return None, {'run': name, 'reason': f'state={state!r}; complete required unless --allow-running', 'state': state}
    names = ['status.json', 'conditions.json', 'split.json', 'epochs.jsonl', 'best.pt', 'validation_predictions.parquet']
    if state == 'complete':
        names.append('result.json')
    missing = [item for item in names if not (directory / item).is_file()]
    if missing:
        return None, {'run': name, 'reason': f'Missing best/completion artifacts: {missing}', 'state': state}
    try:
        payload = snapshot_files(directory, names)
        current_status = json_bytes(payload['status.json'])
        if current_status != status:
            raise SnapshotUnavailable('Published status changed while beginning snapshot')
        conditions = json_bytes(payload['conditions.json'])
        split = split_fingerprints(json_bytes(payload['split.json']), name)
        lines = payload['epochs.jsonl'].splitlines()
        if not lines or not payload['epochs.jsonl'].endswith(b'\n'):
            raise SnapshotUnavailable('Epoch log has no complete final line')
        records = [json_bytes(line) for line in lines]
        completed = int(current_status['pass'])
        if [row['pass'] for row in records] != list(range(1, completed + 1)):
            raise SnapshotUnavailable('Epoch log and published completed passes disagree')
        latest = records[-1]
        if any(current_status.get(key) != latest.get(key) for key in ('pass', 'best_pass', 'best_rmse_yards')):
            raise SnapshotUnavailable('Epoch log and published best metadata disagree')
        import torch
        checkpoint = torch.load(io.BytesIO(payload['best.pt']), map_location='cpu', weights_only=True)
        if not checkpoint.get('state_dict') or checkpoint.get('conditions') != conditions:
            raise ValueError(f'{name}: checkpoint weights/conditions are missing or inconsistent')
        selected_pass = int(checkpoint['epoch'])
        if (selected_pass != latest['best_pass'] or not 1 <= selected_pass <= completed
                or abs(float(checkpoint['rmse_yards']) - latest['best_rmse_yards']) > 1e-12):
            raise SnapshotUnavailable('Checkpoint does not match the published best; writer may be updating')
        selected_record = records[selected_pass - 1]
        if (checkpoint['model_kind'] != selected_record['evaluated_model']
                or abs(float(checkpoint['rmse_yards']) - selected_record['validation_rmse_yards']) > 1e-12):
            raise ValueError(f'{name}: selected checkpoint disagrees with its epoch record')
        result = json_bytes(payload['result.json']) if state == 'complete' else None
        hashes = {item: digest(value) for item, value in payload.items()}
        if result is not None:
            if (result['checkpoint_sha256'] != hashes['best.pt']
                    or result['prediction_sha256'] != hashes['validation_predictions.parquet']
                    or result['conditions'] != conditions or result['best_pass'] != selected_pass
                    or result['best_rmse_yards'] != checkpoint['rmse_yards']
                    or completed != conditions['arguments']['epochs']):
                raise ValueError(f'{name}: complete result hashes, budget, or metadata disagree')
        frame = pd.read_parquet(io.BytesIO(payload['validation_predictions.parquet']))
        metadata = {'run': name, 'run_directory': str(directory.resolve()),
                    **run_labels(conditions),
                    'analysis_state': 'complete' if state == 'complete' else 'interim',
                    'selected_pass': selected_pass, 'completed_passes': completed,
                    'requested_passes': conditions['arguments']['epochs'], 'model_kind': checkpoint['model_kind'],
                    'parameter_count': conditions['parameter_count'],
                    'training_elapsed_seconds': result['elapsed_seconds'] if result else latest['elapsed_seconds'],
                    'recorded_rmse_yards': checkpoint['rmse_yards'], 'conditions': conditions,
                    'status_snapshot': current_status,
                    # Conditions were checked for exact equality above; retain
                    # them once, avoiding repeated source/cache manifests.
                    'result_snapshot': {key: value for key, value in result.items() if key != 'conditions'} if result else None,
                    'result_conditions': 'conditions' if result else None, 'split_fingerprints': split,
                    'epoch_records': records, 'artifact_sha256': hashes,
                    'checkpoint_deserialization': 'weights_only=True; map_location=cpu',
                    'attribution': ATTRIBUTION.get(conditions['arguments']['model'], 'Local reconstruction; consult recorded sources.')}
        return {'metadata': metadata, 'frame': frame}, None
    except (SnapshotUnavailable, FileNotFoundError) as error:
        return None, {'run': name, 'reason': str(error), 'state': state}


def load_truth(cache_path):
    """Use cache only for identities/roles; read labels from the raw weekly CSVs."""
    payload = snapshot_files(cache_path.parent, [cache_path.name, 'manifest.json'])
    manifest = json_bytes(payload['manifest.json'])
    if digest(payload[cache_path.name]) != manifest['cache_sha256']:
        raise ValueError('Role cache checksum mismatch')
    cache = pickle.loads(payload[cache_path.name])  # Trusted locally built, checksum-verified cache only.
    cache_splits = split_fingerprints(cache, 'role cache')
    validation = normalize_keys(cache['validation'], 'cache validation plays', KEYS[:2])
    weeks = sorted(int(week) for week in validation['week'].unique())
    raw_frames, role_frames, expected_frames, files = [], [], [], []
    manifest_files = {item['path']: item for item in manifest['dataset_files']}
    for week in weeks:
        path = PROJECT / f'data/raw/train/output_2023_w{week:02d}.csv'
        raw_payload = snapshot_files(path.parent, [path.name])[path.name]
        relative = str(path.relative_to(PROJECT))
        if relative not in manifest_files or digest(raw_payload) != manifest_files[relative]['sha256']:
            raise ValueError(f'Raw target file differs from role-cache provenance: {path}')
        frame = pd.read_csv(io.BytesIO(raw_payload), dtype={key: str for key in KEYS[:3]},
                            usecols=KEYS + ['x', 'y'], float_precision='round_trip')
        frame['week'] = week
        raw_frames.append(frame)
        files.append({'path': relative, 'sha256': digest(raw_payload), 'bytes': len(raw_payload)})
    for row in validation.itertuples(index=False):
        play = f'{row.game_id}_{row.play_id}'
        item = cache['data'][play]
        rows = item['o_df'][KEYS + ['play_direction']].copy()
        expected_frames.append(rows)
        info = item['i_info_df'][['nfl_id', 'player_role', 'player_to_predict']].copy()
        if info['nfl_id'].duplicated().any() or not info['player_role'].isin(ROLES).all():
            raise ValueError(f'Invalid cached last-input roles: {play}')
        targets = info.loc[info['player_to_predict'], ['nfl_id', 'player_role']].copy()
        targets['game_id'], targets['play_id'] = row.game_id, row.play_id
        role_frames.append(targets)
    truth = normalize_keys(pd.concat(raw_frames, ignore_index=True), 'raw weekly labels')
    expected = normalize_keys(pd.concat(expected_frames, ignore_index=True), 'cache future keys')
    if not truth[KEYS].equals(expected[KEYS]):
        raise ValueError('Cache validation is a subset or differs from full raw validation weeks')
    truth['play_direction'] = expected['play_direction']
    if not truth['play_direction'].isin(['left', 'right']).all():
        raise ValueError('Invalid validation play direction')
    roles = normalize_keys(pd.concat(role_frames, ignore_index=True), 'cached input roles', KEYS[:3])
    truth = truth.merge(roles, on=KEYS[:3], how='left', validate='many_to_one', indicator=True)
    if not truth['_merge'].eq('both').all():
        raise ValueError('Missing target-player input role; no rows may be dropped')
    truth = truth.drop(columns='_merge').sort_values(KEYS).reset_index(drop=True)
    finite_coordinates(truth, ('x', 'y'), 'raw weekly labels')
    provenance = {'cache_path': str(cache_path), 'cache_sha256': manifest['cache_sha256'],
                  'cache_source_sha256': cache['source_sha256'], 'cache_source_version': cache['source_version'],
                  'manifest_sha256': digest(payload['manifest.json']), 'raw_target_files': files,
                  'split_fingerprints': cache_splits,
                  'role_source': 'Raw input player metadata retained in cache i_info_df, joined by game/play/player identity'}
    return truth, provenance


def compare_arrays(truth, predictions):
    """Pure comparison core shared by the CLI and small synthetic regression tests."""
    truth = normalize_keys(truth, 'comparison truth')
    labels = finite_coordinates(truth, ('x', 'y'), 'comparison truth')
    names = sorted(predictions)
    residuals, errors, metrics, tables = {}, {}, {}, {name: [] for name in ('horizon', 'roles', 'plays', 'games')}
    for name in names:
        values = np.asarray(predictions[name], dtype=np.float64)
        if values.shape != labels.shape or not np.isfinite(values).all():
            raise ValueError(f'{name}: invalid aligned prediction array')
        residuals[name] = values - labels
        errors[name] = squared_errors(residuals[name])
        groups = {}
        for output, columns in [('horizon', ['frame_id']), ('roles', ['player_role']),
                                ('plays', KEYS[:2]), ('games', ['game_id'])]:
            grouped = grouped_errors(truth, errors[name], columns)
            if output == 'horizon':
                grouped['horizon_seconds'] = grouped['frame_id'].astype(np.float64) * 0.1
            if output == 'plays':
                grouped['squared_error_rank'] = grouped['squared_error_sum'].rank(method='first', ascending=False).astype(int)
                grouped['rmse_rank'] = grouped['rmse_yards'].rank(method='first', ascending=False).astype(int)
            groups[output] = grouped
            tables[output].append(grouped.assign(model=name))
        metrics[name] = {'rmse_yards': pooled_rmse(errors[name]),
                         'target_rows': len(truth), 'coordinate_count': 2 * len(truth),
                         'squared_error_sum': float(errors[name].sum()),
                         'worst_tail': worst_tail(errors[name], groups['plays']),
                         'worst_plays_by_squared_error': groups['plays'].sort_values('squared_error_rank').head(10).to_dict('records')}
    pairs, bootstraps = [], []
    best_single = min(names, key=lambda name: metrics[name]['rmse_yards']) if names else None
    for first, second in combinations(names, 2):
        blend = equal_blend(predictions[first], predictions[second])
        blend_errors = squared_errors(blend - labels)
        score = pooled_rmse(blend_errors)
        best_pair = min((first, second), key=lambda name: metrics[name]['rmse_yards'])
        covariance = float(np.mean(residuals[first] * residuals[second]))
        pair = {'model_a': first, 'model_b': second, 'blend_weights': [0.5, 0.5],
                'equal_blend_rmse_yards': score, 'best_constituent': best_pair,
                'improvement_over_best_constituent_yards': metrics[best_pair]['rmse_yards'] - score,
                'best_single_model': best_single,
                'improvement_over_best_single_yards': metrics[best_single]['rmse_yards'] - score,
                'relative_improvement_over_best_constituent': (1 - score / metrics[best_pair]['rmse_yards']) if metrics[best_pair]['rmse_yards'] else None,
                'residual_pearson_xy_flattened': correlation(residuals[first], residuals[second]),
                'residual_pearson_x': correlation(residuals[first][:, 0], residuals[second][:, 0]),
                'residual_pearson_y': correlation(residuals[first][:, 1], residuals[second][:, 1]),
                'row_squared_error_pearson': correlation(errors[first], errors[second]),
                'residual_cross_product_mean_per_coordinate': covariance,
                'fraction_rows_a_better': float(np.mean(errors[first] < errors[second])),
                'fraction_rows_b_better': float(np.mean(errors[second] < errors[first])),
                'fraction_rows_tied': float(np.mean(errors[second] == errors[first]))}
        pairs.append(pair)
        for label, first_error, second_error, baseline in [
            ('model_a_over_model_b', errors[first], errors[second], second),
            ('equal_blend_over_best_constituent', blend_errors, errors[best_pair], best_pair),
            ('equal_blend_over_best_single', blend_errors, errors[best_single], best_single),
        ]:
            bootstraps.append({'model_a': first, 'model_b': second, 'comparison': label, 'baseline': baseline,
                               **paired_game_bootstrap(first_error, second_error, truth['game_id'].to_numpy())})
    tables = {name: pd.concat(items, ignore_index=True) if items else pd.DataFrame() for name, items in tables.items()}
    return {'models': metrics, 'pairs': pairs, 'paired_bootstrap': bootstraps,
            'best_single_model': best_single}, tables


def discover_runs(root):
    """Include all actual child directories plus every explicitly planned job."""
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError(f'Run root absent: {root}')
    directory = root / 'runs' if (root / 'runs').is_dir() else root
    plan_path = root / 'plan.json'
    if not plan_path.is_file() and root.name == 'runs':
        plan_path = root.parent / 'plan.json'
    planned, plan, plan_hash = [], None, None
    if plan_path.is_file():
        payload = snapshot_files(plan_path.parent, [plan_path.name])[plan_path.name]
        plan, plan_hash = json_bytes(payload), digest(payload)
        if not isinstance(plan, dict) or not isinstance(plan.get('jobs'), list):
            raise ValueError(f'{plan_path}: plan requires a jobs list')
        for job in plan['jobs']:
            name = job.get('name') if isinstance(job, dict) else None
            if (not isinstance(name, str) or not name or name in ('.', '..')
                    or '/' in name or '\\' in name or name in planned):
                raise ValueError(f'{plan_path}: duplicate or invalid job name {name!r}')
            planned.append(name)
    actual = sorted(path.name for path in directory.iterdir() if path.is_dir())
    names = sorted(set(planned) | set(actual))
    metadata = {'root': str(root), 'run_directory': str(directory),
                'planned_runs': planned, 'discovered_runs': actual, 'expected_runs': names,
                'plan_path': str(plan_path) if plan is not None else None,
                'plan_sha256': plan_hash, 'plan': plan}
    return {name: directory / name for name in names}, metadata


def analyze(root, allow_running=False, reference_roots=(), cache_override=None):
    loaded, skipped, candidates, roots = {}, [], {}, []
    for role, source in [('primary', root), *[('reference', path) for path in reference_roots]]:
        paths, metadata = discover_runs(source)
        metadata['role'] = role
        roots.append(metadata)
        if not paths:
            skipped.append({'root': metadata['root'], 'reason': 'No run directories or planned jobs found'})
        for name, path in paths.items():
            canonical = path.resolve()
            origin = {'role': role, 'root': metadata['root']}
            if name in candidates:
                if candidates[name]['canonical'] != canonical:
                    raise ValueError(f'Duplicate run name {name!r} points to different directories: '
                                     f'{candidates[name]["canonical"]} and {canonical}')
                if origin not in candidates[name]['origins']:
                    candidates[name]['origins'].append(origin)
                candidates[name]['primary'] |= role == 'primary'
            else:
                candidates[name] = {'path': path, 'canonical': canonical, 'origins': [origin],
                                    'primary': role == 'primary'}
    for name, candidate in sorted(candidates.items()):
        # Reference roots supply completed baselines, even if --allow-running
        # permits interim primary jobs. A repeated canonical path is read once.
        run, reason = load_run(candidate['path'], allow_running and candidate['primary'])
        if run is None:
            reason.update(run_directory=str(candidate['canonical']), source_roots=candidate['origins'])
            skipped.append(reason)
        else:
            run['metadata']['source_roots'] = candidate['origins']
            loaded[name] = run
    summary = {'created_at_utc': datetime.now(timezone.utc).isoformat(), 'root': str(Path(root).resolve()),
               'roots': roots, 'expected_runs': sorted(candidates),
               'expected_run_count': len(candidates), 'included_run_count': len(loaded),
               'analysis_script_sha256': digest(Path(__file__).read_bytes()), 'allow_running': allow_running,
               'skipped_runs': skipped,
               'metric': 'Pooled original-coordinate RMSE in yards: sqrt(total x/y squared error / (2 * target rows))',
               'bootstrap': {'cluster': 'game_id', 'resamples': RESAMPLES, 'seed': BOOTSTRAP_SEED,
                             'interval': 'paired percentile 95%; positive means improvement; unadjusted pairwise intervals'},
               'limitations': ['Each run has a recorded training seed and validation-selected checkpoint; validation is not an independent test set.',
                              'Game bootstrap is conditional on selected checkpoints and does not estimate training-seed uncertainty.',
                              'Fixed 0.5/0.5 blends are diagnostics only; no ensemble weights are fitted or tuned.',
                              'Different capacities and reconstruction choices are retained in full numeric conditions.',
                              'Source precomputed statistics have unknown fitting provenance.'],
               'inference_latency_and_peak_memory': {'state': 'not_measured', 'reason': 'Separate parent-scheduled inference benchmark required.'}}
    if not loaded:
        summary.update(analysis_state='unavailable', models={}, pairs=[], paired_bootstrap=[])
        return summary, {}
    cache_paths = []
    for run in loaded.values():
        path = Path(run['metadata']['conditions']['arguments']['cache'])
        cache_paths.append((path if path.is_absolute() else PROJECT / path) / 'data.pkl')
    # Frozen remote conditions retain their original absolute paths. An
    # explicit replica still needs matching bytes, raw labels and split.
    actual_cache = (Path(cache_override) / 'data.pkl' if cache_override is not None
                    else cache_paths[0])
    truth, provenance = load_truth(actual_cache)
    summary['cache_location'] = {
        'override_directory': str(Path(cache_override).resolve()) if cache_override is not None else None,
        'recorded_paths': sorted(set(map(str, cache_paths))),
        'actual_path': str(actual_cache.resolve()),
        'identity_rule': 'SHA256, complete raw labels and split must match every immutable run',
    }
    predictions = {}
    for name, run in loaded.items():
        conditions = run['metadata']['conditions']
        if conditions['cache_sha256'] != provenance['cache_sha256']:
            raise ValueError(f'{name}: cache provenance differs from common role/validation cache')
        if run['metadata']['split_fingerprints'] != provenance['split_fingerprints']:
            raise ValueError(f'{name}: training/validation split mismatch against common cache')
        if conditions['smoke_only'] or conditions['arguments'].get('limit_train_plays') or conditions['arguments'].get('limit_val_plays'):
            raise ValueError(f'{name}: smoke/subset run cannot enter full validation comparison')
        if conditions['validation_target_rows'] != len(truth):
            raise ValueError(f'{name}: declared validation row count mismatch')
        predictions[name], _, delta = align_predictions(truth, run['frame'], name)
        run['metadata']['maximum_target_storage_difference_yards'] = delta
    comparison, tables = compare_arrays(truth, predictions)
    for name, metrics in comparison['models'].items():
        metadata = loaded[name]['metadata']
        if abs(metrics['rmse_yards'] - metadata['recorded_rmse_yards']) > LABEL_TOLERANCE:
            raise ValueError(f'{name}: raw rescoring disagrees with checkpoint metric; possible mixed best artifacts')
        metrics.update(metadata)
    summary.update(comparison)
    summary['training_seeds'] = {name: run['metadata']['conditions']['arguments']['seed'] for name, run in loaded.items()}
    summary.update(provenance=provenance, validation_rows=len(truth), validation_games=int(truth['game_id'].nunique()),
                   validation_plays=len(truth[KEYS[:2]].drop_duplicates()), validation_weeks=sorted(truth['week'].unique().tolist()),
                   analysis_state='complete' if not skipped and all(r['metadata']['analysis_state'] == 'complete' for r in loaded.values()) else 'interim')
    return summary, tables


def write_outputs(output, summary, tables):
    output.mkdir(parents=True, exist_ok=True)
    models = [{key: value for key, value in metrics.items() if key in (
        'run', 'model_name', 'loss_name', 'loss_description', 'loss_label_source', 'seed',
        'analysis_state', 'rmse_yards', 'target_rows', 'coordinate_count', 'parameter_count',
        'selected_pass', 'completed_passes', 'requested_passes', 'model_kind', 'training_elapsed_seconds')}
        for metrics in summary['models'].values()]
    # Always replace the four breakdown files, even on an unavailable snapshot,
    # so an earlier successful analysis cannot leave stale CSVs beside this JSON.
    breakdowns = {name: tables.get(name, pd.DataFrame(columns=['model']))
                  for name in ('horizon', 'roles', 'plays', 'games')}
    tables = {**breakdowns, 'models': pd.DataFrame(models), 'pairs': pd.DataFrame(summary['pairs']),
              'bootstrap': pd.DataFrame(summary['paired_bootstrap'])}
    hashes = {}
    for name, table in tables.items():
        path = output / f'{name}.csv'
        temporary = path.with_suffix('.csv.partial')
        table.to_csv(temporary, index=False, float_format='%.17g')
        temporary.replace(path)
        hashes[path.name] = digest(path.read_bytes())
    summary['output_csv_sha256'] = hashes
    temporary = output / 'comparison.json.partial'
    temporary.write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    temporary.replace(output / 'comparison.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='Round directory containing runs/, or runs/ itself')
    parser.add_argument('--reference-root', type=Path, action='append', default=[],
                        help='Additional round/runs directory of completed baselines; may be repeated')
    parser.add_argument('--output', type=Path, default=Path('research/leading_methods/comparison'))
    parser.add_argument('--allow-running', action='store_true', help='Include coherent snapshots of published best artifacts, labelled interim')
    parser.add_argument('--cache', type=Path, help='Explicit checksum-identical cache replica for moved remote artifacts; conditions stay unchanged')
    args = parser.parse_args()
    if not args.root.is_dir():
        raise ValueError(f'Run root absent: {args.root}')
    if not args.output.resolve().is_relative_to(PROJECT):
        raise ValueError('Analysis output must remain inside the project workspace')
    summary, tables = analyze(args.root, args.allow_running, args.reference_root, args.cache)
    write_outputs(args.output, summary, tables)
    print(json.dumps({'analysis_state': summary['analysis_state'], 'output': str(args.output),
                      'models': {name: {'rmse_yards': row['rmse_yards'], 'state': row['analysis_state']}
                                 for name, row in summary['models'].items()}, 'skipped': summary['skipped_runs']}, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
