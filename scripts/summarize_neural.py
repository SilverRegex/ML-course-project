"""Verify completed neural runs and summarize paired validation comparisons.

Example: python scripts/summarize_neural.py --root out/neural/full

Only result.json marks a completed run. Checkpoints and training artifacts are
never modified or copied. All comparisons use identical explicit forecast keys
and a common target array. Positive improvement means lower RMSE than
champion_full. Bootstrap intervals describe validation-game sampling, not
training-seed uncertainty; this validation set also selected checkpoints.
With --include-running, status/conditions snapshots also report unverified best
scores and progress. Running prediction files and checkpoints are never read.
"""

import argparse
import hashlib
import io
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASELINE_PATH = PROJECT_ROOT / 'out/xgb_val_preds.parquet'
KEYS = ['game_id', 'play_id', 'nfl_id', 'frame_id']
TARGETS = ['x', 'y']
PREDICTIONS = ['pred_x', 'pred_y']
RESAMPLES = 2000
SEED = 0
# The runner verifies its normalized-tensor score against original coordinates
# with this same absolute tolerance (float32 scaling/reflection roundoff).
RMSE_ATOL = 2e-6


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    value = json.loads(Path(path).read_text())
    if not isinstance(value, dict):
        raise ValueError(f'{path}: expected a JSON object')
    return value


def hash_mapping(value, label):
    if not isinstance(value, dict) or not value:
        raise ValueError(f'{label}: missing source/data hashes')
    for name, digest in value.items():
        if (
            not isinstance(digest, str) or len(digest) != 64
            or any(character not in '0123456789abcdef' for character in digest)
        ):
            raise ValueError(f'{label}: invalid SHA-256 for {name}')
    return value


def read_predictions(path, prediction_columns=PREDICTIONS):
    columns = KEYS + TARGETS + prediction_columns
    frame = pd.read_parquet(path, columns=columns)
    if frame.empty:
        raise ValueError(f'{path}: empty validation predictions')
    if frame[KEYS].isna().any().any() or frame.duplicated(KEYS).any():
        raise ValueError(f'{path}: null or duplicate validation keys')
    for key in KEYS:
        if not pd.api.types.is_integer_dtype(frame[key]) or (frame[key] <= 0).any():
            raise ValueError(f'{path}: {key} keys must be positive integers')
        frame[key] = frame[key].astype(np.int64)
    coordinates = frame[TARGETS + prediction_columns].to_numpy(dtype=np.float64)
    if not np.isfinite(coordinates).all():
        raise ValueError(f'{path}: nonfinite validation targets or predictions')
    return frame.rename(columns=dict(zip(prediction_columns, PREDICTIONS)))


def align_predictions(reference, candidate, label):
    """Outer one-to-one merge: row order never defines validation alignment."""
    aligned = reference[KEYS].merge(
        candidate, on=KEYS, how='outer', validate='one_to_one', indicator=True,
        sort=False,
    )
    unmatched = aligned['_merge'] != 'both'
    if unmatched.any():
        missing = int((aligned['_merge'] == 'left_only').sum())
        extra = int((aligned['_merge'] == 'right_only').sum())
        raise ValueError(
            f'{label}: differing validation keys; missing={missing}, extra={extra}. '
            'Refusing a subset/intersection comparison.'
        )
    # Preserve a deterministic reference order independently of merge behavior.
    return reference[KEYS].merge(
        candidate, on=KEYS, how='left', validate='one_to_one', sort=False,
    )


def require_same_targets(reference, candidate, label):
    expected = reference[TARGETS].to_numpy(dtype=np.float64)
    actual = candidate[TARGETS].to_numpy(dtype=np.float64)
    different = np.any(expected != actual, axis=1)
    if different.any():
        example = reference.loc[different, KEYS].iloc[0].to_dict()
        raise ValueError(
            f'{label}: differing validation targets at {int(different.sum())} keys '
            f'(first: {example}). Refusing comparison.'
        )


def pooled_rmse(predictions, targets):
    # Coordinates are pooled, not Euclidean distances or averaged play RMSEs.
    with np.errstate(over='raise', invalid='raise'):
        return float(np.sqrt(np.square(predictions - targets).mean(dtype=np.float64)))


def verify_rmse(recorded, recomputed, label, atol=RMSE_ATOL):
    if (
        isinstance(recorded, bool) or not isinstance(recorded, (int, float))
        or not np.isfinite(recorded) or recorded < 0
        or not np.isclose(recorded, recomputed, rtol=0, atol=atol)
    ):
        raise ValueError(
            f'{label}: pooled coordinate RMSE mismatch: '
            f'recorded={recorded}, recomputed={recomputed}, atol={atol}'
        )


def load_run(directory, root):
    result_path = directory / 'result.json'
    conditions_path = directory / 'conditions.json'
    predictions_path = directory / 'validation_predictions.parquet'
    for path in (result_path, conditions_path, predictions_path):
        if not path.is_file():
            raise ValueError(f'Completed run is missing required artifact: {path}')
    result, conditions = read_json(result_path), read_json(conditions_path)
    if 'conditions' in result and result['conditions'] != conditions:
        raise ValueError(f'{directory}: result and conditions.json disagree')
    artifacts = {path.name: sha256(path) for path in (
        result_path, conditions_path, predictions_path,
    )}
    if result.get('validation_prediction_sha256') != artifacts[predictions_path.name]:
        raise ValueError(f'{directory}: validation prediction SHA-256 mismatch')
    source_hashes = hash_mapping(conditions.get('source_sha256'), str(conditions_path))
    metadata = conditions.get('cache_metadata', {})
    data_hashes = hash_mapping({
        name: metadata.get(f'{name}_sha256') for name in ('input', 'output')
    }, str(conditions_path))
    cache_hash = hash_mapping({'cache': conditions.get('cache_sha256')}, str(conditions_path))
    frame = read_predictions(predictions_path)
    targets = frame[TARGETS].to_numpy(dtype=np.float64)
    score = pooled_rmse(frame[PREDICTIONS].to_numpy(dtype=np.float64), targets)
    verify_rmse(result.get('best_rmse_yards'), score, str(result_path))
    if conditions.get('validation_target_rows', len(frame)) != len(frame):
        raise ValueError(f'{directory}: validation_target_rows does not match predictions')
    relative = directory.relative_to(root).as_posix()
    name = directory.name if relative == '.' else relative
    record = {
        'name': name, 'directory': str(directory), 'rmse_yards': score,
        'recorded_rmse_yards': result['best_rmse_yards'],
        'saved_target_rmse_yards': score,
        'best_epoch': result.get('best_epoch'), 'epochs': result.get('epochs'),
        'elapsed_seconds': result.get('elapsed_seconds'),
        'conditions': {key: conditions[key] for key in (
            'arguments', 'git_commit', 'dependencies', 'gpu_name', 'precision',
            'deterministic_algorithms', 'training_plays', 'training_target_rows',
            'validation_plays', 'validation_target_rows', 'parameter_count',
        ) if key in conditions},
        'hashes': {
            'artifacts_sha256': artifacts, 'source_sha256': source_hashes,
            'cache_sha256': cache_hash['cache'], 'data_sha256': data_hashes,
            'model_sha256': result.get('model_sha256'),
        },
    }
    return record, frame


def load_baseline(path, reference):
    frame = align_predictions(
        reference, read_predictions(path, ['xgb_x', 'xgb_y']), 'Corrected XGBoost',
    )
    # validation_rows retains original_future from consolidated outputs, so
    # baseline and neural labels must agree exactly after the explicit merge.
    require_same_targets(reference, frame, 'Corrected XGBoost')
    score = pooled_rmse(
        frame[PREDICTIONS].to_numpy(dtype=np.float64),
        frame[TARGETS].to_numpy(dtype=np.float64),
    )
    hashes = {'validation_predictions_sha256': sha256(path)}
    conditions, reported = {}, None
    metadata_path = path.with_name('baseline_xgb.json')
    if metadata_path.is_file():
        metadata = read_json(metadata_path)
        reported = metadata.get('rmse_xgb')
        verify_rmse(reported, score, str(metadata_path), atol=1e-12)
        hashes['result_sha256'] = sha256(metadata_path)
        training = metadata.get('training', {})
        hashes['source_sha256'] = training.get('source_sha256', {})
        hashes['cache_sha256'] = training.get('cache_sha256', {})
        conditions = {key: training[key] for key in (
            'git_commit', 'parameters', 'train_fraction', 'train_weeks',
            'validation_weeks', 'max_rounds', 'early_stopping_rounds',
        ) if key in training}
    record = {
        'name': 'corrected_xgb', 'path': str(path), 'rmse_yards': score,
        'recorded_rmse_yards': reported, 'target_check': 'Exact equality after key merge',
        'conditions': conditions, 'hashes': hashes,
    }
    return record, frame


def bootstrap_comparisons(squared_errors, games, reference_name):
    """Resample whole games in pairs, retaining their original row weights."""
    game_ids, inverse = np.unique(games, return_inverse=True)
    coordinate_counts = 2.0 * np.bincount(inverse, minlength=len(game_ids))
    rng = np.random.default_rng(SEED)
    samples = rng.integers(0, len(game_ids), size=(RESAMPLES, len(game_ids)))
    denominators = coordinate_counts[samples].sum(axis=1)
    scores, sampled_scores = {}, {}
    for name, row_squared_error in squared_errors.items():
        game_error = np.bincount(
            inverse, weights=row_squared_error, minlength=len(game_ids),
        )
        scores[name] = float(np.sqrt(game_error.sum() / coordinate_counts.sum()))
        sampled_scores[name] = np.sqrt(game_error[samples].sum(axis=1) / denominators)
    comparisons = {}
    for name in squared_errors:
        improvement = sampled_scores[reference_name] - sampled_scores[name]
        interval = np.quantile(improvement, [0.025, 0.975], method='linear')
        comparisons[name] = {
            'improvement_yards': scores[reference_name] - scores[name],
            'ci95_yards': interval.tolist(),
        }
    return comparisons


def array_sha256(array, dtype):
    """Canonical little-endian bytes; column order is specified in metrics.json."""
    return hashlib.sha256(np.asarray(array, dtype=dtype).tobytes(order='C')).hexdigest()


def atomic_text(path, content):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode='w', encoding='utf-8', dir=path.parent, prefix=f'.{path.name}.',
            suffix='.partial', delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(content)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def running_progress(directory, root):
    """Read small atomic JSON snapshots independently of changing checkpoints."""
    snapshots, hashes = {}, {}
    for name in ('conditions.json', 'status.json'):
        path = directory / name
        if path.is_file():
            content = path.read_bytes()
            value = json.loads(content)
            if not isinstance(value, dict):
                raise ValueError(f'{path}: expected a JSON object')
            snapshots[name] = value
            hashes[name] = hashlib.sha256(content).hexdigest()
    conditions = snapshots.get('conditions.json', {})
    status = snapshots.get('status.json', {})
    arguments = conditions.get('arguments', {})
    relative = directory.relative_to(root).as_posix()
    return {
        'name': directory.name if relative == '.' else relative,
        'directory': str(directory),
        'state': ('awaiting_result' if status.get('state') == 'complete'
                  else status.get('state', 'initializing')),
        'completed_result_verified': False,
        'epoch': status.get('epoch'), 'epochs': arguments.get('epochs'),
        'best_epoch': status.get('best_epoch'),
        'reported_best_rmse_yards': status.get('best_rmse_yards'),
        'elapsed_seconds': status.get('elapsed_seconds'),
        'estimated_remaining_seconds': status.get('estimated_remaining_seconds'),
        'arguments': arguments,
        'hashes': {'snapshot_sha256': hashes,
                   'source_sha256': conditions.get('source_sha256', {}),
                   'cache_sha256': conditions.get('cache_sha256'),
                   'data_sha256': {key: value for key, value in
                                   conditions.get('cache_metadata', {}).items()
                                   if key.endswith('_sha256')}},
    }


def write_summary(output, metrics, csv_rows):
    # Validate and serialize everything before creating/replacing summary files.
    json_text = json.dumps(metrics, indent=2, allow_nan=False) + '\n'
    csv_stream = io.StringIO()
    columns = [
        'run', 'state', 'model', 'seed', 'loss', 'epoch', 'epochs', 'best_epoch',
        'elapsed_seconds', 'estimated_remaining_seconds',
        'validation_rows', 'validation_games', 'rmse_yards',
        'recorded_rmse_yards', 'reported_best_rmse_yards',
        'improvement_vs_champion_full_yards',
        'improvement_ci95_low_yards', 'improvement_ci95_high_yards',
    ]
    pd.DataFrame(csv_rows, columns=columns).to_csv(
        csv_stream, index=False, float_format='%.12g',
    )
    output.mkdir(parents=True, exist_ok=True)
    atomic_text(output / 'metrics.json', json_text)
    atomic_text(output / 'comparison.csv', csv_stream.getvalue())
    print(f'Wrote {output / "metrics.json"} and {output / "comparison.csv"}', flush=True)


def summarize(root, output, baseline_path=BASELINE_PATH, include_running=False):
    root, output, baseline_path = Path(root).resolve(), Path(output).resolve(), Path(baseline_path).resolve()
    if not root.is_dir():
        raise ValueError(f'Run root is not a directory: {root}')
    directories = sorted(path.parent for path in root.rglob('result.json'))
    if not directories and not include_running:
        raise ValueError(f'No completed runs (result.json) under {root}')
    condition_paths = sorted(root.rglob('conditions.json'))
    status_paths = sorted(root.rglob('status.json')) if include_running else []
    protected_directories = set(directories) | {
        path.parent for path in condition_paths + status_paths
    }
    if output == root:
        raise ValueError(f'Output must not overwrite the run root: {output}')
    for directory in protected_directories:
        if output == root or output == directory or directory in output.parents:
            raise ValueError(f'Output must not overwrite a run directory: {output}')
    for name in ('metrics.json', 'comparison.csv'):
        if (output / name).is_symlink():
            raise ValueError(f'Refusing symlink output: {output / name}')

    loaded = [load_run(directory, root) for directory in directories]
    references = [index for index, directory in enumerate(directories) if directory.name == 'champion_full']
    if len(references) > 1 or (not references and not include_running):
        raise ValueError('Exactly one completed champion_full run is required under --root')
    progress = [
        running_progress(directory, root)
        for directory in sorted(protected_directories - set(directories))
    ] if include_running else []
    progress_rows = [{
        'run': record['name'], 'state': record['state'],
        'model': record['arguments'].get('model'),
        'seed': record['arguments'].get('seed'),
        'loss': record['arguments'].get('loss'),
        **{key: record[key] for key in (
            'epoch', 'epochs', 'best_epoch', 'reported_best_rmse_yards',
            'elapsed_seconds', 'estimated_remaining_seconds',
        )},
    } for record in progress]
    # A progress-only snapshot is useful before the first epoch/run finishes.
    if not loaded:
        metrics = {
            'schema_version': 1, 'root': str(root),
            'summary_source_sha256': sha256(Path(__file__)),
            'runs': [], 'running_runs': progress,
            'validation': None,
            'bootstrap': {'performed': False, 'reason': 'No completed champion_full'},
            'corrected_xgb': {'included': False, 'path': str(baseline_path),
                              'reason': 'No completed validation predictions to align'},
            'progress_note': 'Reported running scores are unverified status snapshots; excluded from comparisons.',
        }
        write_summary(output, metrics, progress_rows)
        return metrics
    reference_record, reference = loaded[references[0] if references else 0]
    champion_name = reference_record['name'] if references else None
    reference = reference.sort_values(KEYS).reset_index(drop=True)
    records, frames = [], {}
    for record, frame in loaded:
        aligned = align_predictions(reference, frame, record['name'])
        require_same_targets(reference, aligned, record['name'])
        records.append(record)
        frames[record['name']] = aligned
        print(f"Verified {record['name']}: {len(aligned)} rows, RMSE {record['rmse_yards']:.8f} yards", flush=True)

    baseline = None
    common_targets = reference[TARGETS].to_numpy(dtype=np.float64)
    if baseline_path.is_file():
        if 'corrected_xgb' in frames:
            raise ValueError('Run name corrected_xgb is reserved for the saved baseline')
        baseline, baseline_frame = load_baseline(baseline_path, reference)
        frames[baseline['name']] = baseline_frame
    all_records = records + ([baseline] if baseline is not None else [])
    squared_errors = {}
    for record in all_records:
        predictions = frames[record['name']][PREDICTIONS].to_numpy(dtype=np.float64)
        with np.errstate(over='raise', invalid='raise'):
            squared_errors[record['name']] = np.square(predictions - common_targets).sum(axis=1)
        record['rmse_yards'] = pooled_rmse(predictions, common_targets)

    games = reference['game_id'].to_numpy(dtype=np.int64)
    comparisons = (
        bootstrap_comparisons(squared_errors, games, champion_name)
        if champion_name is not None else {}
    )
    csv_rows = []
    for record in all_records:
        comparison = comparisons.get(record['name'])
        record['vs_champion_full'] = comparison
        arguments = record['conditions'].get('arguments', {})
        csv_rows.append({
            'run': record['name'], 'state': 'complete',
            'model': arguments.get('model', 'xgb'),
            'seed': arguments.get('seed', record['conditions'].get('parameters', {}).get('seed')),
            'loss': arguments.get('loss'), 'epochs': record.get('epochs'),
            'best_epoch': record.get('best_epoch'),
            'elapsed_seconds': record.get('elapsed_seconds'),
            'validation_rows': len(reference), 'validation_games': int(len(np.unique(games))),
            'rmse_yards': record['rmse_yards'],
            'recorded_rmse_yards': record.get('recorded_rmse_yards'),
            'improvement_vs_champion_full_yards': comparison['improvement_yards'] if comparison else None,
            'improvement_ci95_low_yards': comparison['ci95_yards'][0] if comparison else None,
            'improvement_ci95_high_yards': comparison['ci95_yards'][1] if comparison else None,
        })
    completed = set(directories)
    incomplete = sorted({
        path.parent.relative_to(root).as_posix()
        for path in condition_paths if path.parent not in completed
    })
    metrics = {
        'schema_version': 1, 'root': str(root),
        'summary_source_sha256': sha256(Path(__file__)),
        'dependencies': {'numpy': np.__version__, 'pandas': pd.__version__},
        'metric': 'sqrt(sum((pred_x-x)^2 + (pred_y-y)^2) / (2*N)), yards',
        'recorded_rmse_absolute_tolerance_yards': RMSE_ATOL,
        'validation': {
            'rows': len(reference), 'games': int(len(np.unique(games))),
            'plays': int(len(reference[KEYS[:2]].drop_duplicates())),
            'key_columns': KEYS, 'target_columns': TARGETS, 'sort_order': KEYS,
            'keys_sha256': array_sha256(reference[KEYS].to_numpy(), '<i8'),
            'targets_sha256': array_sha256(common_targets, '<f8'),
            'hash_encoding': 'C-order little-endian int64 keys / float64 targets',
            'target_source': reference_record['name'],
            'target_check': 'Exact equality after key merge for all neural runs and corrected XGBoost',
        },
        'bootstrap': {
            'performed': champion_name is not None,
            'reference': champion_name, 'cluster': 'game_id',
            'generator': 'numpy.random.default_rng', 'seed': SEED,
            'resamples': RESAMPLES, 'confidence': 0.95,
            'interval': 'paired percentile; numpy quantile method=linear',
            'weighting': 'Resample G whole games with replacement; pool all coordinates',
            'improvement': 'champion_full RMSE minus candidate RMSE; positive is better',
        },
        'limitations': [
            'Validation selected checkpoints; these are not independent test intervals.',
            'Game bootstrap does not measure training-seed variability.',
        ],
        'runs': records,
        'corrected_xgb': baseline if baseline is not None else {
            'included': False, 'path': str(baseline_path), 'reason': 'Prediction file absent',
        },
        'incomplete_runs_ignored': [] if include_running else incomplete,
    }
    if include_running:
        metrics['running_runs'] = progress
        metrics['progress_note'] = 'Reported running scores are unverified status snapshots; excluded from comparisons.'
    write_summary(output, metrics, csv_rows + progress_rows)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='Recursively discover completed runs here')
    parser.add_argument('--output', type=Path, default=Path('research/neural_results'))
    parser.add_argument('--include-running', action='store_true',
                        help='Include status-only progress; running scores never enter verified comparisons')
    args = parser.parse_args()
    summarize(args.root, args.output, include_running=args.include_running)


if __name__ == '__main__':
    main()
