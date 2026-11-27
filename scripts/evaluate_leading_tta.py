"""CPU-only fixed four-reflection evaluation of a completed champion checkpoint.

Complete identity restoration is a mandatory gate before reflected inference.
Only stationary dummy futures supply request shapes during input preparation;
raw future coordinates are read separately for keyed scoring in float64 yards.
"""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

# Process-local restrictions, set before importing numerical libraries.
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '8'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import benchmark_leading as benchmark
from nfl_leading_dataset import LeadingPlayDataset, leading_collate, reference_rows
from nfl_leading_tta import apply_reflection, invert_reflection_mean
from nfl_reference_predict import _load_reference, SOURCE
from nfl_sequence import sha256


KEYS = ['game_id', 'play_id', 'nfl_id', 'frame_id']
REFLECTIONS = [('identity', False, False), ('x', True, False), ('y', False, True), ('both', True, True)]
IDENTITY_RMSE_TOLERANCE = 2e-6
IDENTITY_COORDINATE_TOLERANCE = 1e-3


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix('.partial')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def key_index(frame):
    if frame.empty or not set(KEYS) <= set(frame):
        raise ValueError('Nonempty full raw keys required')
    keys = frame[KEYS].apply(pd.to_numeric, errors='raise')
    values = keys.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all() or (values <= 0).any() or (values != np.floor(values)).any():
        raise ValueError('Keys must be positive non-null integers')
    index = pd.MultiIndex.from_frame(keys.astype(np.int64))
    if index.has_duplicates:
        raise ValueError('Duplicate full raw keys')
    return index


def align_full_keys(frame, expected):
    actual, required = key_index(frame), key_index(expected)
    if len(actual) != len(required) or len(actual.difference(required)) or len(required.difference(actual)):
        raise ValueError('Full raw key coverage differs (missing or extra keys)')
    aligned = frame.copy()
    aligned.index = actual
    return aligned.loc[required].reset_index(drop=True)


def score(frame):
    error = frame[['pred_x', 'pred_y']].to_numpy(dtype=np.float64) - frame[['x', 'y']].to_numpy(dtype=np.float64)
    if not len(error) or not np.isfinite(error).all():
        raise ValueError('Scoring requires finite raw-coordinate predictions/truth')
    return float(np.sqrt(np.square(error).mean()))


def verify_raw_score(frame, raw):
    aligned = align_full_keys(frame, raw)
    if not np.array_equal(aligned[['x', 'y']].to_numpy(), raw[['x', 'y']].to_numpy()):
        raise ValueError('Decoded truth differs from independent raw CSV coordinates')
    if not np.array_equal(aligned['week'].to_numpy(), raw['week'].to_numpy()):
        raise ValueError('Decoded weeks differ from independent raw CSV metadata')
    # Sum each coordinate separately against independently loaded CSV truth.
    dx = aligned['pred_x'].to_numpy(np.float64) - raw['x'].to_numpy(np.float64)
    dy = aligned['pred_y'].to_numpy(np.float64) - raw['y'].to_numpy(np.float64)
    independent = float(np.sqrt((np.dot(dx, dx) + np.dot(dy, dy)) / (2 * len(raw))))
    if abs(independent - score(frame)) > 1e-12:
        raise ValueError('Independent RMSE in yards differs')
    return independent


def identity_gate(identity, saved, raw, recorded_score):
    baseline = verify_raw_score(identity, raw)
    saved_score = verify_raw_score(saved, raw)
    aligned = align_full_keys(saved, identity)
    maximum = float(np.abs(identity[['pred_x', 'pred_y']].to_numpy() - aligned[['pred_x', 'pred_y']].to_numpy()).max())
    if abs(saved_score - recorded_score) > 1e-12:
        raise ValueError('Saved predictions do not reproduce the recorded score')
    if abs(baseline - recorded_score) > IDENTITY_RMSE_TOLERANCE:
        raise ValueError(f'Identity restoration score differs: {baseline} vs {recorded_score}')
    if maximum > IDENTITY_COORDINATE_TOLERANCE:
        raise ValueError(f'Identity coordinate difference exceeds unchanged CPU/CUDA tolerance: {maximum}')
    return {'passed': True, 'identity_rmse_yards': baseline, 'saved_rmse_yards': saved_score,
            'maximum_coordinate_difference_yards': maximum,
            'rmse_tolerance_yards': IDENTITY_RMSE_TOLERANCE,
            'coordinate_tolerance_yards': IDENTITY_COORDINATE_TOLERANCE,
            'input_identity': 'bitwise equal across every allowlisted input, including finite padding',
            'inverse_identity': 'bitwise equal for every observed player prediction'}


def equal_reflection_mean(values):
    if set(values) != {name for name, _, _ in REFLECTIONS}:
        raise ValueError('Exactly identity/x/y/both are required with equal weights')
    arrays = [np.asarray(values[name], dtype=np.float32) for name, _, _ in REFLECTIONS]
    if len({array.shape for array in arrays}) != 1 or not all(np.isfinite(array).all() for array in arrays):
        raise ValueError('Reflections must have identical shapes and finite predictions')
    return np.stack(arrays).mean(axis=0, dtype=np.float32)


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu'], default='cpu')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--threads', type=int, default=8)
    args = parser.parse_args(argv)
    if args.batch_size < 1 or not 1 <= args.threads <= 8:
        raise ValueError('Batch size must be positive and CPU threads must be in 1..8')
    for name in ('run', 'output'):
        path = getattr(args, name).resolve()
        if not path.is_relative_to(ROOT):
            raise ValueError(f'{name} must remain in workspace')
        setattr(args, name, path)
    if not args.output.is_relative_to(ROOT / 'out/neural/cpu_reflection_20261125'):
        raise ValueError('Output must remain in assigned reflection artifact directory')
    return args


class DecodingView(SimpleNamespace):
    """Scoring-only cache view; no real future enters a source dataset."""
    def __len__(self):
        return len(self.frame)


def execute(args, emit):
    import pickle

    started = time.monotonic()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    run = benchmark.validate_run(args.run)
    resolved_sources = benchmark.verify_sources(run)
    source_paths = [Path(__file__), ROOT / 'src/nfl_leading_tta.py', ROOT / 'src/nfl_leading_dataset.py',
                    ROOT / 'scripts/benchmark_leading.py', ROOT / 'src/nfl_reference_predict.py', ROOT / 'src/nfl_sequence.py', SOURCE]
    evaluation_hashes = {str(path.relative_to(ROOT)): sha256(path) for path in source_paths}
    restored_hashes = {name: {'path': str(path.relative_to(ROOT)), 'sha256': sha256(path)} for name, path in resolved_sources.items()}
    if run['arguments']['model'] != 'champion':
        raise ValueError('This evaluator restores the pinned champion only')
    cache_dir = Path(run['arguments']['cache']).resolve()
    if not cache_dir.is_relative_to(ROOT):
        raise ValueError('Cache must remain in workspace')
    manifest = json.loads((cache_dir / 'manifest.json').read_text())
    if sha256(cache_dir / 'data.pkl') != manifest['cache_sha256'] or manifest['cache_sha256'] != run['conditions']['cache_sha256']:
        raise ValueError('Data cache checksum mismatch')
    with (cache_dir / 'data.pkl').open('rb') as stream:
        cache = pickle.load(stream)  # Verified local cache only.
    reference, config = _load_reference(SOURCE)
    if run['conditions'].get('normalization') is not None:
        raise ValueError('Train-only normalization checkpoints require matching preprocessing; this legacy TTA evaluator cannot evaluate them')
    # Match the trainer's serialization: literal fold_seeds is a tuple, JSON
    # stores it as a list. Compare every field after the same normalization.
    if (json.loads(json.dumps(dict(config))) != run['conditions']['cache_manifest']['source_configuration']
            or manifest['source_configuration'] != cache['source_configuration']):
        raise ValueError('Source configuration differs from checkpoint cache configuration')
    validation = cache['validation']
    expected = {(str(row['game_id']), str(row['play_id'])) for row in run['split']['validation']}
    actual = set(validation[['game_id', 'play_id']].astype(str).itertuples(index=False, name=None))
    if actual != expected or len(validation) != len(expected) or len(expected) != 1559 or not validation['week'].isin([17, 18]).all():
        raise ValueError('Checkpoint and full 1,559-play weeks17-18 validation split differ')
    if any(not 1 <= row['week'] <= 16 for row in run['split']['training']):
        raise ValueError('Training split must contain weeks1-16 only')
    raw_parts, raw_hashes = [], {}
    for week in (17, 18):
        name = f'data/raw/train/output_2023_w{week:02d}.csv'
        recorded_hash = next(item['sha256'] for item in manifest['dataset_files'] if item['path'] == name)
        if sha256(ROOT / name) != recorded_hash:
            raise ValueError(f'Raw validation CSV checksum mismatch: {name}')
        rows = pd.read_csv(ROOT / name, dtype={name: str for name in KEYS[:3]})
        rows = rows.loc[[(g, p) in expected for g, p in rows[['game_id', 'play_id']].itertuples(index=False, name=None)]].copy()
        rows['week'] = week
        raw_parts.append(rows)
        raw_hashes[name] = recorded_hash
    raw = pd.concat(raw_parts, ignore_index=True)
    key_index(raw)
    if len(raw) != 62758 or len(raw) != run['conditions']['validation_target_rows']:
        raise ValueError('Independent raw validation must contain all 62,758 targets')
    saved_path = args.run / 'validation_predictions.parquet'
    if sha256(saved_path) != run['result']['prediction_sha256']:
        raise ValueError('Saved validation predictions checksum mismatch')
    saved = pd.read_parquet(saved_path)
    stationary = benchmark.stationary_data(validation, cache['data'])
    inputs = LeadingPlayDataset(reference, config, validation, stationary)
    recorded_adapter = benchmark.load_recorded_adapter(run)
    recorded = recorded_adapter.LeadingPlayDataset(reference, config, validation, stationary)
    samples = []
    preparation_start, last_report = time.monotonic(), time.monotonic()
    for index in range(len(inputs)):
        current, original = benchmark.inference_inputs(inputs[index]), benchmark.inference_inputs(recorded[index])
        for name, value in original.items():
            if not torch.equal(current[name], value):
                raise ValueError(f'Adapter input changed at play {index}: {name}')
        samples.append(current)
        if time.monotonic() - last_report >= 30:
            emit('preparation', plays=index + 1, total_plays=len(inputs), elapsed_seconds=time.monotonic() - started)
            last_report = time.monotonic()
    emit('preparation_complete', plays=len(samples), raw_target_rows=len(raw),
         preparation_seconds=time.monotonic() - preparation_start)
    truth = DecodingView(frame=inputs.frame, data=cache['data'], target_mean=inputs.target_mean,
                         target_std=inputs.target_std)
    checkpoint = torch.load(args.run / 'best.pt', map_location='cpu', weights_only=True)
    benchmark.validate_checkpoint(checkpoint, run)
    factory = benchmark.load_recorded_factory(run)
    model = factory(checkpoint['model'], hidden_dim=checkpoint['hidden_dim'], **checkpoint['controls'])
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    model.float().cpu().eval()
    metadata = {'ext_feat_names': config.ext_feat_names,
                'feature_mean': reference['feature_mean'], 'feature_std': reference['feature_std'],
                'target_mean': reference['target_mean'], 'target_std': reference['target_std']}
    loader = DataLoader(samples, batch_size=args.batch_size, shuffle=False, num_workers=0,
                        collate_fn=leading_collate)
    values, scores, timings, forward_timings = {}, {}, {}, {}
    gate = None
    for name, flip_x, flip_y in REFLECTIONS:
        if name != 'identity' and (gate is None or not gate['passed']):
            raise ValueError('Complete identity restoration must pass before reflected inference')
        phase_start, last_report, forward_seconds = time.monotonic(), time.monotonic(), 0.0
        predictions = []
        emit('inference_start', reflection=name, batches=0, total_batches=len(loader))
        with torch.inference_mode():
            for batch_index, batch in enumerate(loader, 1):
                reflected = apply_reflection(batch, metadata, flip_x, flip_y)
                if name == 'identity':
                    for field in benchmark.MODEL_INPUTS:
                        if not torch.equal(reflected[field], batch[field]):
                            raise ValueError(f'Identity input is not bitwise equal: {field}')
                forward_start = time.monotonic()
                prediction = model(reflected)['mean']
                forward_seconds += time.monotonic() - forward_start
                if prediction.dtype != torch.float32 or prediction.shape != (len(batch['dynamic']), 22, 48, 2) or not torch.isfinite(prediction).all():
                    raise ValueError('Predictions must be finite FP32 [B,22,48,2]')
                restored = invert_reflection_mean(prediction, reflected['target_mean'], reflected['target_std'],
                                                 flip_x, flip_y, player_mask=reflected['player_mask'])
                if name == 'identity' and not torch.equal(restored[batch['player_mask']], prediction[batch['player_mask']]):
                    raise ValueError('Identity inverse is not bitwise equal on observed players')
                predictions.extend(restored.numpy())
                elapsed = time.monotonic() - phase_start
                if time.monotonic() - last_report >= 30 or batch_index == len(loader):
                    emit('inference_progress', reflection=name, batches=batch_index, total_batches=len(loader),
                         plays=len(predictions), total_plays=len(inputs), phase_seconds=elapsed,
                         estimated_remaining_seconds=elapsed / batch_index * (len(loader) - batch_index))
                    last_report = time.monotonic()
        values[name] = predictions
        frame = reference_rows(truth, predictions)
        if name == 'identity':
            gate = identity_gate(frame, saved, raw, run['result']['best_rmse_yards'])
            atomic_json(args.output / 'identity_restoration.json', gate)
            emit('identity_restoration_passed', **gate)
        scores[name] = verify_raw_score(frame, raw)
        frame.to_parquet(args.output / f'{name}_predictions.parquet', index=False)
        timings[name] = time.monotonic() - phase_start
        forward_timings[name] = forward_seconds
        emit('reflection_complete', reflection=name, rmse_yards=scores[name], phase_seconds=timings[name])
    tta = reference_rows(truth, equal_reflection_mean(values))
    tta_score = verify_raw_score(tta, raw)
    tta.to_parquet(args.output / 'tta_predictions.parquet', index=False)
    benchmark.verify_run_unchanged(run)
    if sha256(saved_path) != run['result']['prediction_sha256']:
        raise ValueError('Saved predictions changed during evaluation')
    artifacts = [f'{name}_predictions.parquet' for name, _, _ in REFLECTIONS] + ['tta_predictions.parquet', 'identity_restoration.json']
    changed_sources = {name: sha256(ROOT / name) for name, recorded_hash in evaluation_hashes.items()
                       if sha256(ROOT / name) != recorded_hash}
    result = {'completed_at_utc': datetime.now(timezone.utc).isoformat(), 'state': 'complete',
              'run': str(args.run), 'training_conditions': run['conditions'], 'selected_pass': checkpoint['epoch'],
              'checkpoint_sha256': run['result']['checkpoint_sha256'], 'recorded_prediction_sha256': run['result']['prediction_sha256'],
              'cache_sha256': manifest['cache_sha256'], 'raw_validation_sha256': raw_hashes,
              'restored_sources_sha256': restored_hashes, 'evaluation_sources_sha256': evaluation_hashes,
              'evaluation_source_changes_during_run': changed_sources,
              'evaluation_arguments': {name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()},
              'dependencies': {'torch': torch.__version__, 'numpy': np.__version__, 'pandas': pd.__version__},
              'raw_target_rows': len(tta), 'validation_plays': len(validation),
              'rows_by_week': {str(week): int(count) for week, count in raw.groupby('week').size().items()},
              'plays_by_week': {str(week): int(count) for week, count in validation.groupby('week').size().items()},
              'coverage': 'Exact one-to-one full raw CSV game/play/player/frame keys; no missing, extra or duplicate keys',
              'identity_restoration': gate, 'identity_rmse_yards': scores['identity'], 'tta_rmse_yards': tta_score,
              'improvement_yards': scores['identity'] - tta_score, 'reflection_scores_yards': scores,
              'reflection_weights': {name: 0.25 for name, _, _ in REFLECTIONS},
              'reflection_elapsed_seconds': timings, 'reflection_forward_seconds': forward_timings,
              'elapsed_seconds': time.monotonic() - started, 'cpu_threads': torch.get_num_threads(),
              'cpu_interop_threads': torch.get_num_interop_threads(), 'cuda_visible_devices': os.environ['CUDA_VISIBLE_DEVICES'],
              'precision': 'Model, reflection and equal mean FP32; deterministic math attention; no autocast/TF32; raw decoding/RMSE float64',
              'interpretation': 'Fixed equal four-reflection mean on full already-used temporal validation; not official/private score or independent test',
              'files_sha256': {name: sha256(args.output / name) for name in artifacts}}
    atomic_json(args.output / 'result.json', result)
    emit('complete', **{name: result[name] for name in ('raw_target_rows', 'validation_plays', 'identity_rmse_yards', 'tta_rmse_yards', 'improvement_yards', 'elapsed_seconds')})
    return result


def main(argv=None):
    args = parse_arguments(argv)
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()

    def emit(event, **fields):
        message = {'event': event, 'pid': os.getpid(), 'elapsed_seconds': time.monotonic() - started, **fields}
        atomic_json(args.output / 'status.json', message)
        print(json.dumps(message, allow_nan=False), flush=True)

    emit('started', device=args.device, threads=args.threads)
    try:
        execute(args, emit)
    except Exception as exc:
        emit('failed', error_type=type(exc).__name__, error=str(exc))
        raise


if __name__ == '__main__':
    main()
