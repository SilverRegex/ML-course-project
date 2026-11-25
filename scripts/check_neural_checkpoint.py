"""Verify a trusted local neural checkpoint against its saved validation rows.

Example: python -B scripts/check_neural_checkpoint.py --run out/neural/smoke_gru
Only the JSON evidence file is written; checkpoint, cache and predictions are read-only.
"""

import argparse
from datetime import datetime, timezone
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import pickle
import sys
import time

sys.dont_write_bytecode = True
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import nfl_data
import nfl_sequence
from nfl_sequence import PlayDataset, sha256, validation_rows


KEYS = ['game_id', 'play_id', 'nfl_id', 'frame_id']
TARGETS = ['x', 'y']
PREDICTIONS = ['pred_x', 'pred_y']
METRIC_TOLERANCE = 1e-5


def make_model(arguments):
    """Use the stored model selection and any stored constructor dimensions."""
    kind = arguments['model']
    if kind == 'champion':
        from nfl_champion import ChampionModel
        constructor = ChampionModel
    elif kind in ('gru', 'gru_individual'):
        from nfl_gru import GRUInteractionModel
        constructor = GRUInteractionModel
    else:
        raise ValueError(f'Unsupported checkpoint model: {kind!r}')
    parameters = inspect.signature(constructor).parameters
    options = {key: arguments[key] for key in parameters if key in arguments}
    if kind != 'champion':
        options['interaction'] = kind == 'gru'
    return constructor(**options), options


def play_keys(values, name):
    if not isinstance(values, list) or not values:
        raise ValueError(f'{name} must contain play keys')
    if any(not isinstance(key, list) or len(key) != 2 or
           any(type(value) is not int for value in key) for key in values):
        raise ValueError(f'{name} keys must be integer [game_id, play_id] pairs')
    keys = [tuple(key) for key in values]
    if len(set(keys)) != len(keys):
        raise ValueError(f'Duplicate {name} play keys')
    return keys


def predict(model, plays, device, batch_size, label):
    dataset = PlayDataset(plays, train=False, horizon=model.horizon)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=0, drop_last=False)
    predictions = []
    last_progress = time.monotonic()
    with torch.inference_mode():
        for batch_number, batch in enumerate(loader, 1):
            expected = torch.arange(len(predictions), len(predictions) + len(batch['index']))
            if not torch.equal(batch['index'], expected):
                raise ValueError('Validation loader changed play order')
            data = {key: value.to(device) for key, value in batch.items()}
            mean = model(data)['mean'].float()
            if mean.shape != data['target'].shape or not torch.isfinite(mean).all().item():
                raise ValueError('Invalid prediction shape or nonfinite model output')
            predictions.extend(mean.cpu().numpy())
            if time.monotonic() - last_progress >= 30:
                print(json.dumps({'event': label, 'batches': batch_number,
                                  'total_batches': len(loader),
                                  'plays': len(predictions), 'total_plays': len(plays)}), flush=True)
                last_progress = time.monotonic()
    return validation_rows(plays, predictions)


def check_rows(frame, name):
    missing = set(KEYS + TARGETS + PREDICTIONS) - set(frame.columns)
    if missing or frame.empty:
        raise ValueError(f'{name} is empty or missing columns: {sorted(missing)}')
    if frame[KEYS].isna().any().any() or frame.duplicated(KEYS).any():
        raise ValueError(f'{name} has missing or duplicate keys')
    if any(not pd.api.types.is_integer_dtype(frame[key].dtype) for key in KEYS):
        raise ValueError(f'{name} keys must have integer types')
    if not np.isfinite(frame[TARGETS + PREDICTIONS].to_numpy(dtype=np.float64)).all():
        raise ValueError(f'{name} has nonfinite coordinates')


def compare_rows(actual, saved, tolerance, label):
    check_rows(actual, label)
    check_rows(saved, f'{label} reference')
    if not np.array_equal(actual[KEYS].to_numpy(), saved[KEYS].to_numpy()):
        raise ValueError(f'{label}: exact validation keys/order differ')
    if not np.array_equal(actual[TARGETS].to_numpy(), saved[TARGETS].to_numpy()):
        raise ValueError(f'{label}: exact validation targets differ')
    coordinates = actual[PREDICTIONS].to_numpy(dtype=np.float64)
    reference = saved[PREDICTIONS].to_numpy(dtype=np.float64)
    difference = float(np.max(np.abs(coordinates - reference)))
    return {'rows': len(actual), 'exact_keys': True, 'exact_targets': True,
            'finite': True, 'max_coordinate_difference_yards': difference,
            'coordinate_tolerance_yards': tolerance,
            'allclose': bool(np.allclose(coordinates, reference, atol=tolerance, rtol=0))}


def rmse(frame):
    errors = (frame[PREDICTIONS].to_numpy(dtype=np.float64) -
              frame[TARGETS].to_numpy(dtype=np.float64))
    return float(np.sqrt(np.square(errors).mean()))


def verify(args, evidence):
    run = args.run.resolve()
    paths = {'checkpoint': run / 'best.pt', 'split': run / 'split.json',
             'saved_predictions': run / 'validation_predictions.parquet'}
    device = torch.device(args.device)
    if device.type not in ('cpu', 'cuda'):
        raise ValueError('Verification supports CPU or CUDA devices')
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('Requested CUDA device is unavailable')
    torch.set_num_threads(4)
    torch.set_num_interop_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    evidence.update(device=str(device), threads=torch.get_num_threads(),
                    interop_threads=torch.get_num_interop_threads(),
                    gpu_name=torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU',
                    torch_cuda=torch.version.cuda, python=sys.version,
                    dependencies={name: importlib.metadata.version(name)
                                  for name in ('torch', 'numpy', 'pandas', 'pyarrow')},
                    precision='float32; TF32 disabled', deterministic_algorithms=True)
    evidence['sha256'] = {name: sha256(path) for name, path in paths.items()}
    # These artifacts are locally generated and trusted; no foreign pickle is accepted implicitly.
    checkpoint = torch.load(paths['checkpoint'], weights_only=False, map_location=device)
    arguments = checkpoint['arguments']
    conditions = checkpoint['conditions']
    cache_path = Path(arguments['cache'])
    if not cache_path.is_absolute():
        cache_path = ROOT / cache_path
    cache_path = cache_path.resolve()
    if args.output.resolve() == cache_path:
        raise ValueError('Evidence output must not overwrite the sequence cache')
    paths['cache'] = cache_path
    evidence['sha256']['cache'] = sha256(cache_path)
    if evidence['sha256']['cache'] != conditions['cache_sha256']:
        raise ValueError('Sequence cache hash differs from checkpoint training conditions')
    evidence.update(arguments=arguments, checkpoint_epoch=checkpoint['epoch'],
                    checkpoint_rmse_yards=float(checkpoint['rmse_yards']),
                    original_device=arguments['device'], original_gpu_name=conditions['gpu_name'],
                    original_dependencies=conditions['dependencies'], cache=str(cache_path))
    with cache_path.open('rb') as stream:
        cache = pickle.load(stream)
    split = json.loads(paths['split'].read_text())
    selected_keys = play_keys(split['validation'], 'validation')
    training_keys = play_keys(split['training'], 'training')
    if {key[0] for key in training_keys} & {key[0] for key in selected_keys}:
        raise ValueError('Training and validation games overlap')
    by_key = {}
    for play in cache['plays']:
        key = tuple(play['key'])
        if key in by_key:
            raise ValueError(f'Duplicate cached play: {key}')
        by_key[key] = play
    missing = set(selected_keys) - by_key.keys()
    if missing:
        raise ValueError(f'Validation keys absent from cache: {sorted(missing)}')
    validation = [by_key[key] for key in selected_keys]
    if any(play['week'] not in arguments['validation_weeks'] for play in validation):
        raise ValueError('Validation split includes a week outside stored arguments')
    if len(validation) != conditions['validation_plays']:
        raise ValueError('Validation play count differs from checkpoint conditions')
    expected_rows = sum(play['future'].shape[0] * play['future'].shape[1] for play in validation)
    if expected_rows != conditions['validation_target_rows']:
        raise ValueError('Validation target count differs from checkpoint conditions')
    model, options = make_model(arguments)
    source_paths = [Path(__file__).resolve(), Path(nfl_sequence.__file__).resolve(),
                    Path(nfl_data.__file__).resolve(), Path(inspect.getfile(type(model))).resolve()]
    source_hashes = {str(path): sha256(path) for path in source_paths}
    evidence.update(model=type(model).__name__, model_options=options,
                    validation_plays=len(validation), rows=expected_rows,
                    validation_keys=[list(key) for key in selected_keys],
                    source_sha256=source_hashes)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    saved = pd.read_parquet(paths['saved_predictions'])
    actual = predict(model, validation, device, args.batch_size, 'full_validation')
    cross_device = device.type != torch.device(arguments['device']).type
    tolerance = 1e-4 if cross_device else 1e-5
    comparison = compare_rows(actual, saved, tolerance, 'checkpoint reload')
    evidence['prediction_comparison'] = comparison
    if not comparison['allclose']:
        raise ValueError(f'Checkpoint coordinates differ by '
                         f'{comparison["max_coordinate_difference_yards"]} yards; limit {tolerance}')
    actual_rmse, saved_rmse = rmse(actual), rmse(saved)
    metric_difference = max(abs(actual_rmse - saved_rmse),
                            abs(actual_rmse - evidence['checkpoint_rmse_yards']),
                            abs(saved_rmse - evidence['checkpoint_rmse_yards']))
    evidence.update(rmse_yards=actual_rmse, saved_predictions_rmse_yards=saved_rmse,
                    max_rmse_difference_yards=metric_difference,
                    metric_tolerance_yards=METRIC_TOLERANCE, finite=True)
    if not np.isfinite(evidence['checkpoint_rmse_yards']) or metric_difference > METRIC_TOLERANCE:
        raise ValueError(f'RMSE disagreement exceeds {METRIC_TOLERANCE}: {metric_difference}')
    subset = validation[:16]
    grouped = predict(model, subset, device, len(subset), 'grouped_subset')
    individual = predict(model, subset, device, 1, 'per_play_subset')
    batch_comparison = compare_rows(individual, grouped, 1e-5, 'per-play versus grouped')
    batch_comparison.update(plays=len(subset), grouped_batch_size=len(subset),
                            per_play_batch_size=1)
    evidence['batch_invariance'] = batch_comparison
    if not batch_comparison['allclose']:
        raise ValueError(f'Per-play versus grouped coordinates differ by '
                         f'{batch_comparison["max_coordinate_difference_yards"]} yards; limit 1e-5')
    # Reject a moving checkpoint, cache or source snapshot instead of certifying mixed versions.
    for name, path in paths.items():
        if sha256(path) != evidence['sha256'][name]:
            raise ValueError(f'Input changed during verification: {path}')
    if any(sha256(path) != digest for path, digest in source_hashes.items()):
        raise ValueError('Executed source changed during verification')
    evidence['status'] = 'passed'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error('--batch-size must be positive')
    args.output = args.output or args.run / 'checkpoint_verification.json'
    if not args.run.is_dir():
        parser.error('--run must be an existing run directory')
    protected = [args.run / name for name in
                 ('best.pt', 'split.json', 'validation_predictions.parquet',
                  'conditions.json', 'result.json', 'status.json', 'epochs.jsonl')]
    if args.output.resolve() in {path.resolve() for path in protected}:
        parser.error('--output must not overwrite a run input or training artifact')
    evidence = {'status': 'failed', 'run': str(args.run.resolve()),
                'batch_size': args.batch_size,
                'checked_at_utc': datetime.now(timezone.utc).isoformat()}
    started = time.monotonic()
    error = None
    try:
        verify(args, evidence)
    except Exception as caught:
        error = caught
        evidence['error'] = f'{type(caught).__name__}: {caught}'
    evidence['elapsed_seconds'] = time.monotonic() - started
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(evidence, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'status': evidence['status'], 'output': str(args.output),
                      'rows': evidence.get('rows'), 'rmse_yards': evidence.get('rmse_yards'),
                      'error': evidence.get('error')}, allow_nan=False), flush=True)
    if error is not None:
        raise SystemExit(f'Checkpoint verification failed: {error}')


if __name__ == '__main__':
    main()
