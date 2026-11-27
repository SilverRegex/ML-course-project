"""Replay an exported final-pass model on CPU and verify the raw weekly labels.

    python evaluate_discovery_final.py --checkpoint FINAL.pt --run RUN \
      --release CHECKOUT --raw-dir WEEKLY_CSV_DIR --output-dir NEW_DIR

Use --preflight only for a two-pass admission run with explicit play limits.
The output directory is published after both files are complete.
"""
import argparse
import hashlib
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import pickle
import re
import sys
from tempfile import TemporaryDirectory

if __name__ == '__main__':
    sys.dont_write_bytecode = True
    os.environ['CUDA_VISIBLE_DEVICES'] = ''

import numpy as np
import pandas as pd
import torch


KEYS = ['game_id', 'play_id', 'nfl_id', 'frame_id']
RMSE_TOLERANCE_YARDS = 2e-6  # Same absolute CPU/CUDA gate as evaluate_leading_tta.py.
PREDICTIONS = 'final_predictions.parquet'
REPORT = 'final_evaluation.json'


def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def check_run(checkpoint, run, preflight):
    conditions = checkpoint['conditions']
    arguments = conditions['arguments']
    identity = conditions['training_identity']
    budget = arguments['epochs']
    limits = [arguments['limit_train_plays'], arguments['limit_val_plays']]
    if preflight:
        if budget != 2 or not conditions['smoke_only'] or any(type(n) is not int or n < 1 for n in limits):
            raise ValueError('--preflight requires a two-pass admission run with explicit positive play limits')
    elif conditions['smoke_only'] or any(n is not None for n in limits):
        raise ValueError('Subset replay requires an explicit --preflight')
    ignored = {'output', 'resume', 'stop_after_pass', 'progress_seconds'}
    if (identity['arguments'] != {k: v for k, v in arguments.items() if k not in ignored}
            or identity['dependencies'] != conditions['dependencies']
            or identity['cache_sha256'] != conditions['cache_sha256']
            or identity['backend'] != torch.device(arguments['device']).type
            or not arguments.get('normalization') or not conditions.get('normalization')
            or identity.get('normalization_contract_sha256') != conditions['normalization']['contract_sha256']):
        raise ValueError('Inconsistent training or normalization identity')
    expected_kind = 'ema' if budget > arguments['ema_start'] else 'live'
    if (checkpoint.get('selection') != 'fixed_final_pass' or checkpoint['epoch'] != budget
            or checkpoint['model_kind'] != expected_kind
            or any(checkpoint[key] != arguments[key] for key in ('model', 'controls', 'hidden_dim'))):
        raise ValueError('Expected the exported fixed-final-pass model and constructor')
    status = json.loads((run / 'status.json').read_bytes())
    result = json.loads((run / 'result.json').read_bytes())
    epochs = [json.loads(line) for line in (run / 'epochs.jsonl').read_text().splitlines()]
    if ([row['pass'] for row in epochs] != list(range(1, budget + 1)) or budget < 1
            or status['state'] != 'complete' or conditions != json.loads((run / 'conditions.json').read_bytes())
            or result['conditions'] != conditions):
        raise ValueError('Run conditions, pass history or completion disagree with checkpoint')
    score = checkpoint['rmse_yards']
    if (type(score) not in (int, float) or not math.isfinite(score) or score < 0
            or any(row['pass'] != budget or row['total_passes'] != budget or row['evaluated_model'] != expected_kind
                   or row['validation_rmse_yards'] != score for row in (status, epochs[-1]))):
        raise ValueError('Checkpoint and recorded final-pass RMSE or evaluated model disagree')
    return arguments, identity


def release_modules(release, conditions):
    """Verify bytes before importing the trainer, including when running from an ops checkout."""
    sources = conditions['source_sha256']
    identity_sources = conditions['training_identity']['source_sha256']
    required = {'scripts/train_leading.py', 'scripts/fit_leading_normalization.py',
                'src/nfl_leading_dataset.py', 'src/nfl_exploration_common.py', 'src/nfl_training_state.py'}
    if not required <= identity_sources.keys() or any(sources.get(k) != v for k, v in identity_sources.items()):
        raise ValueError('Incomplete or inconsistent training source identity')
    for name, checksum in sources.items():
        path = (release / name).resolve()
        if Path(name).is_absolute() or not path.is_relative_to(release) or file_hash(path) != checksum:
            raise ValueError(f'Frozen release source checksum mismatch: {name}')
        if path.suffix == '.py' and path.parent in (release / 'src', release / 'scripts'):
            loaded = sys.modules.get(path.stem)
            if loaded is not None and Path(loaded.__file__).resolve() != path:
                raise ValueError(f'{name} already imported from another checkout; use a fresh CLI process')
    sys.path[:0] = [str(release / 'scripts'), str(release / 'src')]
    import train_leading as trainer
    import fit_leading_normalization as normalization
    from nfl_training_state import load_training_state
    return trainer, normalization, load_training_state


def validate_exported_weights(checkpoint, run, load_training_state):
    path = run / 'training_state/latest.json'
    pointer = json.loads(path.read_bytes())
    budget = checkpoint['epoch']
    if (pointer['sha256'] != checkpoint['source_training_state_sha256'] or pointer['completed_pass'] != budget
            or pointer['file'] != f'pass_{budget:06d}.pt'):
        raise ValueError('Export and final committed training-state pointer disagree')
    state = load_training_state(path, checkpoint['conditions']['training_identity'])
    expected = state['ema']['state'] if checkpoint['model_kind'] == 'ema' else state['model_state']
    # Module extra state can contain nested tensors and primitive sampler configuration.
    def equal(left, right):
        if isinstance(left, dict) and isinstance(right, dict):
            return left.keys() == right.keys() and all(equal(left[k], right[k]) for k in left)
        if type(left) is not type(right):
            return False
        if isinstance(left, torch.Tensor):
            return left.dtype == right.dtype and torch.equal(left, right)
        if isinstance(left, (list, tuple)):
            return len(left) == len(right) and all(equal(a, b) for a, b in zip(left, right))
        return left == right
    if not equal(checkpoint['state_dict'], expected) or json.loads(path.read_bytes()) != pointer:
        raise ValueError('Exported weights differ from the committed final model')


def load_inputs(cache_dir, conditions, normalization):
    manifest = json.loads((cache_dir / 'manifest.json').read_bytes())
    if manifest != conditions['cache_manifest'] or manifest['cache_sha256'] != conditions['cache_sha256']:
        raise ValueError('Cache manifest differs from the recorded training cache')
    contract = normalization.validate_contract(conditions['normalization'], conditions['cache_sha256'])
    with (cache_dir / 'data.pkl').open('rb') as stream:
        if (hashlib.file_digest(stream, 'sha256').hexdigest() != manifest['cache_sha256']
                or os.fstat(stream.fileno()).st_size != manifest['cache_bytes']):
            raise ValueError('Cache payload checksum or size differs from training')
        stream.seek(0)
        cache = pickle.load(stream)  # Verified, trusted local training cache.
    normalization.verify_cache_binding(contract, cache)
    if (cache['dataset_files'] != manifest['dataset_files'] or cache['source_sha256'] != normalization.SOURCE_SHA256
            or manifest['source_sha256'] != cache['source_sha256']
            or cache['source_configuration'] != manifest['source_configuration']):
        raise ValueError('Cache payload, raw file identities or archived source disagree')
    return cache, contract


def validation_split(run, cache, conditions, preflight):
    recorded = json.loads((run / 'split.json').read_bytes())
    for label, limit_name in [('training', 'limit_train_plays'), ('validation', 'limit_val_plays')]:
        frame = cache[label]
        if len(frame) != conditions['cache_manifest'][f'{label}_plays']:
            raise ValueError(f'Cache {label} count differs from its manifest')
        if preflight:
            limit = conditions['arguments'][limit_name]
            if limit >= len(frame):
                raise ValueError(f'Admission {label} split must be a proper subset')
            frame = frame.head(limit)
        if len(frame) != conditions[f'{label}_plays'] or frame.to_dict('records') != recorded[label]:
            raise ValueError(f'Designated {label} split differs from the recorded run')
    return frame  # The final iteration selects validation in its original loader order.


def read_raw(raw_dir, validation, files, preflight):
    parts, hashes = [], {}
    for week, group in validation.groupby('week'):
        name = f'output_2023_w{int(week):02d}.csv'
        expected = [f for f in files if f['path'] == f'data/raw/train/{name}']
        payload = (raw_dir / name).read_bytes()
        checksum = hashlib.sha256(payload).hexdigest()
        if len(expected) != 1 or expected[0]['sha256'] != checksum or expected[0]['bytes'] != len(payload):
            raise ValueError(f'Raw target CSV checksum or size mismatch: {name}')
        rows = pd.read_csv(io.BytesIO(payload), usecols=KEYS + ['x', 'y'], dtype={k: 'int64' for k in KEYS})
        plays = pd.MultiIndex.from_frame(rows[KEYS[:2]])
        designated = pd.MultiIndex.from_frame(group[KEYS[:2]].astype('int64'))
        if preflight:
            rows = rows.loc[plays.isin(designated)].copy()
        actual = pd.MultiIndex.from_frame(rows[KEYS[:2]].drop_duplicates())
        if set(actual) != set(designated) or designated.has_duplicates:
            raise ValueError(f'Raw validation game/play coverage mismatch in week {week}')
        rows['week'] = int(week)
        parts.append(rows)
        hashes[name] = checksum
    raw = pd.concat(parts, ignore_index=True).sort_values(KEYS).reset_index(drop=True)
    if raw.duplicated(KEYS).any() or not np.isfinite(raw[['x', 'y']]).all().all():
        raise ValueError('Duplicate raw forecast keys or nonfinite raw labels')
    return raw, hashes


def score_raw(frame, raw, trainer_score, recorded_score):
    aligned = frame.copy()
    for key in KEYS:
        if not aligned[key].astype(str).str.fullmatch(r'[1-9][0-9]*').all():
            raise ValueError(f'Invalid prediction key: {key}')
        aligned[key] = aligned[key].astype('int64')
    aligned = aligned.sort_values(KEYS).reset_index(drop=True)
    if not aligned[KEYS].equals(raw[KEYS]) or not np.array_equal(aligned['week'], raw['week']):
        raise ValueError('Prediction player/frame keys or weeks differ from raw requests')
    if not np.array_equal(aligned[['x', 'y']], raw[['x', 'y']]):
        raise ValueError('Decoded labels disagree with original raw CSV coordinates')
    dx = aligned['pred_x'].to_numpy('float64') - raw['x'].to_numpy('float64')
    dy = aligned['pred_y'].to_numpy('float64') - raw['y'].to_numpy('float64')
    score = float(np.sqrt((dx @ dx + dy @ dy) / (2 * len(raw))))
    if not math.isclose(score, trainer_score, rel_tol=0, abs_tol=1e-12):
        raise ValueError('Independent raw score differs from frozen evaluator')
    if not math.isclose(score, recorded_score, rel_tol=0, abs_tol=RMSE_TOLERANCE_YARDS):
        raise ValueError(f'Final-pass RMSE replay differs: CPU {score}, recorded {recorded_score}, '
                         f'absolute tolerance {RMSE_TOLERANCE_YARDS} yards')
    return aligned, score


def publish(output, frame, report):
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix='.final-evaluation-') as directory:
        stage = Path(directory) / 'complete'
        stage.mkdir()
        prediction = stage / PREDICTIONS
        frame.to_parquet(prediction, index=False)
        report['prediction_sha256'] = file_hash(prediction)
        (stage / REPORT).write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + '\n')
        for path in (prediction, stage / REPORT):
            path.chmod(0o444)
            with path.open('rb') as stream:
                os.fsync(stream.fileno())
        if os.path.lexists(output):
            raise FileExistsError(output)
        stage.rename(output)  # A competing published pair is nonempty and cannot be replaced.


def replay(args):
    if os.path.lexists(args.output_dir):
        raise FileExistsError(args.output_dir)
    release = args.release.resolve(strict=True)
    with args.checkpoint.open('rb') as stream:
        checksum = hashlib.file_digest(stream, 'sha256').hexdigest()
        stream.seek(0)
        checkpoint = torch.load(stream, map_location='cpu', weights_only=True)
    arguments, identity = check_run(checkpoint, args.run, args.preflight)
    conditions = checkpoint['conditions']
    trainer, normalization, load_training_state = release_modules(release, conditions)
    validate_exported_weights(checkpoint, args.run, load_training_state)
    # Resolve the normalized workspace-relative source key even if the original run used an absolute CLI path.
    normalized = Path(arguments['normalization'])
    matches = [name for name in identity['source_sha256'] if Path(name).suffix == '.json'
               and (Path(name) == normalized or normalized.is_absolute() and normalized.parts[-len(Path(name).parts):] == Path(name).parts)]
    if len(matches) != 1 or json.loads((release / matches[0]).read_bytes()) != conditions['normalization']:
        raise ValueError('Embedded normalization disagrees with the frozen training sidecar')
    job = trainer.Job(name='identity', model=arguments['model'], optimizer=arguments['optimizer'],
                      loss=arguments['loss'], controls=arguments['controls'], normalization=matches[0])
    if trainer.training_source_hashes(Path(trainer.__file__), workspace=release, jobs=[job]) != identity['source_sha256']:
        raise ValueError('Frozen trainer dependency closure differs from training identity')
    cache_dir = args.cache or release / 'data/cache/leading_reference'
    cache, contract = load_inputs(cache_dir, conditions, normalization)
    validation = validation_split(args.run, cache, conditions, args.preflight)
    raw, raw_hashes = read_raw(args.raw_dir, validation, cache['dataset_files'], args.preflight)
    if len(raw) != conditions['validation_target_rows']:
        raise ValueError('Raw target row count differs from the recorded validation count')
    torch.set_num_threads(args.threads)
    trainer.set_seed(arguments['seed'])
    reference, config = trainer._load_reference(normalization.SOURCE)
    if json.loads(json.dumps(dict(config))) != cache['source_configuration']:
        raise ValueError('Archived reference configuration disagrees with the cache')
    dataset = trainer.LeadingPlayDataset(normalization.apply_normalization(reference, contract), config,
                                       validation, cache['data'])
    loader = trainer.DataLoader(dataset, batch_size=arguments['batch_size'], shuffle=False,
                                drop_last=False, num_workers=0, collate_fn=trainer.leading_collate)
    model = trainer.make_model(arguments['model'], hidden_dim=arguments['hidden_dim'], **arguments['controls'])
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    # Frozen evaluate applies its observation allowlist before every model forward.
    trainer_score, frame = trainer.evaluate(model, loader, dataset, torch.device('cpu'))
    frame, score = score_raw(frame, raw, trainer_score, checkpoint['rmse_yards'])
    report = dict(selection=checkpoint['selection'], preflight=args.preflight, epoch=checkpoint['epoch'],
                  model=arguments['model'], model_kind=checkpoint['model_kind'], controls=arguments['controls'],
                  training_backend=identity['backend'], evaluation_backend='cpu', batch_size=arguments['batch_size'],
                  threads=args.threads, seed=arguments['seed'], validation_plays=len(validation), raw_target_rows=len(raw),
                  recorded_final_rmse_yards=checkpoint['rmse_yards'], replay_rmse_yards=score,
                  absolute_difference_yards=abs(score - checkpoint['rmse_yards']), absolute_tolerance_yards=RMSE_TOLERANCE_YARDS,
                  checkpoint_sha256=checksum, source_training_state_sha256=checkpoint['source_training_state_sha256'],
                  cache_sha256=identity['cache_sha256'], normalization_contract_sha256=contract['contract_sha256'],
                  training_source_sha256=identity['source_sha256'], raw_target_sha256=raw_hashes,
                  run_split_sha256=file_hash(args.run / 'split.json'), training_commit=conditions['git_commit'],
                  scorer_sha256=file_hash(Path(__file__)), evaluation_dependencies={name: importlib.metadata.version(name)
                                                                                 for name in ('torch', 'numpy', 'pandas', 'pyarrow')})
    publish(args.output_dir, frame, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ('checkpoint', 'run', 'release', 'raw-dir', 'output-dir'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--cache', type=Path, help='Override RELEASE/data/cache/leading_reference')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('--threads must be positive')
    report = replay(args)
    print(json.dumps({k: report[k] for k in ('epoch', 'preflight', 'validation_plays', 'raw_target_rows',
                                             'recorded_final_rmse_yards', 'replay_rmse_yards', 'prediction_sha256')}))


if __name__ == '__main__':
    main()
