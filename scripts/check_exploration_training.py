"""Bounded CPU-only end-to-end acceptance of the declared exploration families.

Example (run from repository root):
CUDA_VISIBLE_DEVICES='' .venv-neural/bin/python scripts/check_exploration_training.py
  --output out/neural/exploration_cpu_acceptance --parallel 2
Each small CLI run has its own log and immutable artifacts. Numeric smoke
scores are deliberately excluded from the acceptance summary: these are
execution/continuation checks, not forecasting experiments.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

import pandas as pd
import torch
from torch.utils.data import DataLoader

from nfl_leading_dataset import LeadingPlayDataset, leading_collate
from nfl_reference_predict import _load_reference
from nfl_sequence import sha256
from nfl_training_state import load_training_state
from train_leading import evaluate, make_model
from run_leading_experiments import OPTIONAL_TRAINING_FIELDS


def tree_equal(first, second):
    """Exact nested optimizer/extra-state/RNG comparison, including metadata."""
    if type(first) is not type(second):
        raise ValueError('Continuation state types differ')
    if isinstance(first, torch.Tensor):
        if not torch.equal(first, second):
            raise ValueError('Continuation state tensors differ')
    elif isinstance(first, dict):
        if first.keys() != second.keys():
            raise ValueError('Continuation state keys differ')
        for key in first:
            tree_equal(first[key], second[key])
    elif isinstance(first, (list, tuple)):
        if len(first) != len(second):
            raise ValueError('Continuation state lengths differ')
        for one, two in zip(first, second, strict=True):
            tree_equal(one, two)
    elif first != second:
        raise ValueError('Continuation state values differ')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--plan', type=Path, default=ROOT / 'research/implementation_phase/cpu_integration_plan.json')
    parser.add_argument('--cache', type=Path, default=ROOT / 'data/cache/leading_reference')
    parser.add_argument('--parallel', type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('Explicit empty CUDA_VISIBLE_DEVICES is required')
    for path in (args.output, args.plan, args.cache):
        if not path.resolve().is_relative_to(ROOT):
            raise ValueError('All paths must remain in the project workspace')
    plan = json.loads(args.plan.read_text())
    common = plan['common']
    if (common['epochs'] != 2 or common['limit_train_plays'] != 2 or
            common['limit_val_plays'] != 2 or common['workers'] != 0 or common['threads'] != 1):
        raise ValueError('This check only supports its bounded two-play CPU protocol')
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    (root / 'logs').mkdir()
    (root / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
                       OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                       PYTHONHASHSEED=str(common['seed']), PYTHONUNBUFFERED='1')
    started = time.monotonic()
    (root / 'process.json').write_text(json.dumps({'pid': os.getpid(), 'command': sys.argv,
        'started_at_utc': datetime.now(timezone.utc).isoformat(),
        'gpu_policy': 'No GPU access; CPU device and empty CUDA visibility'}, indent=2) + '\n')

    def run(job, name=None, extra=()):
        name = name or job['name']
        command = [sys.executable, str(ROOT / 'scripts/train_leading.py'),
                   '--output', str(root / name), '--cache', str(args.cache.resolve()),
                   '--model', job['model'], '--loss', job['loss'], '--device', 'cpu',
                   '--controls', json.dumps(job['controls'])]
        for field, value in common.items():
            value = job.get(field, value)
            command += ['--' + field.replace('_', '-'), str(value)]
        for field in OPTIONAL_TRAINING_FIELDS:
            if field in job and field not in common:
                value = job[field]
                encoded = json.dumps(value) if field == 'adamw_module_names' else str(value)
                command += ['--' + field.replace('_', '-'), encoded]
        command += list(extra)
        log = root / 'logs' / (name + ('_resume' if '--resume' in extra else '') + '.log')
        (log.with_suffix('.command.json')).write_text(json.dumps({'command': command,
            'environment': {key: environment[key] for key in
                            ('CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'PYTHONHASHSEED')}}, indent=2) + '\n')
        with log.open('x') as stream:
            subprocess.run(command, cwd=ROOT, env=environment, stdout=stream,
                           stderr=subprocess.STDOUT, check=True, timeout=180)
        print(json.dumps({'event': 'cli_check_finished', 'name': name,
                          'resume': '--resume' in extra, 'log': str(log.relative_to(ROOT))}), flush=True)
        return job

    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        list(pool.map(run, plan['jobs']))
    replay_name = plan.get('continuation_job', 'flow_matching')
    replay = next(job for job in plan['jobs'] if job['name'] == replay_name)
    resumed_name = replay_name + '_resumed'
    run(replay, resumed_name, ('--stop-after-pass', '1'))
    run(replay, resumed_name, ('--resume',))
    torch.set_num_threads(1)
    manifest = json.loads((args.cache / 'manifest.json').read_text())
    if sha256(args.cache / 'data.pkl') != manifest['cache_sha256']:
        raise ValueError('Acceptance cache checksum changed')
    with (args.cache / 'data.pkl').open('rb') as stream:
        cache = pickle.load(stream)  # Verified existing local artifact only.
    source = ROOT / 'research/public_solutions/code/chack3/nfl2026-1st-place-train/source.py'
    reference, config = _load_reference(source)
    dataset = LeadingPlayDataset(reference, config, cache['validation'].head(2), cache['data'])
    loader = DataLoader(dataset, batch_size=2, num_workers=0, collate_fn=leading_collate)
    records = []
    for job in plan['jobs']:
        output = root / job['name']
        conditions = json.loads((output / 'conditions.json').read_text())
        status = json.loads((output / 'status.json').read_text())
        if (status['state'] != 'complete' or status['pass'] != 2 or not conditions['smoke_only']
                or conditions['gpu_name'] != 'CPU' or conditions['cuda_visible_devices'] != ''):
            raise ValueError('Run does not match the bounded CPU acceptance conditions')
        epochs = [json.loads(line) for line in (output / 'epochs.jsonl').read_text().splitlines()]
        if len(epochs) != 2 or any(record['skipped_optimizer_steps'] for record in epochs):
            raise ValueError('CPU optimizer steps are missing or skipped')
        if any(record['peak_gpu_memory_bytes'] is not None for record in epochs):
            raise ValueError('CPU acceptance unexpectedly recorded GPU allocation')
        checkpoint = torch.load(output / 'best.pt', map_location='cpu', weights_only=True)
        model = make_model(job['model'], hidden_dim=job.get('hidden_dim', common['hidden_dim']), **job['controls']).cpu()
        model.load_state_dict(checkpoint['state_dict'], strict=True)
        _, restored = evaluate(model, loader, dataset, torch.device('cpu'))
        saved = pd.read_parquet(output / 'validation_predictions.parquet')
        pd.testing.assert_frame_equal(restored, saved, check_exact=True)
        state = load_training_state(output / 'training_state/latest.json', conditions['training_identity'])
        if state['ema'] is None or state['ema']['updates'] != 2 or state['completed_pass'] != 2:
            raise ValueError('Complete live/optimizer/EMA state was not saved')
        for name, digest in conditions['source_sha256'].items():
            if sha256(output / 'source' / name) != digest:
                raise ValueError('Saved source snapshot differs from recorded bytes')
        records.append({'name': job['name'], 'model': job['model'], 'controls': job['controls'],
            'loss': job['loss'], 'parameter_count': conditions['parameter_count'],
            'training_plays': conditions['training_plays'], 'validation_plays': conditions['validation_plays'],
            'validation_rows': len(saved), 'checkpoint_exact_prediction_restore': True,
            'finite_gradients_and_unskipped_updates': True, 'ema_updates': state['ema']['updates'],
            'checkpoint_sha256': sha256(output / 'best.pt'),
            'prediction_sha256': sha256(output / 'validation_predictions.parquet'),
            'training_identity': conditions['training_identity']})
    live_states = []
    for name in (replay_name, resumed_name):
        conditions = json.loads((root / name / 'conditions.json').read_text())
        live_states.append(load_training_state(root / name / 'training_state/latest.json', conditions['training_identity']))
    for name in ('model_state', 'optimizer_state', 'scheduler_state', 'scaler_state', 'ema', 'rng',
                 'completed_pass', 'best_pass', 'best_score'):
        tree_equal(live_states[0][name], live_states[1][name])
    first = pd.read_parquet(root / replay_name / 'validation_predictions.parquet')
    second = pd.read_parquet(root / resumed_name / 'validation_predictions.parquet')
    pd.testing.assert_frame_equal(first, second, check_exact=True)
    if torch.cuda.is_initialized():
        raise ValueError('CPU acceptance unexpectedly initialized CUDA')
    result = {'status': 'passed', 'purpose': plan['purpose'], 'plan_sha256': sha256(args.plan),
        'cache_sha256': manifest['cache_sha256'], 'conditions': common, 'runs': records,
        'continuation': {'job': replay_name, 'result': 'Bitwise equal live model/optimizer/EMA/RNG and saved predictions after pass-1 interruption'},
        'cuda_initialized': False, 'elapsed_seconds': time.monotonic() - started,
        'limitations': plan['limits'], 'artifacts': str(root.relative_to(ROOT))}
    (root / 'acceptance.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'event': 'acceptance_finished', 'runs': len(records),
                      'result': str((root / 'acceptance.json').relative_to(ROOT))}), flush=True)


if __name__ == '__main__':
    main()
