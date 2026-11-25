"""Preserve the active remote round, then gate the next on fresh CUDA checks.

Run in a new immutable release on the authorized t_a800 host. This controller
never updates the predecessor's files, kills processes or retries failed jobs.
It waits in the background with durable progress logs before scheduling work.
"""

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import fcntl
import json
import math
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
BASE = Path('/AIRvePFS/dair/zcy-data/nfl-trajectory')
sys.path.insert(0, str(ROOT / 'src'))
from nfl_training_state import load_training_state
from run_leading_experiments import (
    validate_jobs, completion, training_source_hashes, OPTIONAL_TRAINING_FIELDS,
)


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def queue_counts(state, names):
    """A queue must preserve every declared job; a missing job is not completion."""
    jobs = state.get('jobs')
    if not isinstance(jobs, dict) or set(jobs) != set(names):
        raise ValueError('Queue jobs differ from the immutable plan')
    counts = Counter()
    for name, job in jobs.items():
        if not isinstance(job, dict) or job.get('state') not in ('pending', 'running', 'complete', 'failed'):
            raise ValueError('Invalid queue state: ' + name)
        counts[job['state']] += 1
    if counts['failed']:
        failed = [name for name, job in jobs.items() if job['state'] == 'failed']
        raise RuntimeError('Queue failed; retain evidence and resolve explicitly: ' + ', '.join(failed))
    return {key: counts[key] for key in ('complete', 'running', 'pending', 'failed')}


def verify_queue_identity(state, plan):
    if state.get('plan_id') != plan.get('plan_id') or not plan.get('plan_id'):
        raise ValueError('Queue identity differs from the pinned launcher plan')


def verify_job_arguments(arguments, job):
    for field in ('model', 'seed', 'epochs', 'hidden_dim', 'controls', 'limit_train_plays',
                  'limit_val_plays', *OPTIONAL_TRAINING_FIELDS):
        if job.get(field) is not None and arguments.get(field) != job[field]:
            raise ValueError('Completed job specification mismatch: ' + field)


def verify_training_sources(conditions, expected):
    actual = conditions.get('source_sha256')
    if not expected or not isinstance(actual, dict) or any(actual.get(name) != value
                                                          for name, value in expected.items()):
        raise ValueError('Preflight source closure differs from pinned next-release sources')


def acquire_controller_lock(path):
    stream = Path(path).open('a+')
    try:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        stream.close()
        raise ValueError('Another next-iteration controller owns the shared remote scheduling lock')
    return stream


def require_settled_owner(owner):
    """A crashed/failed owner blocks replacement even if its lock was released."""
    if owner is not None and owner.get('stage') != 'next_full_round_complete':
        raise ValueError('A prior next-iteration owner is unresolved; recover its recorded processes/root explicitly')


def preflight_plan(plan):
    jobs = validate_jobs(plan)
    result = []
    for job in jobs:
        row = deepcopy(next(value for value in plan['jobs'] if value['name'] == job.name))
        row.update(name='preflight_' + job.name, epochs=2, limit_train_plays=128,
                   limit_val_plays=32, ema_start=0, ema_decay=.9, min_free_mib=8192)
        result.append(row)
    validate_jobs(result)
    return {'purpose': 'Fresh batch64 CUDA numerical/state/VRAM acceptance; no accuracy selection',
            'jobs': result}


def admitted_plan(plan, profiles):
    """Use the largest measured allocation within each family, plus headroom."""
    peaks = {}
    for profile in profiles:
        peak = profile['peak_gpu_memory_bytes']
        if type(peak) is not int or peak <= 0:
            raise ValueError('Every profile requires a positive measured CUDA peak')
        peaks[profile['model']] = max(peaks.get(profile['model'], 0), peak)
    result = deepcopy(plan)
    for job in result['jobs']:
        if job['model'] not in peaks:
            raise ValueError('No CUDA profile for ' + job['model'])
        job['min_free_mib'] = max(2048, math.ceil((peaks[job['model']] / 2**20 * 1.3 + 1536) / 256) * 256)
    result['status'] = 'admitted_after_predecessor_and_fresh_cuda_checks'
    result['profile_policy'] = 'Model-family max measured peak *1.3 +1536MiB; rounded to256MiB; one owned job per card'
    validate_jobs(result)
    return result


def verify_complete(directory, job, *, preflight=False, expected_sources=None):
    """Verify published full results without constructing models or using CUDA."""
    result = read_json(directory / 'result.json')
    status = read_json(directory / 'status.json')
    conditions = read_json(directory / 'conditions.json')
    arguments = conditions['arguments']
    epochs = [json.loads(row) for row in (directory / 'epochs.jsonl').read_text().splitlines()]
    budget = job['epochs']
    if (conditions != result['conditions'] or status.get('state') != 'complete'
            or status.get('pass') != budget or len(epochs) != budget
            or [row['pass'] for row in epochs] != list(range(1, budget + 1))):
        raise ValueError('Completed status/budget/conditions mismatch: ' + job['name'])
    verify_job_arguments(arguments, job)
    if preflight:
        verify_training_sources(conditions, expected_sources)
    for artifact, key in (('best.pt', 'checkpoint_sha256'),
                          ('validation_predictions.parquet', 'prediction_sha256')):
        if digest(directory / artifact) != result[key]:
            raise ValueError('Artifact hash mismatch: ' + job['name'])
    for name, checksum in conditions['source_sha256'].items():
        path = (directory / 'source' / name).resolve()
        if not path.is_relative_to((directory / 'source').resolve()) or digest(path) != checksum:
            raise ValueError('Saved source mismatch: ' + name)
    if not preflight:
        if conditions.get('smoke_only'):
            raise ValueError('Predecessor full result is only a smoke run')
        if (conditions.get('validation_plays') != 1559
                or conditions.get('validation_target_rows') != 62758):
            raise ValueError('Predecessor differs from the required full validation split')
        return {'name': job['name'], 'budget_verified': budget,
                'checkpoint_sha256': result['checkpoint_sha256'],
                'prediction_sha256': result['prediction_sha256']}
    if (not conditions.get('smoke_only') or conditions.get('gpu_name') == 'CPU'
            or arguments['limit_train_plays'] != 128 or arguments['limit_val_plays'] != 32
            or arguments['batch_size'] != 64 or arguments['ema_start'] != 0
            or arguments['ema_decay'] != .9
            or any(row['skipped_optimizer_steps'] for row in epochs)):
        raise ValueError('CUDA preflight conditions or optimizer updates differ')
    state = load_training_state(directory / 'training_state/latest.json', conditions['training_identity'])
    if state['completed_pass'] != 2 or state['ema'] is None or state['ema']['updates'] != 4:
        raise ValueError('CUDA preflight complete optimizer/EMA state missing')
    # Score against the verified cache subset; independent raw full-week scoring
    # remains a separate local audit. Labels never enter a prediction forward.
    import numpy as np
    import pandas as pd
    keys = ['game_id', 'play_id', 'nfl_id', 'frame_id']
    frame = pd.read_parquet(directory / 'validation_predictions.parquet')
    if len(frame) != conditions['validation_target_rows'] or frame.duplicated(keys).any():
        raise ValueError('Preflight prediction count or duplicate keys')
    coordinates = frame[['x', 'y', 'pred_x', 'pred_y']].to_numpy(dtype=np.float64)
    if not np.isfinite(coordinates).all():
        raise ValueError('Nonfinite preflight saved prediction')
    cache_directory = Path(arguments['cache'])
    manifest = read_json(cache_directory / 'manifest.json')
    if (conditions['cache_sha256'] != manifest['cache_sha256']
            or digest(cache_directory / 'data.pkl') != manifest['cache_sha256']):
        raise ValueError('Preflight cache checksum differs')
    with (cache_directory / 'data.pkl').open('rb') as stream:
        cache = pickle.load(stream)  # Existing locally built, checksum-pinned cache.
    validation = cache['validation'].head(32)
    truth = pd.concat([cache['data'][identity]['o_df'][keys + ['original_x', 'original_y']]
                      for identity in validation['game_play_id']], ignore_index=True)
    for table in (truth, frame):
        for key in keys:
            table[key] = table[key].astype(np.int64)
        table.sort_values(keys, inplace=True)
        table.reset_index(drop=True, inplace=True)
    if (truth.duplicated(keys).any() or not truth[keys].equals(frame[keys])
            or not np.allclose(truth[['original_x', 'original_y']].to_numpy(),
                               frame[['x', 'y']].to_numpy(), rtol=0., atol=1e-9)):
        raise ValueError('Preflight saved keys/labels differ from exact cached validation subset')
    score = float(np.sqrt(np.square(coordinates[:, 2:] - coordinates[:, :2]).mean()))
    if not math.isclose(score, result['best_rmse_yards'], rel_tol=0., abs_tol=1e-12):
        raise ValueError('Preflight saved prediction arithmetic mismatch')
    peaks = [row['peak_gpu_memory_bytes'] for row in epochs]
    if any(type(peak) is not int or peak <= 0 for peak in peaks):
        raise ValueError('Missing real CUDA peak')
    return {'name': job['name'], 'model': job['model'], 'controls': job['controls'],
            'precision': job['precision'], 'peak_gpu_memory_bytes': max(peaks),
            'four_unskipped_optimizer_updates': True, 'complete_state_verified': True,
            'rows': len(frame), 'exact_cached_subset_keys_and_labels': True,
            'saved_prediction_arithmetic_verified': True,
            'checkpoint_sha256': result['checkpoint_sha256'],
            'prediction_sha256': result['prediction_sha256']}


def launcher_command(plan_path, root, cache_sha256):
    return [str(ROOT / '.venv-neural/bin/python'), '-u',
            str(ROOT / 'scripts/run_leading_experiments.py'), '--plan', str(plan_path),
            '--root', str(root), '--parallel', '8', '--batch-size', '64', '--workers', '0',
            '--threads', '2', '--max-utilization', '100', '--idle-seconds', '0',
            '--min-free-mib', '2048', '--poll-interval', '15',
            '--expected-cache-sha256', cache_sha256]


def launch(command, log):
    with Path(log).open('xb') as stream:
        return subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                stdout=stream, stderr=subprocess.STDOUT,
                                env=dict(os.environ, PYTHONUNBUFFERED='1'), start_new_session=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--current-root', type=Path, required=True)
    parser.add_argument('--plan', type=Path, default=ROOT / 'research/next_iteration/training_plan.json')
    parser.add_argument('--root', type=Path, default=ROOT / 'out/neural/next_iteration_remote')
    parser.add_argument('--deadline-hours', type=float, default=72.)
    args = parser.parse_args()
    if not ROOT.is_relative_to(BASE / 'releases'):
        raise ValueError('Run only in an authorized remote immutable release')
    current, root, plan_path = args.current_root.resolve(), args.root.resolve(), args.plan.resolve()
    if (not current.is_relative_to(BASE / 'releases') or current.is_relative_to(ROOT)
            or not root.is_relative_to(ROOT) or not plan_path.is_relative_to(ROOT)
            or not math.isfinite(args.deadline_hours) or args.deadline_hours <= 0):
        raise ValueError('Invalid predecessor/new-release paths or deadline')
    controller_lock = acquire_controller_lock(BASE / '.next_iteration_controller.lock')
    owner_path = BASE / '.next_iteration_owner.json'
    require_settled_owner(read_json(owner_path) if owner_path.exists() else None)
    root.mkdir(parents=True, exist_ok=False)
    deadline = time.monotonic() + args.deadline_hours * 3600
    current_plan = read_json(current / 'plan.json')
    predecessor_jobs = current_plan['jobs']
    predecessor = read_json(ROOT / 'research/next_iteration/predecessor.json')
    if (str(current) != predecessor['root']
            or digest(current / 'plan.json') != predecessor['plan_sha256']
            or current_plan['plan_id'] != predecessor['plan_id']
            or len(predecessor_jobs) != 36):
        raise ValueError('Predecessor is not the pinned preserved 36-job round')
    plan = read_json(plan_path)
    validate_jobs(plan)
    if any(job.get('limit_train_plays') or job.get('limit_val_plays') for job in plan['jobs']):
        raise ValueError('The prepared full plan cannot contain subset experiments')
    plan_sha256 = digest(plan_path)
    cache_directory = ROOT / 'data/cache/leading_reference'
    cache_sha256 = digest(cache_directory / 'data.pkl')
    if (cache_sha256 != read_json(cache_directory / 'manifest.json')['cache_sha256']
            or cache_sha256 != current_plan['cache_sha256']):
        raise ValueError('Next-release cache does not match the pinned preserved experiment cache')
    full_jobs = validate_jobs(plan)
    expected_sources = {job.name: training_source_hashes(ROOT / 'scripts/train_leading.py', jobs=[job])
                        for job in full_jobs}

    def event(stage, **values):
        value = dict(at_utc=datetime.now(timezone.utc).isoformat(), stage=stage, **values)
        write_json(root / 'controller_status.json', value)
        write_json(owner_path, dict(value, root=str(root), controller_pid=os.getpid(),
                                    cache_sha256=cache_sha256, predecessor_plan_id=current_plan['plan_id']))
        print(json.dumps(value, allow_nan=False), flush=True)

    def wait_queue(path, jobs, stage, child=None):
        names = [job['name'] for job in jobs]
        while True:
            if (path / 'state.json').exists():
                state = read_json(path / 'state.json')
                immutable = read_json(path / 'plan.json')
                verify_queue_identity(state, immutable)
                counts = queue_counts(state, names)
                event(stage, counts=counts)
                if counts['complete'] == len(names):
                    return
            if child is not None and child.poll() is not None:
                raise RuntimeError('Preflight launcher exited before verified completion')
            if time.monotonic() > deadline:
                raise TimeoutError('Background gate deadline exceeded; no automatic retry')
            time.sleep(30)

    try:
        event('waiting_for_preserved_first_round', predecessor=str(current), next_jobs=len(plan['jobs']))
        wait_queue(current, predecessor_jobs, 'waiting_for_preserved_first_round')
        evidence = []
        for job in predecessor_jobs:
            record = read_json(current / 'jobs' / (job['name'] + '.json'))
            if not completion(current / 'runs' / job['name'], validate_jobs([job])[0], record):
                raise ValueError('Predecessor lacks verified immutable launch completion')
            evidence.append(verify_complete(current / 'runs' / job['name'], job))
        write_json(root / 'predecessor_acceptance.json', {'jobs': evidence, 'root': str(current),
                                                        'plan_sha256': digest(current / 'plan.json')})
        preflight = preflight_plan(plan)
        preflight_path = root / 'preflight_plan.json'
        write_json(preflight_path, preflight)
        command = launcher_command(preflight_path, root / 'preflight', cache_sha256)
        event('starting_cuda_preflight', command=command)
        child = launch(command, root / 'preflight_launcher.log')
        event('cuda_preflight_running', launcher_pid=child.pid, command=command)
        wait_queue(root / 'preflight', preflight['jobs'], 'cuda_preflight_running', child)
        profiles = []
        for job, original in zip(preflight['jobs'], full_jobs, strict=True):
            directory = root / 'preflight/runs' / job['name']
            record = read_json(root / 'preflight/jobs' / (job['name'] + '.json'))
            if not completion(directory, validate_jobs([job])[0], record):
                raise ValueError('CUDA preflight does not match its immutable launch record')
            profiles.append(verify_complete(directory, job, preflight=True,
                                           expected_sources=expected_sources[original.name]))
            if read_json(directory / 'conditions.json')['cache_sha256'] != cache_sha256:
                raise ValueError('Preflight cache differs from the pinned accepted cache')
        if digest(plan_path) != plan_sha256:
            raise ValueError('Next full plan changed while CUDA preflight ran')
        for hashes in expected_sources.values():
            if any(digest(ROOT / name) != checksum for name, checksum in hashes.items()):
                raise ValueError('Next-release source changed after CUDA acceptance')
        if (digest(cache_directory / 'data.pkl') != cache_sha256
                or read_json(cache_directory / 'manifest.json')['cache_sha256'] != cache_sha256):
            raise ValueError('Accepted cache changed before full admission')
        full = admitted_plan(plan, profiles)
        full_path = root / 'admitted_training_plan.json'
        write_json(full_path, full)
        write_json(root / 'preflight_acceptance.json', {'profiles': profiles,
            'limits': 'Two-pass CUDA checks do not prove accuracy or exact full CUDA continuation.',
            'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()})
        command = launcher_command(full_path, root / 'full', cache_sha256)
        event('starting_next_full_round', command=command)
        child = launch(command, root / 'full_launcher.log')
        startup_deadline = time.monotonic() + 120
        while not (root / 'full/state.json').exists():
            if child.poll() is not None:
                raise RuntimeError('Full launcher rejected startup; inspect full_launcher.log')
            if time.monotonic() > startup_deadline:
                raise TimeoutError('Full launcher startup handshake timed out')
            time.sleep(5)
        startup = read_json(root / 'full/state.json')
        full_immutable = read_json(root / 'full/plan.json')
        if full_immutable['cache_sha256'] != cache_sha256:
            raise ValueError('Full launcher differs from the preflight-verified cache')
        verify_queue_identity(startup, full_immutable)
        queue_counts(startup, [job['name'] for job in full['jobs']])
        for job in full_jobs:
            if full_immutable['job_source_sha256'][job.name] != expected_sources[job.name]:
                raise ValueError('Full launch source closure differs from accepted preflight')
        event('next_full_round_launched', launcher_pid=child.pid, command=command,
              log=str(root / 'full_launcher.log'), jobs=len(plan['jobs']))
        # Retain the shared lock and monitor across the complete next round.
        # A second controller cannot create a competing per-GPU reservation set.
        wait_queue(root / 'full', full['jobs'], 'next_full_round_running', child)
        event('next_full_round_complete', jobs=len(full['jobs']))
    except Exception as error:
        event('failed', error_type=type(error).__name__, error=str(error))
        raise
    finally:
        fcntl.flock(controller_lock, fcntl.LOCK_UN)
        controller_lock.close()


if __name__ == '__main__':
    main()
