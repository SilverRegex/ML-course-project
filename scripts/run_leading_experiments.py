"""Launch and monitor an explicit leading-model plan without retrying jobs.

Example: .venv-neural/bin/python scripts/run_leading_experiments.py
  --plan plans/leading.json --root out/neural/leading_round --gpus 0 1 --parallel 2
The plan is a JSON list, or {"jobs": [...]}; each job has name and model, with
optional seed, epochs, controls, hidden_dim, limit_train_plays, limit_val_plays.
Run this launcher under nohup when a background monitor is desired. Trainer
children have their own sessions and remain alive if the monitor is stopped.
Resume the same invocation with --resume; existing jobs are never restarted.
All artifacts remain in the workspace: root/runs, root/logs, root/jobs,
root/monitor.jsonl, and root/state.json. Job command/environment records are
immutable; completed trainer directories are read only during resume.
"""

import argparse
import ast
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid

import psutil


WORKSPACE = Path(__file__).resolve().parents[1]
MODELS = {
    'champion': ('nfl_champion.py', 'ChampionModel'),
    'target_interaction': ('nfl_target_interaction.py', 'TargetInteractionModel'),
    'spatiotemporal': ('nfl_spatiotemporal.py', 'SpatioTemporalModel'),
    'coarse_to_fine': ('nfl_coarse_to_fine.py', 'CoarseToFineModel'),
}
SNAPSHOT_SECONDS = 15.0
TRAINING_ENVIRONMENT = (
    'CUDA_VISIBLE_DEVICES', 'PYTHONHASHSEED', 'CUBLAS_WORKSPACE_CONFIG',
    'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'PYTHONUNBUFFERED',
)


@dataclass(frozen=True)
class Job:
    name: str
    model: str
    seed: int = 0
    epochs: int = 120
    controls: dict = None
    hidden_dim: int = 128
    limit_train_plays: int = None
    limit_val_plays: int = None


@dataclass(frozen=True)
class GPU:
    index: int
    uuid: str
    memory_mib: int
    utilization: int


@dataclass(frozen=True)
class Process:
    pid: int
    created: float
    command: tuple
    parent_pid: int = None


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def workspace_path(path, workspace=WORKSPACE):
    path = Path(path)
    resolved = (path if path.is_absolute() else workspace / path).resolve()
    if not resolved.is_relative_to(workspace.resolve()):
        raise ValueError(f'Path must remain inside the workspace: {path}')
    return resolved


def read_json(path):
    with Path(path).open() as stream:
        return json.load(stream)


def write_json(path, value, immutable=False):
    encoded = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n'
    if immutable:
        with Path(path).open('x') as stream:
            stream.write(encoded)
    else:
        temporary = Path(str(path) + '.partial')
        temporary.write_text(encoded)
        temporary.replace(path)


def validate_jobs(plan, hidden_dim=128, limit_train_plays=None, limit_val_plays=None):
    rows = plan.get('jobs') if isinstance(plan, dict) else plan
    if not isinstance(rows, list) or not rows:
        raise ValueError('Plan must contain a nonempty jobs list')
    allowed = set(Job.__dataclass_fields__)
    jobs, names = [], set()
    for row in rows:
        if not isinstance(row, dict) or set(row) - allowed:
            raise ValueError('Each job must be an object with only supported job fields')
        name, model = row.get('name'), row.get('model')
        if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}', name):
            raise ValueError('Job names must be safe, nonempty directory names')
        if name in names:
            raise ValueError(f'Duplicate job name: {name}')
        if not isinstance(model, str) or model not in MODELS:
            raise ValueError(f'Unknown model: {model}')
        values = dict(seed=0, epochs=120, hidden_dim=hidden_dim,
                      limit_train_plays=limit_train_plays, limit_val_plays=limit_val_plays,
                      controls={})
        values.update(row)
        for field in ('seed', 'epochs', 'hidden_dim', 'limit_train_plays', 'limit_val_plays'):
            value = values[field]
            if value is None and field.startswith('limit_'):
                continue
            minimum = 0 if field == 'seed' else 1
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f'{name}: {field} must be an integer >= {minimum}')
        if values['seed'] >= 2**32:
            raise ValueError(f'{name}: seed must be below 2**32')
        if not isinstance(values['controls'], dict):
            raise ValueError(f'{name}: controls must be a JSON object')
        try:
            json.dumps(values['controls'], allow_nan=False)
        except (ValueError, TypeError) as error:
            raise ValueError(f'{name}: controls must contain finite JSON values') from error
        names.add(name)
        jobs.append(Job(**values))
    return jobs


def validate_assets(jobs, cache, trainer, workspace=WORKSPACE):
    for job in jobs:
        filename, class_name = MODELS[job.model]
        path = workspace / 'src' / filename
        if not path.is_file():
            raise ValueError(f'Missing model implementation: {path}')
        tree = ast.parse(path.read_text(), filename=str(path))
        if not any(isinstance(node, ast.ClassDef) and node.name == class_name for node in tree.body):
            raise ValueError(f'Missing model class {class_name}: {path}')
    if not trainer.is_file():
        raise ValueError(f'Missing training script: {trainer}')
    for name in ('data.pkl', 'manifest.json'):
        if not (cache / name).is_file():
            raise ValueError(f'Missing prebuilt cache file: {cache / name}')
    checksum = read_json(cache / 'manifest.json').get('cache_sha256')
    if checksum != digest(cache / 'data.pkl'):
        raise ValueError('Prebuilt cache checksum does not match manifest.json')
    return checksum


def model_source_hashes(jobs, workspace=WORKSPACE):
    return {'src/' + MODELS[job.model][0]: digest(workspace / 'src' / MODELS[job.model][0])
            for job in jobs}


def training_environment(job, gpu, threads, inherited=None):
    """Inherit runtime connectivity; persist only explicit training settings."""
    environment = dict(os.environ if inherited is None else inherited)
    environment.update(CUDA_VISIBLE_DEVICES=str(gpu), PYTHONHASHSEED=str(job.seed),
                       CUBLAS_WORKSPACE_CONFIG=':4096:8', OPENBLAS_NUM_THREADS='1',
                       OMP_NUM_THREADS=str(threads), PYTHONUNBUFFERED='1')
    recorded = {name: environment[name] for name in TRAINING_ENVIRONMENT}
    return environment, recorded


def query_gpus():
    result = subprocess.run([
        'nvidia-smi', '--query-gpu=index,uuid,memory.used,utilization.gpu',
        '--format=csv,noheader,nounits',
    ], check=True, capture_output=True, text=True, timeout=10)
    devices = []
    for row in result.stdout.splitlines():
        index, identifier, memory, utilization = [item.strip() for item in row.split(',')]
        devices.append(GPU(int(index), identifier, int(memory), int(utilization)))
    if not devices or len({gpu.index for gpu in devices}) != len(devices):
        raise ValueError('GPU query returned an empty or duplicated inventory')
    return devices


def available_gpu(devices, selected, reserved, memory_limit=4096, utilization_limit=10):
    candidates = [gpu for gpu in devices if gpu.index in selected and gpu.index not in reserved
                  and gpu.memory_mib <= memory_limit and gpu.utilization <= utilization_limit]
    return min(candidates, key=lambda gpu: (gpu.memory_mib, gpu.utilization, gpu.index), default=None)


def process_inventory():
    # Container nvidia-smi process IDs are deliberately never queried.
    processes = []
    for process in psutil.process_iter(['pid', 'ppid', 'create_time', 'cmdline', 'status']):
        try:
            info = process.info
            if info['cmdline'] and info['status'] != psutil.STATUS_ZOMBIE:
                processes.append(Process(info['pid'], info['create_time'], tuple(info['cmdline']), info['ppid']))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return processes


def command_option(command, option):
    if option in command:
        index = command.index(option)
        return command[index + 1] if index + 1 < len(command) else None
    for argument in command:
        if argument.startswith(option + '='):
            return argument.split('=', 1)[1]
    return None


def process_targets_output(process, output):
    value = command_option(process.command, '--output')
    return value is not None and Path(value).is_absolute() and Path(value).resolve() == output.resolve()


def matching_process(record, processes, identity=None):
    """Match the trainer master; forked DataLoader descendants inherit its argv."""
    by_pid = {process.pid: process for process in processes}

    def descendant(process, master):
        seen = {process.pid}
        while process.parent_pid in by_pid and process.parent_pid not in seen:
            parent = by_pid[process.parent_pid]
            # A younger parent indicates a reused PID, not proven ancestry.
            if parent.created > process.created:
                return False
            if parent.pid == master.pid:
                return True
            seen.add(parent.pid)
            process = parent
        return False

    candidates = [process for process in processes if process_targets_output(process, Path(record['output']))]
    if len({process.pid for process in candidates}) != len(candidates):
        raise ValueError('Multiple processes have duplicate inventory PID entries')
    if identity:
        master = by_pid.get(identity['pid'])
        if master is None:
            if candidates:
                raise ValueError('Recorded process identity is absent; refusing to adopt workers or unrelated masters')
            return None
        if abs(master.created - identity['created']) > 0.01:
            raise ValueError('Recorded process identity changed; refusing PID reuse')
        if list(master.command) != record['command']:
            raise ValueError('A different command is using the recorded trainer PID')
    else:
        if not candidates:
            return None
        masters = [process for process in candidates
                   if not any(other.pid != process.pid and descendant(process, other) for other in candidates)]
        if len(masters) != 1:
            raise ValueError('Multiple processes are unrelated masters using this output directory')
        master = masters[0]
        if list(master.command) != record['command']:
            raise ValueError('A different command is using this output directory')
    for process in candidates:
        if process.pid == master.pid or descendant(process, master):
            continue
        if list(process.command) != record['command']:
            raise ValueError('A different command is using this output directory')
        raise ValueError('Multiple processes are unrelated masters using this output directory')
    return master


def validate_record(record, plan, job, output):
    if (record.get('job') != asdict(job) or record.get('plan_id') != plan['plan_id']
            or record.get('output') != str(output) or not record.get('run_id')
            or not isinstance(record.get('environment'), dict)
            or record.get('script_sha256') != plan['script_sha256']
            or record.get('model_source_sha256') != plan['model_source_sha256']):
        raise ValueError(f'Immutable launch record disagrees with plan: {job.name}')
    gpu = record.get('gpu')
    if isinstance(gpu, bool) or not isinstance(gpu, int) or gpu < 0:
        raise ValueError(f'Invalid recorded GPU: {job.name}')
    _, environment = training_environment(job, gpu, plan['settings']['threads'], inherited={})
    if record['environment'] != environment or record.get('device') != 'cuda:0':
        raise ValueError(f'Immutable training environment disagrees with plan: {job.name}')
    expected = build_command(job, plan['settings'], gpu)
    if record.get('command') != expected:
        raise ValueError(f'Immutable command/device disagrees with plan: {job.name}')


def reserve_process(active, records, name, process, record, child=None):
    if any(records[other]['gpu'] == record['gpu'] for other in active):
        raise ValueError('More than one live job would occupy a GPU')
    records[name] = record
    active[name] = (process, child)


def completion(output, job, record=None):
    if not (output / 'result.json').is_file():
        return False
    result = read_json(output / 'result.json')
    if not isinstance(result, dict) or not isinstance(result.get('conditions'), dict):
        raise ValueError(f'Invalid completed result: {job.name}')
    conditions = result['conditions']
    arguments = conditions.get('arguments', {})
    if not isinstance(arguments, dict):
        raise ValueError(f'Invalid completed arguments: {job.name}')
    for field in ('model', 'seed', 'epochs', 'hidden_dim', 'controls', 'limit_train_plays', 'limit_val_plays'):
        if arguments.get(field) != getattr(job, field):
            raise ValueError(f'Completed result disagrees with job field {field}: {job.name}')
    if Path(arguments.get('output', '')).resolve() != output.resolve():
        raise ValueError(f'Completed result output disagrees with job: {job.name}')
    status = read_json(output / 'status.json')
    if status.get('state') != 'complete' or status.get('pass') != job.epochs:
        raise ValueError(f'Completed result lacks a complete final status: {job.name}')
    for filename, key in [('best.pt', 'checkpoint_sha256'),
                          ('validation_predictions.parquet', 'prediction_sha256')]:
        if not (output / filename).is_file() or digest(output / filename) != result.get(key):
            raise ValueError(f'Completed artifact checksum mismatch: {output / filename}')
    if record:
        sources = conditions.get('source_sha256', {})
        recorded_hash = sources.get('scripts/train_leading.py')
        if recorded_hash != record['script_sha256']:
            raise ValueError(f'Completed trainer source disagrees with launch: {job.name}')
        if any(sources.get(name) != checksum for name, checksum in record['model_source_sha256'].items()):
            raise ValueError(f'Completed model source disagrees with launch: {job.name}')
    return True


def resume_job(job, output, record, processes, identity=None):
    # A live matching process must remain reserved even during the narrow
    # result.json/status.json publication window at the end of training.
    if record:
        process = matching_process(record, processes, identity)
        if process:
            return 'running', process
    elif any(process_targets_output(process, output) for process in processes):
        raise ValueError('Live job has no immutable command record; cannot adopt it safely')
    if completion(output, job, record):
        return 'complete', None
    if record or output.exists():
        return 'failed', None
    return 'pending', None


def build_command(job, settings, gpu):
    output = Path(settings['root']) / 'runs' / job.name
    command = [settings['python'], '-u', settings['trainer'], '--model', job.model,
               '--output', str(output), '--cache', settings['cache'], '--epochs', str(job.epochs),
               '--seed', str(job.seed), '--batch-size', str(settings['batch_size']), '--device', 'cuda:0',
               '--workers', str(settings['workers']), '--threads', str(settings['threads']),
               '--hidden-dim', str(job.hidden_dim), '--controls', json.dumps(job.controls, sort_keys=True),
               '--progress-seconds', '15']
    for field in ('limit_train_plays', 'limit_val_plays'):
        if getattr(job, field) is not None:
            command.extend(['--' + field.replace('_', '-'), str(getattr(job, field))])
    return command


def progress_snapshot(output, log, created, stall_seconds, now=None):
    now = time.time() if now is None else now
    status_path = output / 'status.json'
    value = {'stage': 'starting', 'epoch': None, 'eta_seconds': None, 'errors': []}
    if status_path.is_file():
        try:
            status = read_json(status_path)
            value.update(stage=status.get('state', 'running'), epoch=status.get('pass'),
                         eta_seconds=status.get('estimated_remaining_seconds'))
        except (ValueError, OSError) as error:
            value['errors'].append(f'Cannot read status.json: {error}')
    heartbeat = status_path.stat().st_mtime if status_path.exists() else created
    value['status_age_seconds'] = max(0, now - heartbeat)
    value['alerts'] = []
    if now - heartbeat > stall_seconds:
        value['alerts'].append('status.json is stale; child is alive and has not been killed')
    if log.is_file():
        with log.open('rb') as stream:
            stream.seek(max(0, log.stat().st_size - 32768))
            lines = stream.read().decode(errors='replace').splitlines()
        for line in lines:
            if 'Traceback (most recent call last)' in line or 'Error:' in line or 'Exception:' in line:
                value['errors'].append(line[-1000:])
        for line in reversed(lines):
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if isinstance(event, dict) and event.get('event') == 'training_progress':
                value.update(stage='training', epoch=event.get('pass'), batch=event.get('batch'),
                             total_batches=event.get('total_batches'))
                break
            if isinstance(event, dict) and 'pass' in event:
                break
    return value


def parser():
    result = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    result.add_argument('--plan', type=Path, required=True)
    result.add_argument('--root', type=Path, required=True, help='New launcher artifact root inside workspace')
    result.add_argument('--gpus', nargs='+', help='Physical GPU indices, space or comma separated; default all')
    result.add_argument('--parallel', type=int, default=1)
    result.add_argument('--cache', type=Path, default=Path('data/cache/leading_reference'))
    result.add_argument('--batch-size', type=int, default=64)
    result.add_argument('--workers', type=int, default=2)
    result.add_argument('--threads', type=int, default=4)
    result.add_argument('--hidden-dim', type=int, default=128)
    result.add_argument('--limit-train-plays', type=int)
    result.add_argument('--limit-val-plays', type=int)
    result.add_argument('--poll-interval', type=float, default=15)
    result.add_argument('--stall-seconds', type=float, default=600)
    result.add_argument('--max-memory-mib', type=int, default=4096)
    result.add_argument('--max-utilization', type=int, default=10)
    result.add_argument('--resume', action='store_true')
    return result


def run(args):
    if (args.parallel < 1 or args.batch_size < 1 or args.workers < 0 or args.threads < 1
            or not 0 < args.poll_interval <= 30 or not args.stall_seconds > 0
            or args.max_memory_mib < 0 or not 0 <= args.max_utilization <= 100):
        raise ValueError('Invalid concurrency, polling, stall, or GPU threshold settings')
    root, cache = workspace_path(args.root), workspace_path(args.cache)
    plan_path = workspace_path(args.plan)
    jobs = validate_jobs(read_json(plan_path), args.hidden_dim, args.limit_train_plays, args.limit_val_plays)
    trainer = WORKSPACE / 'scripts/train_leading.py'
    cache_hash = validate_assets(jobs, cache, trainer)
    python = WORKSPACE / '.venv-neural/bin/python'
    if not python.is_file():
        raise ValueError(f'Missing neural Python interpreter: {python}')
    selected = None
    if args.gpus:
        selected = [int(item) for group in args.gpus for item in group.split(',')]
        if min(selected) < 0 or len(set(selected)) != len(selected):
            raise ValueError('GPU indices must be distinct nonnegative integers')
    settings = dict(root=str(root), cache=str(cache), python=str(python), trainer=str(trainer),
                    batch_size=args.batch_size, workers=args.workers, threads=args.threads)
    if not args.resume and root.exists():
        raise ValueError('Launcher root already exists; use --resume, never overwrite runs')
    if args.resume and not (root / 'plan.json').is_file():
        raise ValueError('Cannot resume without the immutable root/plan.json')
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / '.launcher.lock').open('a+')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        lock.close()
        raise ValueError('Another launcher already owns this root') from error
    try:
        specification = dict(jobs=[asdict(job) for job in jobs], settings=settings, cache_sha256=cache_hash,
                             script_sha256=digest(trainer), model_source_sha256=model_source_hashes(jobs),
                             gpus=selected)
        if args.resume:
            plan = read_json(root / 'plan.json')
            if any(plan.get(key) != value for key, value in specification.items()):
                raise ValueError('Resume plan/settings/source/cache differ from the immutable launch plan')
        else:
            plan = dict(plan_id=uuid.uuid4().hex, created_at=utc_now(), **specification)
            write_json(root / 'plan.json', plan, immutable=True)
        for directory in ('jobs', 'logs', 'runs'):
            workspace_path(root / directory).mkdir(exist_ok=True)
        states, active, records, identities = {}, {}, {}, {}
        previous_states = read_json(root / 'state.json').get('jobs', {}) if args.resume and (root / 'state.json').exists() else {}
        inventory = process_inventory()
        for job in jobs:
            record_path = root / 'jobs' / (job.name + '.json')
            identity_path = root / 'jobs' / (job.name + '.process.json')
            record = read_json(record_path) if record_path.exists() else None
            identity = read_json(identity_path) if identity_path.exists() else None
            output = workspace_path(root / 'runs' / job.name)
            if record:
                validate_record(record, plan, job, output)
            state, process = resume_job(job, output, record, inventory, identity)
            if state == 'pending' and previous_states.get(job.name, {}).get('state') == 'failed':
                state = 'failed'
            states[job.name] = dict(state=state)
            if record:
                records[job.name] = record
            if process:
                reserve_process(active, records, job.name, process, record)
                identities[job.name] = identity or dict(pid=process.pid, created=process.created)
                if identity is None:
                    write_json(identity_path, identities[job.name], immutable=True)
            elif state == 'failed':
                states[job.name]['error'] = 'Existing incomplete job has no matching live child; not restarted'
        last_snapshot = last_assignment = 0.0
        gpu_error = None
        while True:
            now = time.monotonic()
            for job in jobs:
                if job.name not in active:
                    continue
                process, child = active[job.name]
                exit_code = child.poll() if child else None
                alive = exit_code is None
                if child is None:
                    try:
                        current = matching_process(records[job.name], process_inventory(), identities[job.name])
                    except ValueError as error:
                        # Keep the device reserved if process ownership becomes ambiguous.
                        states[job.name]['alert'] = str(error)
                        continue
                    alive = current is not None
                if not alive:
                    try:
                        complete = completion(root / 'runs' / job.name, job, records[job.name])
                        if exit_code not in (None, 0):
                            complete = False
                        states[job.name] = dict(state='complete' if complete else 'failed', exit_code=exit_code)
                        if not complete:
                            states[job.name]['error'] = 'Child exited/vanished without successful completion; no retry'
                    except (ValueError, OSError) as error:
                        states[job.name] = dict(state='failed', exit_code=exit_code, error=str(error))
                    states[job.name]['progress'] = progress_snapshot(
                        root / 'runs' / job.name, root / 'logs' / (job.name + '.log'),
                        records[job.name]['created'], args.stall_seconds)
                    del active[job.name]
            if now - last_assignment >= args.poll_interval and gpu_error is None:
                last_assignment = now
                for job in jobs:
                    if states[job.name]['state'] != 'pending' or len(active) >= args.parallel:
                        continue
                    try:
                        # Always refresh immediately before this assignment, including
                        # additional assignments in the same scheduling iteration.
                        devices = query_gpus()
                        allowed = set(selected) if selected is not None else {gpu.index for gpu in devices}
                        if not allowed <= {gpu.index for gpu in devices}:
                            raise ValueError('Selected GPU is absent from the current inventory')
                        gpu = available_gpu(devices, allowed, {records[name]['gpu'] for name in active},
                                            args.max_memory_mib, args.max_utilization)
                    except (OSError, ValueError, subprocess.SubprocessError) as error:
                        gpu_error = str(error)
                        break
                    if gpu is None:
                        break
                    output = workspace_path(root / 'runs' / job.name)
                    record_path = root / 'jobs' / (job.name + '.json')
                    try:
                        if output.exists() or record_path.exists():
                            raise ValueError('Output/launch record appeared concurrently; refusing to launch')
                        if digest(trainer) != plan['script_sha256']:
                            raise ValueError('Training script changed after plan was pinned')
                        if model_source_hashes(jobs) != plan['model_source_sha256']:
                            raise ValueError('Model source changed after plan was pinned')
                        environment, recorded_environment = training_environment(job, gpu.index, args.threads)
                        command = build_command(job, settings, gpu.index)
                        record = dict(plan_id=plan['plan_id'], run_id=uuid.uuid4().hex, job=asdict(job),
                                      output=str(output), command=command, environment=recorded_environment,
                                      device='cuda:0', model_source_sha256=plan['model_source_sha256'],
                                      gpu=gpu.index, gpu_uuid=gpu.uuid, script_sha256=plan['script_sha256'],
                                      created=time.time(), created_at=utc_now(), cwd=str(WORKSPACE))
                        write_json(record_path, record, immutable=True)
                        records[job.name] = record
                        with (root / 'logs' / (job.name + '.log')).open('xb') as log:
                            child = subprocess.Popen(command, cwd=WORKSPACE, env=environment,
                                                     stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                                     start_new_session=True)
                        try:
                            created = psutil.Process(child.pid).create_time()
                        except psutil.Error:
                            created = record['created']
                        process = Process(child.pid, created, tuple(command))
                        reserve_process(active, records, job.name, process, record, child)
                        identity = dict(pid=process.pid, created=process.created)
                        identities[job.name] = identity
                        write_json(root / 'jobs' / (job.name + '.process.json'), identity, immutable=True)
                        states[job.name] = dict(state='running')
                        print(json.dumps(dict(event='launched', name=job.name, pid=child.pid, gpu=gpu.index,
                                              log=str(root / 'logs' / (job.name + '.log')))), flush=True)
                    except (OSError, ValueError, psutil.Error) as error:
                        if job.name in active:
                            states[job.name] = dict(state='running', alert=str(error))
                        else:
                            states[job.name] = dict(state='failed', error=str(error))
            if gpu_error:
                for job in jobs:
                    if states[job.name]['state'] == 'pending':
                        states[job.name] = dict(state='failed', error='GPU query failed: ' + gpu_error)
            done = not active and not any(value['state'] == 'pending' for value in states.values())
            if now - last_snapshot >= SNAPSHOT_SECONDS or done:
                last_snapshot = now
                try:
                    devices = [asdict(gpu) for gpu in query_gpus()] if active or not done else []
                    query_error = None
                except (OSError, ValueError, subprocess.SubprocessError) as error:
                    devices, query_error = [], str(error)
                for job in jobs:
                    if job.name in active:
                        process, _ = active[job.name]
                        states[job.name].update(pid=process.pid, gpu=records[job.name]['gpu'],
                                              progress=progress_snapshot(root / 'runs' / job.name,
                                                                        root / 'logs' / (job.name + '.log'),
                                                                        records[job.name]['created'], args.stall_seconds))
                snapshot = dict(time_utc=utc_now(), launcher_pid=os.getpid(), plan_id=plan['plan_id'],
                                gpus=devices, gpu_error=query_error, jobs=states)
                with (root / 'monitor.jsonl').open('a') as stream:
                    stream.write(json.dumps(snapshot, allow_nan=False) + '\n')
                write_json(root / 'state.json', snapshot)
                print(json.dumps(snapshot, allow_nan=False), flush=True)
            if done:
                return int(any(value['state'] == 'failed' for value in states.values()))
            time.sleep(max(0.05, min(args.poll_interval,
                                    SNAPSHOT_SECONDS - (time.monotonic() - last_snapshot))))
    finally:
        lock.close()


def main():
    try:
        return run(parser().parse_args())
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        print(f'Launcher error: {error}', file=sys.stderr, flush=True)
        return 1
    except KeyboardInterrupt:
        print('Monitor stopped; child sessions were left running. Use --resume.', file=sys.stderr, flush=True)
        return 130


if __name__ == '__main__':
    raise SystemExit(main())
