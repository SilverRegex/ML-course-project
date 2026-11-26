"""Explicit incident recovery without modifying frozen training code or records.

Use only after stopping the verified predecessor launcher. A separate immutable
recovery ledger records adoption, one permitted continuation, and quarantine of
uncommitted source directories. Existing trainers are never killed or retuned.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import uuid
import sys

import psutil
import torch


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value, immutable=False):
    path = Path(path)
    data = json.dumps(value, indent=2, allow_nan=False) + '\n'
    if immutable:
        # A failed write must never expose a truncated immutable JSON record.
        temporary = path.with_name(path.name + '.prepare-' + uuid.uuid4().hex)
        try:
            with temporary.open('x') as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            os.link(temporary, path)  # atomic publish, refuses existing target
        finally:
            temporary.unlink(missing_ok=True)
    else:
        temporary = path.with_suffix(path.suffix + '.partial')
        temporary.write_text(data)
        temporary.replace(path)


def utc():
    return datetime.now(timezone.utc).isoformat()


def verified_selection(run):
    """Read and verify one complete pass-boundary state, including its selection."""
    directory = Path(run) / 'training_state'
    pointer = read(directory / 'latest.json')
    state = (directory / pointer['file']).resolve()
    if state.parent != directory.resolve() or digest(state) != pointer['sha256']:
        raise ValueError('Invalid committed state pointer/checksum')
    payload = torch.load(state, map_location='cpu', weights_only=True)
    if payload['completed_pass'] != pointer['completed_pass']:
        raise ValueError('Committed state pass differs from pointer')
    selected = payload.get('selection')
    if not isinstance(selected, dict) or set(selected) != {'best.pt', 'validation_predictions.parquet'}:
        raise ValueError('Missing exact committed selection')
    keep = set()
    for record in selected.values():
        path = (directory / record['file']).resolve()
        if not path.is_relative_to((directory / 'selected').resolve()) or digest(path) != record['sha256']:
            raise ValueError('Committed selected artifact checksum/path mismatch')
        keep.add(path.parent)
    return pointer, payload, keep


def prune_selected(run):
    """Remove only older, unreferenced selections; never current/future writes.

    latest.json advances monotonically. A concurrent trainer can only reference
    its previous selection or a newer one; directories at/after the observed
    committed pass are retained. No top-level artifact or partial file is pruned.
    """
    directory = Path(run) / 'training_state'
    for attempt in range(3):
        before = (directory / 'latest.json').read_bytes()
        try:
            pointer, _, keep = verified_selection(run)
            break
        except (OSError, ValueError):
            # A live trainer may publish a newer pointer then unlink the old
            # state between our reads. Retry only on proven pointer advancement.
            if before == (directory / 'latest.json').read_bytes() or attempt == 2:
                raise
    removed = []
    for path in sorted((directory / 'selected').glob('pass_*')):
        if not path.is_dir() or path.is_symlink():
            continue
        suffix = path.name.removeprefix('pass_')
        if not suffix.isdigit() or int(suffix) >= pointer['completed_pass'] or path.resolve() in keep:
            continue
        size = sum(item.stat().st_size for item in path.rglob('*') if item.is_file())
        shutil.rmtree(path)
        removed.append({'path': str(path), 'bytes': size})
    return removed


def quarantine_uncommitted(root, name, destination):
    """Explicitly preserve an orphan snapshot before a first launch, never reuse it."""
    root, destination = Path(root), Path(destination)
    if (root / 'jobs' / (name + '.json')).exists() or (root / 'runs' / name).exists():
        raise ValueError('Only never-launched snapshots can be quarantined')
    source = root / 'jobs' / (name + '.source')
    if not source.exists():
        return None
    if source.is_symlink() or not source.is_dir():
        raise ValueError('Unexpected orphan snapshot type')
    files = {str(p.relative_to(source)): {'sha256': digest(p), 'bytes': p.stat().st_size}
             for p in source.rglob('*') if p.is_file()}
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / source.name
    if target.exists():
        raise FileExistsError(target)
    source.rename(target)
    return {'source': str(source), 'quarantine': str(target), 'files': files}


def resume_command(record, run):
    pointer, payload, _ = verified_selection(run)
    conditions = read(Path(run) / 'conditions.json')
    if payload['identity'] != conditions.get('training_identity'):
        raise ValueError('Training state identity differs from original conditions')
    command = list(record['command'])
    if '--resume' in command:
        raise ValueError('Original command unexpectedly contains resume')
    # The trainer strictly checks every original source/data/config binding.
    return command + ['--resume'], pointer


def adoption_record(record, recovery):
    """Accept only the exact original command or its logged --resume extension."""
    if recovery is None:
        return record
    expected = record['command'] + (['--resume'] if recovery.get('resumed') else [])
    if recovery.get('command') != expected or recovery.get('gpu') != record['gpu']:
        raise ValueError('Recovery identity changes the original command or GPU')
    return dict(record, command=expected)


def recorded_gpu(devices, record):
    matches = [gpu for gpu in devices if gpu.index == record['gpu']]
    if len(matches) != 1 or matches[0].uuid != record.get('gpu_uuid'):
        raise ValueError('Recorded physical GPU index/UUID changed; explicit reassignment required')
    return matches


def reconcile_launch_intent(record, intent, processes, launcher, environment_reader):
    """Find an exact child after spawn-before-receipt; never spawn from intent.

    An absent child leaves an ambiguous/failed attempt, not permission to retry.
    Creation time and explicit environment bind a newly discovered process to
    the recorded attempt. Multiple unrelated masters remain an error.
    """
    expected = adoption_record(record, intent)
    if (intent.get('output') != record['output'] or
            intent.get('environment') != record['environment'] or
            not isinstance(intent.get('prepared_at'), (int, float))):
        raise ValueError('Launch intent disagrees with original output/environment/time')
    process = launcher.matching_process(expected, processes)
    if process is None:
        return None
    if process.created < intent['prepared_at'] - .01:
        raise ValueError('Discovered process predates launch intent')
    environment = environment_reader(process.pid)
    if any(environment.get(key) != value for key, value in intent['environment'].items()):
        raise ValueError('Discovered process environment differs from launch intent')
    return dict(pid=process.pid, created=process.created, command=expected['command'],
                gpu=record['gpu'], resumed=intent['resumed'], log=intent['log'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--ledger', type=Path, required=True)
    parser.add_argument('--expected-plan-sha256', required=True)
    parser.add_argument('--abort-job', action='append', default=[])
    parser.add_argument('--poll-seconds', type=float, default=15.)
    parser.add_argument('--resume-ledger', action='store_true')
    args = parser.parse_args()
    root, ledger = args.root.resolve(), args.ledger.resolve()
    if not root.is_relative_to(Path('/AIRvePFS/dair/zcy-data/nfl-trajectory/releases')):
        raise ValueError('Recovery root must be an authorized remote release')
    if digest(root / 'plan.json') != args.expected_plan_sha256:
        raise ValueError('Incident plan identity changed')
    ledger.mkdir(parents=True, exist_ok=args.resume_ledger)
    lock = (root / '.launcher.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan = read(root / 'plan.json')
    settings = plan['settings']
    frozen = Path(settings['trainer']).parents[1]
    spec = importlib.util.spec_from_file_location('frozen_launcher', frozen / 'scripts/run_leading_experiments.py')
    import sys
    launcher = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = launcher
    spec.loader.exec_module(launcher)
    jobs = launcher.validate_jobs(plan)
    if not set(args.abort_job) <= {job.name for job in jobs}:
        raise ValueError('Unknown explicitly aborted job')
    if digest(Path(settings['cache']) / 'data.pkl') != plan['cache_sha256']:
        raise ValueError('Incident cache identity changed')
    records, states, active, retries = {}, {}, {}, {}
    original_state = read(root / 'state.json')
    if args.resume_ledger:
        policy = read(ledger / 'recovery_policy.json')
        if policy['plan_sha256'] != args.expected_plan_sha256 or policy['aborted'] != args.abort_job:
            raise ValueError('Recovery policy changed on resume')
    else:
        write(ledger / 'pre_recovery_state.json', original_state, immutable=True)
        write(ledger / 'recovery_policy.json', dict(at_utc=utc(), plan_sha256=args.expected_plan_sha256,
          aborted=args.abort_job, script_sha256=digest(__file__), frozen_source=str(frozen),
          policy='Adopt live jobs; one explicit original-config continuation; quarantine never-launched source; no automatic retries'), immutable=True)

    def event(kind, **values):
        line = json.dumps(dict(at_utc=utc(), event=kind, **values), allow_nan=False)
        try:
            with (ledger / 'events.jsonl').open('a') as stream:
                stream.write(line + '\n')
        except OSError as error:
            print('Event publication failed: ' + str(error), file=sys.stderr, flush=True)
            print(line, flush=True)

    for job in jobs:
        name, run = job.name, root / 'runs' / job.name
        path = root / 'jobs' / (name + '.json')
        record = read(path) if path.exists() else None
        if record:
            launcher.validate_record(record, plan, job, run)
            records[name] = record
            recovery_path = ledger / (name + '.process.json')
            recovery = read(recovery_path) if recovery_path.exists() else None
            intent_path = ledger / (name + '.intent.json')
            intent = read(intent_path) if intent_path.exists() else None
            if recovery is None and intent is not None:
                recovery = reconcile_launch_intent(record, intent, launcher.process_inventory(), launcher,
                                                    lambda pid: psutil.Process(pid).environ())
                if recovery is not None:
                    write(recovery_path, recovery, immutable=True)
                    event('reconciled_spawn_without_receipt', name=name, **recovery)
            identity_path = root / 'jobs' / (name + '.process.json')
            identity = recovery or (read(identity_path) if identity_path.exists() else None)
            inventory = launcher.process_inventory()
            # A dead predecessor PID may have been reused hours later. Never
            # adopt it; only use the saved identity if creation time still agrees.
            if identity is not None and not any(p.pid == identity['pid'] and
                    abs(p.created - identity['created']) < .01 for p in inventory):
                identity = None
            adopted_record = adoption_record(record, recovery)
            process = launcher.matching_process(adopted_record, inventory, identity)
            if process:
                if name in args.abort_job:
                    raise ValueError('Explicitly aborted job is unexpectedly still live')
                active[name] = {'pid': process.pid, 'created': process.created, 'command': adopted_record['command'],
                                'gpu': record['gpu'], 'resumed': bool(recovery and recovery.get('resumed')),
                                'log': recovery.get('log') if recovery else str(root / 'logs' / (name + '.log'))}
                states[name] = dict(state='running', pid=process.pid, gpu=record['gpu'])
                event('adopted_live', name=name, **active[name])
                continue
            if launcher.completion(run, job, record):
                states[name] = dict(state='complete')
                continue
            if name in args.abort_job:
                states[name] = dict(state='failed', error='Explicitly stopped for documented optimizer instability; no automatic retry')
                continue
            if recovery is not None and recovery.get('resumed'):
                states[name] = dict(state='failed', error='Prior explicit recovery exited; retained without retry')
                continue
            if intent is not None:
                states[name] = dict(state='failed', error='Recorded launch intent has no live child or complete result; no duplicate attempt')
                event('unresolved_launch_intent', name=name)
                continue
            if not (run / 'training_state/latest.json').is_file():
                states[name] = dict(state='failed', error='Launch record without live child or complete state; inspect before explicit retry')
                event('unresolved_original_launch', name=name)
                continue
            command, pointer = resume_command(record, run)
            # A failed next save may have created a selected dir but never committed
            # the state. Preserve it out of the trainer's next numbered path.
            selected = run / 'training_state/selected'
            for orphan in selected.glob('pass_*'):
                if orphan.name.removeprefix('pass_').isdigit() and int(orphan.name[5:]) > pointer['completed_pass']:
                    target = ledger / 'uncommitted' / name / orphan.name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    orphan.rename(target)
                    event('quarantined_uncommitted_selection', name=name, source=str(orphan), target=str(target))
            for orphan in (run / 'training_state').glob('pass_*.pt'):
                suffix = orphan.stem.removeprefix('pass_')
                if suffix.isdigit() and int(suffix) > pointer['completed_pass']:
                    target = ledger / 'uncommitted' / name / 'training_state' / orphan.name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    orphan.rename(target)
                    event('quarantined_uncommitted_state', name=name, source=str(orphan), target=str(target))
            # Never remove in-flight files of live trainers; this job is proven dead.
            for partial in run.rglob('*.partial'):
                target = ledger / 'uncommitted' / name / partial.relative_to(run)
                target.parent.mkdir(parents=True, exist_ok=True)
                partial.rename(target)
            retries[name] = (command, pointer)
            states[name] = dict(state='pending', recovery='original-configuration pass-boundary continuation', from_pass=pointer['completed_pass'])
        else:
            if run.exists() or any(launcher.process_targets_output(p, run) for p in launcher.process_inventory()):
                raise ValueError('Unrecorded output/process cannot be recovered automatically')
            quarantined = quarantine_uncommitted(root, name, ledger / 'orphan_sources')
            if quarantined:
                event('quarantined_orphan_source', name=name, **quarantined)
            states[name] = dict(state='pending', recovery='first launch after explicit orphan quarantine')
    if len({value['gpu'] for value in active.values()}) != len(active):
        raise ValueError('Live jobs occupy duplicate owned GPU slots')
    last_pruned = {}
    while True:
        for name, value in list(active.items()):
            recovery_record = ledger / (name + '.process.json')
            if not recovery_record.exists():
                try:
                    write(recovery_record, value, immutable=True)
                except OSError as error:
                    states[name]['publication_error'] = str(error)
            alive = False
            try:
                p = psutil.Process(value['pid'])
                alive = p.status() != psutil.STATUS_ZOMBIE and abs(p.create_time() - value['created']) < .01
                if alive and p.cmdline() != value['command']:
                    raise ValueError('Recovered process command changed')
            except psutil.NoSuchProcess:
                pass
            if not alive:
                job = next(j for j in jobs if j.name == name)
                try:
                    ok = launcher.completion(root / 'runs' / name, job, records[name])
                except (ValueError, OSError) as error:
                    ok = False
                    event('completion_error', name=name, error=str(error))
                states[name] = dict(state='complete' if ok else 'failed', error=None if ok else 'Recovered process exited without complete artifacts; no retry')
                event('exited', name=name, **states[name])
                del active[name]
        for job in jobs:
            name = job.name
            if states[name]['state'] != 'pending':
                continue
            try:
                devices = launcher.query_gpus()
            except (ValueError, OSError, subprocess.SubprocessError) as error:
                event('gpu_query_error', error=str(error))
                break  # Keep monitoring current owned jobs; retry inventory next tick.
            reserved = {value['gpu'] for value in active.values()}
            threshold = job.min_free_mib if job.min_free_mib is not None else 2048
            if name in retries:
                # Preserve original physical GPU selection in the recovery record.
                try:
                    devices = recorded_gpu(devices, records[name])
                except ValueError as error:
                    states[name] = dict(state='failed', error=str(error))
                    event('gpu_identity_changed', name=name, error=str(error))
                    continue
            gpu = launcher.available_gpu(devices, {d.index for d in devices}, reserved,
                                         utilization_limit=100, min_free_mib=threshold)
            if gpu is None:
                continue
            run = root / 'runs' / name
            if name in retries:
                command, pointer = retries[name]
                environment = dict(os.environ, **records[name]['environment'])
                log = ledger / (name + '.resume.log')
                resume_command(records[name], run)  # reverify before launch
            else:
                hashes = plan.get('job_source_sha256', {}).get(name, plan['training_source_sha256'])
                if any(digest(frozen / p) != h for p, h in hashes.items()):
                    raise ValueError('Frozen source differs before first launch')
                snapshot = root / 'jobs' / (name + '.source')
                launcher.create_source_snapshot(snapshot, hashes)
                environment, recorded_environment = launcher.training_environment(job, gpu.index, settings['threads'])
                command = launcher.build_command(job, settings, gpu.index)
                record = dict(plan_id=plan['plan_id'], run_id=uuid.uuid4().hex, job=launcher.job_spec(job),
                              output=str(run), command=command, environment=recorded_environment,
                              device='cuda:0', model_source_sha256=plan['model_source_sha256'],
                              gpu=gpu.index, gpu_uuid=gpu.uuid, script_sha256=plan['script_sha256'],
                              created=time.time(), created_at=utc(), cwd=str(frozen),
                              training_source_sha256=hashes, source_snapshot=str(snapshot))
                write(root / 'jobs' / (name + '.json'), record, immutable=True)
                records[name] = record
                log = root / 'logs' / (name + '.log')
            intent = dict(prepared_at=time.time(), command=command, gpu=gpu.index,
                          resumed=name in retries, output=str(run),
                          environment=records[name]['environment'], log=str(log))
            try:
                # Commit intent before touching the log or creating any child.
                receipt = ledger / (name + '.process.json')
                if name in retries and receipt.exists():
                    prior = read(receipt)
                    if prior.get('resumed'):
                        raise ValueError('A continuation was already recorded; no duplicate launch')
                    receipt.rename(ledger / (name + '.original_process.json'))
                write(ledger / (name + '.intent.json'), intent, immutable=True)
                with log.open('xb') as stream:
                    child = subprocess.Popen(command, cwd=frozen, env=environment, stdout=stream,
                                             stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
            except OSError as error:
                states[name] = dict(state='failed', error='Launch preparation/spawn failed: ' + str(error))
                event('launch_attempt_failed', name=name, error=str(error))
                continue
            info = dict(pid=child.pid, created=psutil.Process(child.pid).create_time(), command=command,
                        gpu=gpu.index, resumed=name in retries, log=str(log))
            active[name] = info
            states[name] = dict(state='running', pid=child.pid, gpu=gpu.index, recovery=name in retries)
            # Once a child exists, never lose its in-memory reservation because
            # publication failed. A later tick can republish the process identity.
            try:
                write(ledger / (name + '.process.json'), info, immutable=True)
            except OSError as error:
                states[name]['publication_error'] = str(error)
            if name not in retries:
                try:
                    write(root / 'jobs' / (name + '.process.json'), dict(pid=info['pid'], created=info['created']), immutable=True)
                except OSError as error:
                    states[name]['publication_error'] = str(error)
            event('launched_recovery' if name in retries else 'first_launch', name=name, **info)
        for job in jobs:
            run = root / 'runs' / job.name
            pointer = run / 'training_state/latest.json'
            if pointer.is_file():
                # Avoid reloading all optimizer tensors on every polling tick.
                checksum = digest(pointer)
                if last_pruned.get(job.name) != checksum:
                    try:
                        removed = prune_selected(run)
                        last_pruned[job.name] = checksum
                        if removed:
                            event('pruned_old_selection', name=job.name, removed=removed)
                    except (ValueError, OSError) as error:
                        states[job.name]['retention_error'] = str(error)
                        event('retention_error', name=job.name, error=str(error))
            if job.name in active:
                value = active[job.name]
                log = Path(value.get('log', str(root / 'logs' / (job.name + '.log'))))
                states[job.name]['progress'] = launcher.progress_snapshot(run, log, value['created'], 900.)
        snapshot = dict(time_utc=utc(), launcher_pid=os.getpid(), plan_id=plan['plan_id'], jobs=states,
                        recovery_ledger=str(ledger), resource_policy={'one_owned_job_per_gpu': True, 'max_utilization': 100})
        try:
            write(root / 'state.json', snapshot)
            write(ledger / 'state.json', snapshot)
        except OSError as error:
            event('state_publication_error', error=str(error))
        print(json.dumps(dict(at_utc=utc(), counts=dict(Counter(v['state'] for v in states.values())),
                              active={n: v['gpu'] for n, v in active.items()})), flush=True)
        if not active and not any(v['state'] == 'pending' for v in states.values()):
            if any(v['state'] == 'failed' for v in states.values()):
                raise SystemExit(1)
            break
        time.sleep(args.poll_seconds)


if __name__ == '__main__':
    main()
