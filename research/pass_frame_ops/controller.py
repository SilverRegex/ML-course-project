"""One-shot pass-frame campaign. The frozen common launcher owns all trainers."""
import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from unittest.mock import patch

import psutil

ROOT = Path(__file__).resolve().parents[2]
SPEC = Path('research/pass_frame_registry')
FULL, SHORT = SPEC / 'training_plan.json', SPEC / 'preflight_plan.json'
sys.path[:0] = [str(ROOT / 'research/proxy_targets'), str(ROOT / 'scripts'), str(ROOT / 'src')]
import queue_after_receiver as prior
from run_next_iteration_after_current import admitted_plan, load_training_state, verify_complete

launcher = prior.launcher
read, digest = prior.read_json, prior.digest
BASE = prior.BASE
ROLE = BASE / 'role-priority-02fc567/out/neural/discovery_role_priority'
PROXY = prior.RELEASE / 'out/neural/proxy_handoff'
RECEIVER = prior.RECEIVER / 'receiver_response_ops'
DISCOVERY = prior.DISCOVERY / 'discovery_ops/final_scoring'
OPS = ROOT / 'out/neural/pass_frame_pair'
NAMES = ('pass_frame_pass', 'pass_frame_field')
CPU_ENV = dict(CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='2',
               MKL_NUM_THREADS='2', PYTHONDONTWRITEBYTECODE='1', PYTHONHASHSEED='0')


def plans():
    full, short = read(ROOT / FULL), read(ROOT / SHORT)
    jobs, gates = launcher.validate_jobs(full), launcher.validate_jobs(short)
    if ([j.name for j in jobs] != list(NAMES) or len(gates) != 2 or
            full.get('cache_sha256') != prior.CACHE or short.get('cache_sha256') != prior.CACHE):
        raise ValueError('Expected the committed pair and shared cache')
    for j, g, frame in zip(jobs, gates, ('pass', 'field'), strict=True):
        if (j != replace(jobs[0], name=j.name, controls={'frame': frame}) or
                (j.model, j.loss, j.epochs, j.seed, j.precision, j.ema_start) !=
                ('discovery_pass_frame', 'discovery', 120, 0, 'float32', 30) or
                j.limit_train_plays is not None or j.limit_val_plays is not None or
                g != replace(j, epochs=2, ema_start=0, limit_train_plays=128, limit_val_plays=32)):
            raise ValueError(f'Unmatched field/pass recipe or preflight: {j.name}')
    return full, short


def check_cpu(receipt, commit, closure):
    if (receipt['preflight_plan_sha256'] != digest(ROOT / SHORT) or
            receipt['training_plan_sha256'] != digest(ROOT / FULL) or receipt['batch_size'] != 64 or
            [r['job'] for r in receipt['jobs']] != list(NAMES)):
        raise ValueError('CPU evidence does not match release plans')
    for row, frame in zip(receipt['jobs'], ('pass', 'field'), strict=True):
        e = row['evaluation']
        if (row['optimizer_updates'] != 4 or row['train_plays'] != 128 or
                e['training_source_sha256'] != closure or e['training_commit'] != commit or
                e['model'] != 'discovery_pass_frame' or e['controls'] != {'frame': frame} or
                (e['training_backend'], e['evaluation_backend'], e['selection'], e['model_kind'],
                 e['epoch'], e['raw_target_rows'], e['validation_plays'], e['normalization_contract_sha256'],
                 e['cache_sha256']) != ('cpu', 'cpu', 'fixed_final_pass', 'ema', 2, 1205, 32, prior.NORM, prior.CACHE) or
                not math.isclose(e['replay_rmse_yards'], e['recorded_final_rmse_yards'], rel_tol=0, abs_tol=2e-6)):
            raise ValueError('CPU trainer and fixed-pass replay evidence differs: ' + row['job'])
    a, b = receipt['jobs']
    if (a['parameters'] != b['parameters'] or any(a['evaluation'][k] != b['evaluation'][k]
            for k in ('run_split_sha256', 'raw_target_sha256', 'batch_size', 'seed'))):
        raise ValueError('CPU arms differ in capacity, split, raw targets or recipe')


def pin_checkout(commit):
    output = lambda *a: subprocess.check_output(['git', *a], cwd=ROOT, text=True).strip()
    if (ROOT != BASE / ('pass-frame-' + commit) or socket.gethostname() != prior.HOST or
            os.environ.get('CUDA_VISIBLE_DEVICES') != '' or output('rev-parse', 'HEAD') != commit or
            output('status', '--porcelain', '--untracked-files=no') or
            output('ls-files', '--others', '--exclude-standard', '--', 'src', 'scripts', str(SPEC),
                   'research/pass_frame_ops', 'research/proxy_targets')):
        raise ValueError('Invalid host, visible CUDA devices or changed frozen checkout')


def prior_stage(directory, expected, processes):
    receipt_name = 'controller_owner.json' if directory == RECEIVER else (
        'deployment_receipt.json' if directory == ROLE else 'launch_receipt.json')
    owner = read(directory / receipt_name)
    if any(owner.get(k) != expected[k] for k in ('pid', 'created', 'command', 'plan_sha256')):
        raise ValueError('Unexpected controller owner: ' + str(directory))
    status = read(directory / 'status.json')
    if status['stage'] == 'failed':
        raise RuntimeError(f'Predecessor failed at {directory}: {status}')
    ids = [p for p in processes if p.pid == owner['pid'] and abs(p.created-owner['created']) < .01]
    if ids and list(ids[0].command) != owner['command']:
        raise ValueError('Predecessor process command changed')
    if status['stage'] != 'complete' and not ids:
        raise RuntimeError('Unsettled predecessor has lost its controller: ' + str(directory))
    return status['stage'], bool(ids)


def prior_owners():
    rc = read(ROOT / 'research/receiver_response/launch_receipt.json')
    return {ROLE: read(ROOT/'research/role_priority/ops_remote_receipt.json')['receipt'],
            PROXY: read(ROOT/'research/proxy_targets/remote_handoff.json')['receipt'],
            RECEIVER: dict(rc, created=rc['process_created'], plan_sha256=prior.RECEIVER_SPEC)}


def other_launchers(processes, own_root):
    # Existing trainers may outlive a launcher. An output under the project
    # release root also catches non-discovery comparison jobs, regardless of PID namespace in nvidia-smi.
    found = set()
    for p in processes:
        for script, opt in [('train_leading.py', '--output'), ('run_leading_experiments.py', '--root')]:
            if any(Path(a).name == script for a in p.command[:4]):
                path = launcher.command_option(p.command, opt)
                if path and Path(path).is_absolute():
                    root = Path(path).resolve()
                    if root.is_relative_to(BASE) and not root.is_relative_to(own_root):
                        found.add(str(root))
    return sorted(found)


def wait_for_release(owners):
    started = time.monotonic()
    last_alert = started
    while True:
        processes = launcher.process_inventory()
        states = {str(d): prior_stage(d, owner, processes) for d, owner in owners.items()}
        other = other_launchers(processes, OPS)
        if all(stage == 'complete' and not alive for stage, alive in states.values()) and not other:
            if not prior.ancestors_ready():
                raise RuntimeError('Terminal controller receipts conflict with discovery or receiver verification')
            for d in (ROLE, PROXY):
                schedule = read(d / 'full/plan.json')
                spec_path = d.parents[2] / ('research/role_priority/training_plan.json' if d == ROLE else
                                             'research/proxy_targets/training_plan.json')
                expected = [row['name'] for row in read(spec_path)['jobs']]
                if (digest(spec_path) != owners[d]['plan_sha256'] or
                        read(d/'status.json')['jobs'] != expected or
                        [r['name'] for r in read(d/'full_acceptance.json')] != expected or
                        schedule['settings']['root'] != str(d/'full') or schedule['cache_sha256'] != prior.CACHE or
                        not prior.completed_queue(d/'full', schedule, expected)):
                    raise ValueError('Unverified predecessor completion: ' + str(d))
            return
        if time.monotonic() - last_alert >= 3600:
            alert('waiting', f'Reservations still held after {(time.monotonic()-started)/3600:.1f} hours: {states}')
            last_alert = time.monotonic()
        prior.status(OPS, 'waiting_for_reservations', controllers=states, competing_paths=other)
        time.sleep(30)


def validate_inventory(devices, roster):
    if len(devices) != len(roster) or {d.index: d.uuid for d in devices} != roster:
        raise ValueError('A physical GPU is missing, duplicated or remapped')
    return devices


def epoch_checks(rows, job):
    if len(rows) != job.epochs:
        raise ValueError('Incomplete pass ledger')
    for i, row in enumerate(rows, 1):
        fields = [row['train_loss'], row['validation_rmse_yards'], *row['train_components'].values()]
        if (row['pass'] != i or row['total_passes'] != job.epochs or row['skipped_optimizer_steps'] or
                row['evaluated_model'] != ('ema' if i > job.ema_start else 'live') or
                'position_loss' not in row['train_components'] or not all(math.isfinite(v) for v in fields) or
                type(row['peak_gpu_memory_bytes']) is not int or row['peak_gpu_memory_bytes'] <= 0):
            raise ValueError(f'Invalid objective/update/memory/selection evidence in {job.name}, pass {i}')
    return max(row['peak_gpu_memory_bytes'] for row in rows)


def replay(run, dest, row, commit, short):
    dest.mkdir(parents=True, exist_ok=False)
    raw = DISCOVERY / 'raw'
    cmds = [[sys.executable, str(ROOT/'scripts/export_discovery_final.py'), '--expected-passes', str(row['epochs']),
             '--output', str(dest/'final.pt'), '--run', str(run)],
            [sys.executable, str(ROOT/'scripts/evaluate_discovery_final.py'), '--release', str(ROOT),
             '--checkpoint', str(dest/'final.pt'), '--raw-dir', str(raw), '--run', str(run),
             '--output-dir', str(dest/'evaluation'), '--threads', '2'] + (['--preflight'] if short else [])]
    with (dest/'scoring.log').open('x') as log:
        for cmd in cmds:
            print(json.dumps(cmd), file=log, flush=True)
            subprocess.run(cmd, env=dict(os.environ, **CPU_ENV), cwd=ROOT, check=True, timeout=3600,
                           stdout=log, stderr=subprocess.STDOUT)
    return prior.verify_replay(dest, run, row, commit, preflight=short)


def alert(phase, message):
    entry = dict(utc=datetime.now(timezone.utc).isoformat(), phase=phase, message=message)
    with (OPS/'alerts.jsonl').open('a') as stream:
        print(json.dumps(entry), file=stream, flush=True)
    print(json.dumps(entry), flush=True)


def run_phase(phase, plan, commit, closure, roster):
    from shutil import disk_usage
    short = phase == 'preflight'
    dest = OPS / phase
    pp = OPS / (phase + '_plan.json')
    prior.publish(pp, plan)
    cmd = prior.launcher_command(pp, dest, prior.CACHE)
    cmd[cmd.index('--parallel') + 1] = '2'
    cmd[cmd.index('--workers') + 1] = '0' if short else '2'
    cmd.extend(['--gpus', *map(str, sorted(roster))])
    if disk_usage(OPS).free < 20 * 2**30:
        raise OSError('Less than 20 GiB of free output space')
    prior.publish(OPS / (phase+'_intent.json'), dict(commit=commit, launcher_command=cmd, devices=roster,
                  training_sources=closure, phase_plan_sha256=digest(pp)))
    prior.status(OPS, phase+'_running', queue=str(dest/'state.json'))
    raw_query, select, publish_state = launcher.query_gpus, launcher.job_gpu_candidates, launcher.write_json
    emitted = set()
    waiting_since = {}

    def checked_select(job, devices, selected, reserved, *args, **kwargs):
        competing = other_launchers(launcher.process_inventory(), OPS)
        if competing:
            notice = 'Waiting for competing project ownership: ' + ', '.join(competing)
            if notice not in emitted:
                alert(phase, notice)
                emitted.add(notice)
            return None
        gpu = select(job, devices, selected, reserved, *args, **kwargs)
        if gpu is None:
            now = time.monotonic()
            if now - waiting_since.setdefault(job.name, now) >= 600:
                free = {d.index: d.free_mib for d in devices if d.index in selected and d.index not in reserved}
                alert(phase, f'{job.name} waiting for {job.min_free_mib} MiB; unreserved free MiB {free}')
                waiting_since[job.name] = now
        return gpu

    def write_state(path, obj, **kwargs):
        if Path(path) == dest/'state.json':
            messages = [(name, msg) for name, j in obj['jobs'].items() for msg in
                        [j.get('alert'), j.get('error'), *j.get('progress', {}).get('alerts', []),
                         *j.get('progress', {}).get('errors', [])] if msg]
            if obj.get('gpu_error'):
                messages.append(('inventory', obj['gpu_error']))
            for name, msg in messages:
                if (name, msg) not in emitted:
                    alert(phase, f'{name}: {msg}')
                    emitted.add((name, msg))
        return publish_state(path, obj, **kwargs)

    with patch.object(launcher, 'query_gpus', lambda: validate_inventory(raw_query(), roster)), \
         patch.object(launcher, 'job_gpu_candidates', checked_select), patch.object(launcher, 'write_json', write_state):
        if launcher.run(launcher.parser().parse_args(cmd[3:])):
            raise RuntimeError(phase + ' launcher reported failed jobs')
    schedule = read(dest/'plan.json')
    jobs = launcher.validate_jobs(plan)
    if (schedule['jobs'] != [launcher.job_spec(j) for j in jobs] or schedule['cache_sha256'] != prior.CACHE or
            not prior.completed_queue(dest, schedule, [j.name for j in jobs])):
        raise ValueError('Schedule or completion differs from frozen plan')
    results = []
    for job, row in zip(jobs, plan['jobs'], strict=True):
        run = dest/'runs'/job.name
        record = read(dest/'jobs'/(job.name+'.json'))
        launcher.validate_record(record, schedule, job, run)
        if record['gpu_uuid'] != roster[record['gpu']] or not launcher.completion(run, job, record):
            raise ValueError('GPU or finished artifacts differ from launcher receipt')
        c = read(run/'conditions.json')
        updates = [json.loads(s) for s in (run/'epochs.jsonl').read_text().splitlines()]
        peak = epoch_checks(updates, job)
        if (schedule['job_source_sha256'][job.name] != closure or c['training_identity']['source_sha256'] != closure or
                c['git_commit'] != commit or c['normalization']['contract_sha256'] != prior.NORM or
                c['training_identity']['backend'] != 'cuda' or c['cache_sha256'] != prior.CACHE or
                c['training_plays'] != (128 if short else 12544) or c['validation_plays'] != (32 if short else 1559) or
                c['arguments']['batch_size'] != 64 or c['smoke_only'] != short or c != read(run/'result.json')['conditions']):
            raise ValueError('Training source, data or release changed')
        # Generic discovery smoke helper assumes EMA=.9. This pair explicitly uses .9995 at both budgets.
        if short:
            state = load_training_state(run/'training_state/latest.json', c['training_identity'])
            if state['completed_pass'] != 2 or state['ema']['updates'] != 4 or state['ema']['decay'] != job.ema_decay:
                raise ValueError('Short run lacks four EMA updates with the matched decay')
            steps = {float(v['step']) for v in state['optimizer_state']['state'].values() if 'step' in v}
            if steps != {4.0}:
                raise ValueError('Expected four confirmed optimizer updates')
            del state
        else:
            verify_complete(run, row)
        target = OPS/'replay'/phase/job.name
        evaluation = replay(run, target, row, commit, short)
        results.append(dict(name=job.name, model=job.model, peak_gpu_memory_bytes=peak,
                            parameter_count=c['parameter_count'], score=evaluation['replay_rmse_yards'],
                            rows=evaluation['raw_target_rows'], split=evaluation['run_split_sha256'],
                            raw_sha256=evaluation['raw_target_sha256'], report_sha256=digest(target/'evaluation/final_evaluation.json')))
    if any(results[0][k] != results[1][k] for k in ('parameter_count', 'rows', 'raw_sha256', 'split')):
        raise ValueError('Matched pair differs in capacity or score population')
    prior.publish(OPS/(phase+'_acceptance.json'), results)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--commit', required=True)
    parser.add_argument('--check-local-receipt', type=Path)
    args = parser.parse_args()
    if args.check_local_receipt:
        if (os.environ.get('CUDA_VISIBLE_DEVICES') != '' or
                subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip() != args.commit):
            raise ValueError('Invalid local CPU release')
        full, _ = plans()
        closure = launcher.training_source_hashes(ROOT/'scripts/train_leading.py', jobs=launcher.validate_jobs(full))
        check_cpu(read(args.check_local_receipt), args.commit, closure)
        return
    pin_checkout(args.commit)
    with prior.claim(OPS, dict(commit=args.commit, pid=os.getpid(), created=psutil.Process().create_time(),
                               command=psutil.Process().cmdline())):
        try:
            full, short = plans()
            jobs = launcher.validate_jobs(full)
            closure = launcher.training_source_hashes(ROOT/'scripts/train_leading.py', jobs=jobs)
            if 'src/nfl_pass_frame.py' not in closure:
                raise ValueError('Frame model missing from launcher source dependency closure')
            if digest(OPS/'local_cpu.json') != read(OPS/'start_intent.json')['local_cpu_sha256']:
                raise ValueError('Transported CPU receipt differs from the deployment intent')
            receipt = read(OPS/'local_cpu.json')
            check_cpu(receipt, args.commit, closure)
            prior.status(OPS, 'checking_reservations')
            wait_for_release(prior_owners())
            roster = {g['index']:g['uuid'] for g in read(ROOT/'research/discovery_remote_20261127/startup_snapshot.json')['inventory']}
            short = dict(short, jobs=[dict(j, min_free_mib=8192) for j in short['jobs']])
            pin_checkout(args.commit)
            peaks = run_phase('preflight', short, args.commit, closure, roster)
            pin_checkout(args.commit)
            results = run_phase('full', admitted_plan(full, peaks), args.commit, closure, roster)
            prior.status(OPS, 'complete', fixed_pass=120, jobs=[r['name'] for r in results],
                         field_minus_pass_rmse_yards=results[1]['score']-results[0]['score'])
        except BaseException as error:
            alert('controller', repr(error))
            prior.status(OPS, 'failed', error=repr(error))
            raise


if __name__ == '__main__':
    main()
