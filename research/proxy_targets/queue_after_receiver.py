"""One-shot t_a800 handoff. Run from the new release with the CLI in --help.

The deterministic release directory and its permanent owner record identify this
campaign across invocations. A failed/interrupted attempt requires manual ledger
and trainer reconciliation. All controller writes stay in this release.
"""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
BASE = Path('/AIRvePFS/dair/zcy-data/nfl-trajectory/releases')
RELEASE = BASE / 'proxy-after-receiver-4e87786'
DISCOVERY = BASE / 'discovery-56f234f/out/neural'
RECEIVER = BASE / 'receiver-response-4e87786/out/neural'
DISCOVERY_ID = '6d6964b2a5804a3baca00424fd2717a3'
DISCOVERY_PLAN = '24a8418bc2ada7848611e44ad253be48e5785225f995003a202201556a365904'
RECEIVER_SPEC = '19acbf858bc223af8fe9463503cb6017e125ca3a7e4d5b83a90de50d3866c736'
RECEIVER_COMMIT = '4e87786e0a015edd08a43a61495c58769069e559'
DISCOVERY_COMMIT = '56f234fe00c0549821d668b38084716544ee59b0'
CACHE = '755699f90f1b62e38429cbd6e354b739fcdd47ce311af89062318cfce372b5dd'
NORM = 'cc08c0d2e8b077ce40793cb8ff8ad2ca22f1ce0c32e56142cb6e6ed7edf90aaf'
SPEC = Path('research/proxy_targets/training_plan.json')
SCREEN = Path('research/proxy_targets/training_game_screen.json')
HOST = 'nb-1501429561391958784-bwprxfytpdz4'

sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src')]
import run_leading_experiments as launcher
from run_next_iteration_after_current import (admitted_plan, digest, launcher_command, preflight_plan,
                                              queue_counts, read_json, verify_complete, verify_queue_identity)


def publish(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def status(ops, stage, **fields):
    value = dict(stage=stage, utc=datetime.now(timezone.utc).isoformat(), **fields)
    launcher.write_json(ops / 'status.json', value)
    print(json.dumps(value, allow_nan=False), flush=True)


def verify_release(root, commit):
    if (root != RELEASE or Path.cwd().resolve() != root or socket.gethostname() != HOST
            or os.environ.get('CUDA_VISIBLE_DEVICES') != '' or not re.fullmatch('[0-9a-f]{40}', commit)):
        raise ValueError('Expected dedicated proxy release on t_a800, full commit and CPU controller')
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=root, text=True).strip()
    if git('rev-parse', 'HEAD') != commit or git('status', '--porcelain', '--untracked-files=no'):
        raise ValueError('Training release differs from the pinned clean commit')
    # Untracked Python modules could shadow the committed model or launcher.
    if git('ls-files', '--others', '--exclude-standard', '--', 'src', 'scripts', 'research/proxy_targets'):
        raise ValueError('Untracked source in proxy release')
    git('ls-files', '--error-unmatch', '--', str(SPEC), str(SCREEN), 'src/nfl_proxy_champion.py',
        'research/proxy_targets/queue_after_receiver.py')


def validate_spec(plan, screen):
    singles = screen['singles_for_trajectory_test']
    if (not isinstance(singles, list) or not 1 <= len(singles) <= 3 or len(set(singles)) != len(singles)
            or any(s not in ('turn', 'brake', 'ball_gap', 'receiver_gap') or
                   screen['results'][s]['qualifies'] is not True for s in singles)):
        raise ValueError('Invalid training-screen singles')
    jobs = launcher.validate_jobs(plan)
    expected = ['none', *singles]
    if [j.name for j in jobs] != ['proxy_' + name for name in expected]:
        raise ValueError('Proxy plan differs from screened singles and matched none control')
    reference = dict(plan['jobs'][0])
    for row, mode in zip(plan['jobs'], expected, strict=True):
        if (row != dict(reference, name='proxy_' + mode, controls={'proxy': mode, 'proxy_weight': .1})
                or row['model'] != 'discovery_champion_proxy' or row['loss'] != 'discovery'
                or (row['epochs'], row['seed'], row['hidden_dim'], row['precision']) != (120, 0, 256, 'float32')
                or row['normalization'] != 'research/discovery_20261127_normalization.json'
                or any(row.get(k) is not None for k in ('limit_train_plays', 'limit_val_plays', 'min_free_mib'))):
            raise ValueError('Unmatched proxy training recipe')
    return jobs


@contextmanager
def claim(ops, owner):
    ops.mkdir(parents=True, exist_ok=True)
    with (ops / 'controller.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        publish(ops / 'owner.json', owner)  # Permanent even after crash or success.
        yield


def completed_queue(directory, plan, names):
    state = read_json(directory / 'state.json')
    verify_queue_identity(state, plan)
    counts = queue_counts(state, names)
    done = counts['complete'] == len(names)
    if not done and time.time() - (directory / 'state.json').stat().st_mtime > 600:
        raise RuntimeError(f'Stale active queue {directory}')
    return done


def verify_replay(folder, run, row, commit, *, preflight=False):
    report = read_json(folder / 'evaluation/final_evaluation.json')
    expected = dict(model=row['model'], controls=row['controls'], epoch=row['epochs'], seed=row['seed'],
                    preflight=preflight, selection='fixed_final_pass', model_kind='ema', evaluation_backend='cpu',
                    training_backend='cuda', training_commit=commit, cache_sha256=CACHE,
                    normalization_contract_sha256=NORM, validation_plays=32 if preflight else 1559,
                    raw_target_rows=1205 if preflight else 62758)
    if any(report.get(k) != v for k, v in expected.items()):
        raise ValueError(f'Fixed-pass replay identity differs for {row["name"]}')
    scores = (report['recorded_final_rmse_yards'], report['replay_rmse_yards'])
    if (not all(type(s) in (float, int) and math.isfinite(s) and s >= 0 for s in scores)
            or report['source_training_state_sha256'] != read_json(run / 'training_state/latest.json')['sha256']
            or report['checkpoint_sha256'] != digest(folder / 'final.pt')
            or report['prediction_sha256'] != digest(folder / 'evaluation/final_predictions.parquet')
            or not math.isclose(*scores, abs_tol=2e-6, rel_tol=0)):
        raise ValueError(f'Fixed-pass replay artifacts or score differ for {row["name"]}')
    return report


def ancestors_ready(discovery=DISCOVERY, receiver=RECEIVER):
    """Only complete queues and both independently scored predecessors release the gate."""
    disc = discovery / 'discovery_full'
    scoring = discovery / 'discovery_ops/final_scoring'
    rc = receiver / 'receiver_response_full'
    ops = receiver / 'receiver_response_ops'
    spec = receiver.parents[1] / 'research/receiver_response/training_plan.json'
    if digest(disc / 'plan.json') != DISCOVERY_PLAN or digest(spec) != RECEIVER_SPEC:
        raise ValueError('Predecessor immutable plan or receiver specification changed')
    plan, pair = read_json(disc / 'plan.json'), read_json(spec)
    rows = plan['jobs']
    names = [row['name'] for row in rows]
    pair_names = [row['name'] for row in pair['jobs']]
    if plan['plan_id'] != DISCOVERY_ID or len(set(names)) != 18 or plan['cache_sha256'] != CACHE:
        raise ValueError('Wrong discovery predecessor')
    owner, rs = read_json(ops / 'controller_owner.json'), read_json(ops / 'status.json')
    if (owner['plan_sha256'] != RECEIVER_SPEC or owner['predecessor_plan_sha256'] != DISCOVERY_PLAN
            or owner['pid'] != rs['pid'] or rs['stage'] == 'failed'):
        raise ValueError('Receiver owner, stage or ancestor mismatch')
    if rs['stage'] != 'complete':
        # The original controller emits a single status for two sequential
        # export/replay pairs. Each of those four subprocesses has a 1h timeout.
        max_age = (4 * 3600 if rs['stage'] == 'full_complete_verifying_fixed_pass' else 0) + 600
        age = time.time() - (ops / 'status.json').stat().st_mtime
        if age > max_age:
            raise RuntimeError(f'Stale receiver status during {rs["stage"]}')
    disc_done = completed_queue(disc, plan, names)
    scoring_state = read_json(scoring / 'scoring_status.json')
    if scoring_state['plan_id'] != DISCOVERY_ID or scoring_state['failed']:
        raise ValueError('Discovery scoring identity or failure')
    if not disc_done or rs['stage'] != 'complete' or scoring_state['unresolved']:
        return False
    if sorted(scoring_state['verified']) != sorted(names) or rs['jobs'] != pair_names:
        raise ValueError('Missing fixed-pass ancestor results')
    schedule = read_json(rc / 'plan.json')
    # The receiver launcher creates its plan ID at dispatch. Bind its dynamic
    # plan to the pinned specification and inspect its terminal state and records.
    jobs = launcher.validate_jobs(schedule)
    for j, row in zip(jobs, pair['jobs'], strict=True):
        if j.min_free_mib is None or j.min_free_mib <= 0:
            raise ValueError('Missing measured receiver admission threshold')
        expected = launcher.validate_jobs([dict(row, min_free_mib=j.min_free_mib)])[0]
        if j != expected:
            raise ValueError('Receiver full queue differs from pinned specification')
    if schedule['settings']['root'] != str(rc) or schedule['cache_sha256'] != CACHE:
        raise ValueError('Receiver queue root or cache changed')
    if not completed_queue(rc, schedule, pair_names):
        raise ValueError('Receiver completion conflicts with launcher state')
    for j, row in zip(jobs, pair['jobs'], strict=True):
        run = rc / 'runs' / j.name
        launcher.validate_record(read_json(rc / 'jobs' / (j.name + '.json')), schedule, j, run)
        verify_replay(ops / j.name, run, row, RECEIVER_COMMIT)
    for row in rows:
        verify_replay(scoring / 'full' / row['name'], disc / 'runs' / row['name'], row, DISCOVERY_COMMIT)
    return True


def requested_devices(inventory, allowlist):
    by_uuid = {d.uuid: d.index for d in inventory}
    if (not allowlist or len(set(allowlist)) != len(allowlist) or len(by_uuid) != len(inventory)
            or len(set(by_uuid.values())) != len(inventory) or not set(allowlist) <= by_uuid.keys()):
        raise ValueError('Requested GPU UUID missing, repeated or ambiguous')
    return {uid: by_uuid[uid] for uid in allowlist}


def competing_discovery(processes, own_output):
    """Inspect trainer/launcher command lines under t_a800 releases, including workers."""
    for process in processes:
        command = process.command
        for script, flag in (('train_leading.py', '--output'), ('run_leading_experiments.py', '--root')):
            if not any(Path(arg).name == script for arg in command[:4]):
                continue
            value = launcher.command_option(command, flag)
            if not value:
                continue
            path = Path(value).resolve()
            if path.is_relative_to(own_output) or not path.is_relative_to(BASE):
                continue
            model = launcher.command_option(command, '--model') or ''
            if (path.is_relative_to(DISCOVERY) or path.is_relative_to(RECEIVER)
                    or model.startswith('discovery_') or 'discovery' in path.name):
                return True
    return False


def run_launcher(plan_path, output, uuids, *, preflight):
    """Use the existing launcher in this process so every admission query checks UUIDs."""
    if shutil.disk_usage(output.parent).free < 20 * 2**30:
        raise OSError('Destination has less than 20 GiB free')
    jobs = launcher.validate_jobs(read_json(plan_path))
    original_query = launcher.query_gpus
    mapping = requested_devices(original_query(), uuids)
    def checked_query():
        if competing_discovery(launcher.process_inventory(), output):
            raise ValueError('Another discovery trainer or launcher is active')
        devices = original_query()
        if requested_devices(devices, uuids) != mapping:
            raise ValueError('GPU UUID mapping changed during scheduling')
        return [d for d in devices if d.uuid in mapping]

    cmd = launcher_command(plan_path, output, CACHE)
    cmd[cmd.index('--parallel') + 1] = str(min(len(jobs), len(mapping)))
    cmd[cmd.index('--workers') + 1] = '0' if preflight else '2'
    cmd.extend(['--gpus', *map(str, mapping.values())])
    args = launcher.parser().parse_args(cmd[3:])
    publish(plan_path.with_name(output.name + '_intent.json'), dict(launcher_argv=cmd, uuid_to_index=mapping))
    launcher.query_gpus = checked_query
    try:
        if launcher.run(args):
            raise RuntimeError(f'{output.name} launcher reported a failed job')
    finally:
        launcher.query_gpus = original_query
    return mapping


def proxy_exposure(run, proxy):
    counts = [json.loads(line)['train_components']['proxy_count']
              for line in (run / 'epochs.jsonl').read_text().splitlines()]
    if (not counts or any(type(c) not in (int, float) or not math.isfinite(c) or c < 0 for c in counts)
            or any(c > 0 for c in counts) != (proxy != 'none')):
        raise ValueError(f'Unexpected proxy_count for {proxy}')
    # Trainer logs each pass's mean count per minibatch, not a sum over rows.
    return {'passes_with_proxy_labels': sum(c > 0 for c in counts),
            'max_pass_mean_proxy_count_per_batch': max(counts)}


def run_phase(root, ops, phase, plan, uuids, commit, pinned_sources, raw):
    preflight = phase == 'preflight'
    plan_path = ops / f'{phase}_plan.json'
    output = ops / phase
    publish(plan_path, plan)
    status(ops, phase + '_running', launcher_state=str(output / 'state.json'))
    mapping = run_launcher(plan_path, output, uuids, preflight=preflight)
    schedule = read_json(output / 'plan.json')
    jobs = launcher.validate_jobs(plan)
    if (schedule['jobs'] != [launcher.job_spec(j) for j in jobs] or schedule['cache_sha256'] != CACHE
            or not completed_queue(output, schedule, [j.name for j in jobs])):
        raise ValueError('Phase queue differs from the complete pinned plan')
    accepted = []
    for j, row in zip(jobs, plan['jobs'], strict=True):
        run = output / 'runs' / j.name
        record = read_json(output / 'jobs' / (j.name + '.json'))
        launcher.validate_record(record, schedule, j, run)
        if mapping.get(record['gpu_uuid']) != record['gpu'] or not launcher.completion(run, j, record):
            raise ValueError(f'Unverified GPU or training completion for {j.name}')
        expected = pinned_sources[row['controls']['proxy']]
        c = read_json(run / 'conditions.json')
        if (c['git_commit'] != commit or c['cache_sha256'] != CACHE or c['normalization']['contract_sha256'] != NORM
                or c['training_identity']['backend'] != 'cuda' or schedule['job_source_sha256'][j.name] != expected):
            raise ValueError(f'Preflight/full release, sources or data mismatch for {j.name}')
        profile = verify_complete(run, row, preflight=preflight, expected_sources=expected)
        profile.update(proxy_exposure(run, row['controls']['proxy']))
        dest = ops / 'replay' / phase / j.name
        dest.mkdir(parents=True, exist_ok=False)
        python = str(root / '.venv-neural/bin/python')
        commands = [[python, str(root / 'scripts/export_discovery_final.py'), '--run', str(run),
                     '--expected-passes', str(j.epochs), '--output', str(dest / 'final.pt')],
                    [python, str(root / 'scripts/evaluate_discovery_final.py'), '--release', str(root),
                     '--run', str(run), '--raw-dir', str(raw), '--checkpoint', str(dest / 'final.pt'),
                     '--output-dir', str(dest / 'evaluation')]]
        if preflight:
            commands[1].append('--preflight')
        with (dest / 'replay.log').open('xb') as stream:
            for cmd in commands:
                subprocess.run(cmd, cwd=root, check=True, timeout=3600, stdout=stream, stderr=subprocess.STDOUT,
                               env=dict(os.environ, CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1',
                                        OMP_NUM_THREADS='2', MKL_NUM_THREADS='2'))
        report = verify_replay(dest, run, row, commit, preflight=preflight)
        accepted.append(dict(profile, gpu_uuid=record['gpu_uuid'], fixed_pass_score=report['replay_rmse_yards'],
                             final_report_sha256=digest(dest / 'evaluation/final_evaluation.json')))
    publish(ops / f'{phase}_acceptance.json', accepted)
    return accepted


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--expected-commit', required=True, help='Full commit of the clean dedicated release')
    parser.add_argument('--gpu-uuids', nargs='+', required=True, help='Physical t_a800 UUIDs authorized for this run')
    args = parser.parse_args(argv)
    verify_release(ROOT, args.expected_commit)
    known = read_json(ROOT / 'research/discovery_remote_20261127/startup_snapshot.json')['inventory']
    allowed = {row['uuid'] for row in known}
    if len(set(args.gpu_uuids)) != len(args.gpu_uuids) or not set(args.gpu_uuids) <= allowed:
        raise ValueError('Choose distinct UUIDs from the recorded t_a800 inventory')
    plan, screen = read_json(ROOT / SPEC), read_json(ROOT / SCREEN)
    jobs = validate_spec(plan, screen)
    ops = ROOT / 'out/neural/proxy_handoff'
    with claim(ops, dict(commit=args.expected_commit, plan_sha256=digest(ROOT / SPEC),
                         screen_sha256=digest(ROOT / SCREEN), pid=os.getpid(), gpu_uuids=args.gpu_uuids)):
        try:
            deadline = time.monotonic() + 7 * 24 * 3600
            while not ancestors_ready():
                if time.monotonic() > deadline:
                    raise TimeoutError('Ancestor handoff did not settle within seven days')
                status(ops, 'waiting_for_completed_queues_and_scores')
                time.sleep(30)
            while competing_discovery(launcher.process_inventory(), ops):
                if time.monotonic() > deadline:
                    raise TimeoutError('A competing discovery process still owns training slots')
                status(ops, 'waiting_for_discovery_processes_to_exit')
                time.sleep(30)
            raw = DISCOVERY / 'discovery_ops/final_scoring/raw'
            verify_release(ROOT, args.expected_commit)
            pinned = {j.controls['proxy']: launcher.training_source_hashes(ROOT / 'scripts/train_leading.py', jobs=[j])
                      for j in jobs}
            profiles = run_phase(ROOT, ops, 'preflight', preflight_plan(plan), args.gpu_uuids,
                                 args.expected_commit, pinned, raw)
            full = admitted_plan(plan, profiles)
            verify_release(ROOT, args.expected_commit)
            run_phase(ROOT, ops, 'full', full, args.gpu_uuids, args.expected_commit, pinned, raw)
            status(ops, 'complete', jobs=[j.name for j in jobs])
        except BaseException as error:
            status(ops, 'failed', error=str(error))
            raise


if __name__ == '__main__':
    main()
