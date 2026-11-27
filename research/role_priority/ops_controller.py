"""Run the signed role experiment using the named frozen launcher, in the same process."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
from unittest.mock import patch

import psutil

# Installed operations copies are run with the immutable training release as cwd.
ROOT = Path.cwd().resolve() if __name__ == '__main__' else Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'research/proxy_targets'))
import queue_after_receiver as gates
from run_next_iteration_after_current import admitted_plan, preflight_plan, queue_counts, verify_complete, verify_queue_identity

launcher = gates.launcher
COMMIT = '02fc567318d972e1f6fc80f32b46b12039db5e4f'
PLAN_HASH = '54ccab4b499337eaf01808516c51bf748072c3aef47a4030cf95f60d1ddfb538'
RELEASE = gates.BASE / 'role-priority-02fc567'
OPS = RELEASE / 'out/neural/discovery_role_priority'
PLAN = Path('research/role_priority/training_plan.json')
RC = gates.RECEIVER / 'receiver_response_ops'
DC = gates.DISCOVERY / 'discovery_full'
PX = gates.RELEASE / 'out/neural/proxy_handoff'
read = gates.read_json


def verify_inputs():
    if (ROOT != RELEASE or socket.gethostname() != gates.HOST or os.environ.get('CUDA_VISIBLE_DEVICES') != ''
            or subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip() != COMMIT
            or subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=no'])
            or gates.digest(ROOT / PLAN) != PLAN_HASH):
        raise ValueError('Wrong host, checkout, controller visibility or signed plan')
    if gates.digest(DC / 'plan.json') != gates.DISCOVERY_PLAN:
        raise ValueError('Discovery immutable schedule changed')
    if gates.digest(gates.RECEIVER.parents[1] / 'research/receiver_response/training_plan.json') != gates.RECEIVER_SPEC:
        raise ValueError('Receiver immutable configuration changed')
    proxy_receipt = read(ROOT / 'research/proxy_targets/remote_handoff.json')['receipt']
    if gates.digest(gates.RELEASE / 'research/proxy_targets/queue_after_receiver.py') != proxy_receipt['controller_sha256']:
        raise ValueError('Unexpected competing proxy controller implementation')


def verify_proxy_barrier(ops):
    """The real role launcher is visible for its entire lifetime, including CPU scoring."""
    current = psutil.Process()
    seen = [p for p in launcher.process_inventory() if p.pid == current.pid]
    if not gates.competing_discovery(seen, PX / 'full'):
        raise ValueError('Role launcher invisible to frozen proxy ownership check')
    proxy = read(PX / 'status.json')['stage']
    if proxy == 'complete':
        return
    # This precondition is checked AFTER our process is visible. An unfinished
    # receiver prevents the proxy from ever having passed its ancestor gate.
    if (proxy != 'waiting_for_completed_queues_and_scores' or read(RC / 'status.json')['stage'] in ('complete', 'failed')
            or any((PX / name).exists() for name in ('preflight_intent.json', 'full_intent.json'))):
        raise RuntimeError('Cannot prove continuous ownership before proxy admission')
    gates.publish(ops / 'proxy_barrier.json', dict(role_command=current.cmdline(), proxy_stage=proxy, pid=current.pid))


def receiver_pins(roster):
    owner, state = read(RC / 'controller_owner.json'), read(RC / 'status.json')
    if (owner['plan_sha256'] != gates.RECEIVER_SPEC or owner['predecessor_plan_sha256'] != gates.DISCOVERY_PLAN
            or state['pid'] != owner['pid'] or state['stage'] == 'failed'):
        raise RuntimeError('Receiver state or ownership failed')
    if not (RC / 'preflight_intent.json').exists() or not (gates.RECEIVER / 'receiver_response_preflight/plan.json').exists():
        if time.time() - (RC / 'status.json').stat().st_mtime > 600:
            raise RuntimeError('Stale receiver reservation heartbeat')
        return None
    intent = read(RC / 'preflight_intent.json')
    pins = {int(i): u for i, u in intent['devices'].items()}
    schedule = read(gates.RECEIVER / 'receiver_response_preflight/plan.json')
    original = read(gates.RECEIVER.parents[1] / 'research/receiver_response/training_plan.json')
    expected = [launcher.job_spec(j) for j in launcher.validate_jobs(preflight_plan(original))]
    if (len(pins) != 2 or len(set(pins.values())) != 2 or any(roster.get(i) != u for i, u in pins.items())
            or set(schedule['gpus']) != pins.keys() or schedule['jobs'] != expected
            or schedule['settings']['root'] != str(gates.RECEIVER / 'receiver_response_preflight')
            or schedule['cache_sha256'] != gates.CACHE):
        raise ValueError('Receiver UUIDs or preflight specification changed')
    return pins


def discovery_reserved(state, plan, age, roster):
    verify_queue_identity(state, plan)
    names = [j['name'] for j in plan['jobs']]
    if plan['plan_id'] != gates.DISCOVERY_ID or len(set(names)) != 18 or plan['cache_sha256'] != gates.CACHE:
        raise ValueError('Wrong discovery portfolio')
    counts = queue_counts(state, names)
    if counts['complete'] != len(names) and age > 600:
        raise RuntimeError('Stale discovery queue')
    if counts['pending']:
        return set(roster)
    busy = [j['gpu'] for j in state['jobs'].values() if j['state'] == 'running']
    if any(type(i) is not int or i not in roster for i in busy) or len(set(busy)) != len(busy):
        raise ValueError('Ambiguous discovery ownership')
    return set(busy)


def live_reserved(plan, roster):
    state = DC / 'state.json'
    return discovery_reserved(read(state), plan, time.time() - state.stat().st_mtime, roster)


def short_plan(full):
    short = preflight_plan(full)
    for row in short['jobs']:
        if 'true_release_after_pass' in row:
            if row['true_release_after_pass'] != 90 or row['name'] != 'preflight_role_shared_true_release':
                raise ValueError('Unexpected signed curriculum')
            row['true_release_after_pass'] = 1
    return short


def confirm_curriculum(rows, boundary):
    if boundary is not None:
        if any((r['training_frame_shift_rate'] != .675 if r['pass'] <= boundary else
                r['training_frame_shift_rate'] != 0) for r in rows):
            raise ValueError('Logged frame shift differs from curriculum')
        if not any(r['pass'] <= boundary for r in rows) or not any(r['pass'] > boundary for r in rows):
            raise ValueError('Missing curriculum phase')


def run_phase(phase, plan, pinned, ancestors, roster, hashes):
    short = phase == 'preflight'
    dest = OPS / phase
    plan_path = OPS / f'{phase}_plan.json'
    gates.publish(plan_path, plan)
    cards = sorted(roster.keys() - pinned.keys())
    if shutil.disk_usage(OPS).free < 20 * 2**30:
        raise OSError('Less than 20 GiB free on training filesystem')
    cmd = gates.launcher_command(plan_path, dest, gates.CACHE)
    cmd[cmd.index('--parallel') + 1] = '3'
    cmd[cmd.index('--workers') + 1] = '0' if short else '2'
    cmd.extend(['--gpus', *map(str, cards)])
    gates.publish(OPS / f'{phase}_intent.json', dict(command=cmd, receiver_pins=pinned, allowed=cards))
    gates.status(OPS, phase + '_running', receiver_pins=pinned, eligible_uuids=[roster[i] for i in cards],
                 launcher_state=str(dest / 'state.json'))
    raw_query, pick = launcher.query_gpus, launcher.job_gpu_candidates

    def inventory():
        devices = raw_query()
        if {d.index: d.uuid for d in devices} != roster:
            raise ValueError('A physical GPU UUID changed')
        return devices

    def select(job, devices, selected, reserved, *args, **kwargs):
        if receiver_pins(roster) != pinned:
            raise ValueError('Receiver pin changed after admission')
        if read(PX / 'status.json')['stage'] not in ('waiting_for_completed_queues_and_scores',
                                                      'waiting_for_discovery_processes_to_exit', 'complete'):
            raise RuntimeError('Competing proxy queue advanced unexpectedly')
        return pick(job, devices, selected, reserved | set(pinned) | live_reserved(ancestors, roster), *args, **kwargs)

    with patch.object(launcher, 'query_gpus', inventory), patch.object(launcher, 'job_gpu_candidates', select):
        if launcher.run(launcher.parser().parse_args(cmd[3:])):
            raise RuntimeError(f'{phase} launcher failed; inspect its per-job logs')
    schedule = read(dest / 'plan.json')
    jobs = launcher.validate_jobs(plan)
    if (schedule['jobs'] != [launcher.job_spec(j) for j in jobs] or schedule['cache_sha256'] != gates.CACHE
            or not gates.completed_queue(dest, schedule, [j.name for j in jobs])):
        raise ValueError('Incomplete phase or unexpected schedule')
    results = []
    for row, job in zip(plan['jobs'], jobs, strict=True):
        run = dest / 'runs' / job.name
        record = read(dest / 'jobs' / (job.name + '.json'))
        launcher.validate_record(record, schedule, job, run)
        if record['gpu'] not in cards or roster[record['gpu']] != record['gpu_uuid'] or not launcher.completion(run, job, record):
            raise ValueError('Training completion or physical assignment unverifiable')
        identity = hashes[job.name.removeprefix('preflight_')]
        conditions = read(run / 'conditions.json')
        if (schedule['job_source_sha256'][job.name] != identity or conditions['git_commit'] != COMMIT
                or conditions['normalization']['contract_sha256'] != gates.NORM
                or conditions['cache_sha256'] != gates.CACHE or conditions['training_identity']['backend'] != 'cuda'):
            raise ValueError('Release/data identity mismatch')
        result = verify_complete(run, row, preflight=short, expected_sources=identity)
        logs = [json.loads(s) for s in (run / 'epochs.jsonl').read_text().splitlines()]
        confirm_curriculum(logs, row.get('true_release_after_pass'))
        target = OPS / 'fixed_pass' / phase / job.name
        target.mkdir(parents=True, exist_ok=False)
        python = str(ROOT / '.venv-neural/bin/python')
        with (target / 'scoring.log').open('xb') as stream:
            for script, args in [('export_discovery_final.py', ['--expected-passes', str(job.epochs), '--output', str(target/'final.pt')]),
                                 ('evaluate_discovery_final.py', ['--checkpoint', str(target/'final.pt'), '--release', str(ROOT),
                                  '--raw-dir', str(gates.DISCOVERY/'discovery_ops/final_scoring/raw'), '--output-dir',
                                  str(target/'evaluation')] + (['--preflight'] if short else []))]:
                subprocess.run([python, str(ROOT/'scripts'/script), '--run', str(run), *args], cwd=ROOT,
                               stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=3600)
        report = gates.verify_replay(target, run, row, COMMIT, preflight=short)
        results.append(dict(result, gpu=record['gpu'], uuid=record['gpu_uuid'], fixed_pass_rmse=report['replay_rmse_yards']))
    gates.publish(OPS / f'{phase}_acceptance.json', results)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('launcher_path', type=Path)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    if args.root != OPS or args.launcher_path != Path(launcher.__file__).resolve():
        raise ValueError('Invalid launcher or queue location')
    verify_inputs()
    with gates.claim(OPS, dict(pid=os.getpid(), commit=COMMIT, command=psutil.Process().cmdline())):
        try:
            verify_proxy_barrier(OPS)
            plan = read(ROOT / PLAN)
            jobs = launcher.validate_jobs(plan)
            roster = {r['index']: r['uuid'] for r in read(ROOT / 'research/discovery_remote_20261127/startup_snapshot.json')['inventory']}
            ancestors = read(DC / 'plan.json')
            while True:
                pins = receiver_pins(roster)
                if pins is not None:
                    break
                gates.status(OPS, 'waiting_for_receiver_uuid_reservation')
                time.sleep(15)
            gates.publish(OPS/'receiver_reservation.json', dict(receiver_pins=pins, utc=gates.datetime.now(gates.timezone.utc).isoformat()))
            hashes = {j.name: launcher.training_source_hashes(ROOT/'scripts/train_leading.py', jobs=[j]) for j in jobs}
            profiles = run_phase('preflight', short_plan(plan), pins, ancestors, roster, hashes)
            verify_inputs()
            run_phase('full', admitted_plan(plan, profiles), pins, ancestors, roster, hashes)
            gates.status(OPS, 'complete', jobs=[j.name for j in jobs])
        except BaseException as error:
            gates.status(OPS, 'failed', error=str(error))
            raise


if __name__ == '__main__':
    main()
