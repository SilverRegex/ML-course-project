"""Evaluate completed discovery runs at exactly pass 120, sequentially on remote CPU."""
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

RELEASE = Path('/AIRvePFS/dair/zcy-data/nfl-trajectory/releases/discovery-56f234f')
ROUND = RELEASE / 'out/neural/discovery_full'
OPS = RELEASE / 'out/neural/discovery_ops/final_scoring'
PLAN_ID = '6d6964b2a5804a3baca00424fd2717a3'


def read(path):
    return json.loads(path.read_text())


def event(name, **fields):
    print(json.dumps({'time_utc': datetime.now(timezone.utc).isoformat(), 'event': name, **fields}), flush=True)


def score(name, directory, env):
    job = ROUND / 'runs' / name
    path = directory / name
    path.mkdir(exist_ok=False)
    with (path / 'execution.log').open('xb') as log:
        for command in ([sys.executable, str(OPS / 'export_discovery_final.py'), '--run', str(job),
                         '--expected-passes', '120', '--output', str(path / 'final.pt')],
                        [sys.executable, str(OPS / 'evaluate_discovery_final.py'), '--release', str(RELEASE),
                         '--run', str(job), '--raw-dir', str(OPS / 'raw'), '--checkpoint', str(path / 'final.pt'),
                         '--output-dir', str(path / 'evaluation')]):
            log.write((json.dumps(command) + '\n').encode()); log.flush()
            subprocess.run(command, cwd=RELEASE, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=3600)
    if not (path / 'evaluation/final_predictions.parquet').is_file() or not (path / 'evaluation/final_evaluation.json').is_file():
        raise ValueError('Expected keyed predictions and replay evidence')


def main():
    if Path.cwd() != RELEASE or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('Remote CPU-only execution required')
    plan = read(ROUND / 'plan.json')
    jobs = [row['name'] for row in plan['jobs']]
    if plan['plan_id'] != PLAN_ID or len(set(jobs)) != 18:
        raise ValueError('Unexpected training plan')
    lock = (OPS / 'scoring.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    artifacts = OPS / 'full'
    artifacts.mkdir(exist_ok=False)  # Do not retry a crashed or partially published run blindly.
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='2',
               MKL_NUM_THREADS='2', PYTHONPATH=os.pathsep.join(str(RELEASE / d) for d in ('scripts','src')))
    sys.path.insert(0, str(RELEASE / 'scripts'))
    from compare_discovery_finals import read_verified_comparison
    done, failed = set(), {}
    compared = frozenset()
    while True:
        state = read(ROUND / 'state.json')
        if state['plan_id'] != PLAN_ID or set(state['jobs']) != set(jobs):
            raise ValueError('Training heartbeat identity changed')
        if time.time() - (ROUND / 'state.json').stat().st_mtime > 600 and any(
                s['state'] in ('running','pending') for s in state['jobs'].values()):
            raise RuntimeError('Training heartbeat is stale; scorer stopping without touching trainers')
        for name in jobs:
            if name in done or name in failed:
                continue
            status = state['jobs'][name]['state']
            if status == 'failed':
                failed[name] = 'trainer_failed'
                event('trainer_failed', job=name)
            elif status == 'complete':
                try:
                    event('reading_fixed_final', job=name)
                    score(name, artifacts, env)
                except (OSError, ValueError, subprocess.SubprocessError) as exc:
                    failed[name] = str(exc)
                    event('independent_replay_failed', job=name, error=str(exc))
                else:
                    done.add(name)
                    event('independent_replay_complete', job=name)
        if compared != frozenset(done):
            comparison = read_verified_comparison(artifacts, done, jobs)
            comparison['plan_id'] = PLAN_ID
            partial = OPS / 'comparison.partial'
            partial.write_text(json.dumps(comparison, indent=2, allow_nan=False) + '\n')
            partial.replace(OPS / 'comparison.json')
            compared = frozenset(done)
        snapshot = {'time_utc': datetime.now(timezone.utc).isoformat(), 'plan_id': PLAN_ID,
                    'verified': sorted(done), 'failed': failed, 'unresolved': sorted(set(jobs)-done-failed.keys())}
        temp = OPS / 'scoring_status.partial'
        temp.write_text(json.dumps(snapshot, indent=2) + '\n'); temp.replace(OPS / 'scoring_status.json')
        if len(done) + len(failed) == len(jobs):
            return int(bool(failed))
        time.sleep(30)


if __name__ == '__main__':
    sys.exit(main())
