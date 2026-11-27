"""Start this admitted t_a800 round once and attach its independent heartbeat monitor."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time

import psutil


ROOT = Path('/AIRvePFS/dair/zcy-data/nfl-trajectory/releases/discovery-56f234f')
OPS = ROOT / 'out/neural/discovery_ops'
RUN = ROOT / 'out/neural/discovery_full'
PYTHON = ROOT / '.venv-neural/bin/python'


def read(path):
    return json.loads(path.read_text())


def publish(name, data):
    with (OPS / name).open('x') as file:
        json.dump(data, file, indent=2, allow_nan=False)
        file.write('\n')
        file.flush()
        os.fsync(file.fileno())


def launch(command, prefix):
    # Never retry after this durable attempt record without reconciling the PID/output.
    publish(prefix + '_intent.json', {'command': command, 'cwd': str(ROOT), 'host': socket.gethostname(),
            'time_utc': datetime.now(timezone.utc).isoformat()})
    with (OPS / (prefix + '.log')).open('xb') as stream:
        child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream,
                                 stderr=subprocess.STDOUT, start_new_session=True)
    receipt = {'pid': child.pid, 'created': psutil.Process(child.pid).create_time(), 'command': command}
    publish(prefix + '_receipt.json', receipt)
    return child, receipt


def main():
    if Path.cwd().resolve() != ROOT or RUN.exists():
        raise RuntimeError('Fresh output in the dedicated remote release required')
    acceptance = read(OPS / 'remote_acceptance.json')
    full = read(OPS / 'full_plan.json')
    source = ROOT / 'research/discovery_20261127_plan.json'
    if (acceptance['source_plan_sha256'] != hashlib.sha256(source.read_bytes()).hexdigest()
            or subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip() != acceptance['training_commit']
            or len(acceptance['profiles']) != 18 or len(full['jobs']) != 18
            or [{k: v for k, v in j.items() if k != 'min_free_mib'} for j in full['jobs']] != read(source)['jobs']
            or [p['name'] for p in acceptance['profiles']] != [j['name'] for j in full['jobs']]
            or not all(p['complete_state_verified'] and p['four_unskipped_optimizer_updates'] for p in acceptance['profiles'])):
        raise ValueError('Full job specification/acceptance does not match the frozen source')
    if shutil.disk_usage(OPS).free < 20 * 2**30:
        raise OSError('Less than 20 GiB free on destination filesystem')
    cmd = [str(PYTHON), '-u', str(ROOT / 'scripts/run_leading_experiments.py'), '--plan', str(OPS / 'full_plan.json'),
           '--root', str(RUN), '--gpus', *map(str, range(8)), '--parallel', '8', '--workers', '2', '--threads', '2',
           '--batch-size', '64', '--max-utilization', '100', '--idle-seconds', '0', '--min-free-mib', '8192',
           '--poll-interval', '5', '--expected-cache-sha256', acceptance['cache_sha256']]
    child, receipt = launch(cmd, 'full_launcher')
    for _ in range(180):
        if child.poll() is not None:
            raise RuntimeError(f'Launcher exited during initialization ({child.returncode})')
        if (RUN / 'plan.json').is_file() and (RUN / 'state.json').is_file():
            state = read(RUN / 'state.json')
            if state['launcher_pid'] != child.pid or state['plan_id'] != read(RUN / 'plan.json')['plan_id']:
                raise ValueError('First heartbeat belongs to a different process/plan')
            break
        time.sleep(1)
    else:
        raise TimeoutError('Launcher has no first heartbeat; inspect without duplicating it')
    publish('watchdog_manifest.json', {'processes': [dict(receipt, plan_id=state['plan_id'], heartbeat=str(RUN / 'state.json'))],
                                       'stale_seconds': 120})
    _, watcher = launch([str(PYTHON), '-u', str(ROOT / 'scripts/discovery_runtime.py'), '--manifest',
                         str(OPS / 'watchdog_manifest.json'), '--output', str(OPS / 'watchdog'), '--interval', '15'], 'watchdog')
    print(json.dumps({'launcher_pid': child.pid, 'watchdog_pid': watcher['pid'], 'plan_id': state['plan_id']}), flush=True)


if __name__ == '__main__':
    main()
