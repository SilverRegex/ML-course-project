"""Gate an immutable remote training queue on completed CUDA preflight evidence.

Use only on user-authorized t_a800. Profile memory from every representative
preflight; launch full jobs once, without retrying failed experiments. The
launcher produces ongoing disk logs/resource snapshots after this parent exits.
"""

import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
BASE = Path('/AIRvePFS/dair/zcy-data/nfl-trajectory')
PREFLIGHT = ROOT / 'out/neural/remote_a800_preflight'
RUN_ROOT = ROOT / 'out/neural/remote_a800_full_round'


def main():
    if not ROOT.is_relative_to(BASE / 'releases'):
        raise ValueError('This controller must execute in the authorized remote release')
    deadline = time.monotonic() + 1800
    while True:
        state = json.loads((PREFLIGHT / 'state.json').read_text())
        counts = {status: sum(row['state'] == status for row in state['jobs'].values())
                  for status in ('complete', 'running', 'failed', 'pending')}
        print(json.dumps({'event': 'preflight_gate', 'counts': counts}), flush=True)
        if counts['failed']:
            raise RuntimeError('CUDA preflight failed; inspect retained logs before changing the plan')
        if counts['complete'] == len(state['jobs']):
            break
        if time.monotonic() >= deadline:
            raise TimeoutError('CUDA preflight did not finish within its bounded gate')
        time.sleep(15)
    evidence = []
    peaks = {}
    for name in state['jobs']:
        directory = PREFLIGHT / 'runs' / name
        result = json.loads((directory / 'result.json').read_text())
        conditions = result['conditions']
        args = conditions['arguments']
        status = json.loads((directory / 'status.json').read_text())
        pointer = json.loads((directory / 'training_state/latest.json').read_text())
        epochs = [json.loads(line) for line in (directory / 'epochs.jsonl').read_text().splitlines()]
        if (status['state'] != 'complete' or status['pass'] != 2 or len(epochs) != 2
                or not conditions['smoke_only'] or conditions['gpu_name'] == 'CPU'
                or any(row['skipped_optimizer_steps'] for row in epochs)
                or pointer['completed_pass'] != 2):
            raise ValueError('CUDA preflight status/optimizer contract failed: ' + name)
        for artifact, expected in [('best.pt', result['checkpoint_sha256']),
                                   ('validation_predictions.parquet', result['prediction_sha256'])]:
            with (directory / artifact).open('rb') as stream:
                actual = hashlib.file_digest(stream, 'sha256').hexdigest()
            if actual != expected:
                raise ValueError('Preflight artifact checksum differs: ' + name)
        peak = max(row['peak_gpu_memory_bytes'] for row in epochs)
        if peak <= 0:
            raise ValueError('CUDA preflight missing real peak allocation: ' + name)
        peaks[args['model']] = max(peaks.get(args['model'], 0), peak)
        evidence.append({'name': name, 'model': args['model'], 'precision': args['precision'],
                         'controls': args['controls'], 'peak_gpu_memory_bytes': peak,
                         'optimizer_steps': 4, 'ema_updates_expected': 4,
                         'training_plays': conditions['training_plays'],
                         'validation_plays': conditions['validation_plays'],
                         'checkpoint_sha256': result['checkpoint_sha256'],
                         'prediction_sha256': result['prediction_sha256']})
    cuda_log = BASE / 'logs/generative_cuda_tests.log'
    if '6 passed' not in cuda_log.read_text():
        raise ValueError('Generative CUDA sampler/continuation acceptance did not pass')
    plan = json.loads((ROOT / 'research/remote_a800/training_plan.json').read_text())
    for job in plan['jobs']:
        peak_mib = peaks[job['model']] / (1024 ** 2)
        # Tensor allocation excludes the CUDA context/library workspace; reserve
        # at least 1.5GiB plus a 30% batch/layout margin and round upward.
        measured_minimum = math.ceil((peak_mib * 1.30 + 1536) / 256) * 256
        job['min_free_mib'] = max(2048, measured_minimum)
    plan['profile_policy'] = 'Max measured model-family peak from batch64 preflight *1.30 +1536MiB, rounded up to256MiB; one job per card'
    admission = ROOT / 'out/neural/remote_a800_admission'
    admission.mkdir(parents=True, exist_ok=False)
    plan_path = admission / 'training_plan.json'
    plan_path.write_text(json.dumps(plan, indent=2) + '\n')
    receipt = {'status': 'all_preflight_passed', 'profiles': evidence,
               'gpu_scope': 'All authorized remote cards with sufficient free memory, including busy compute',
               'plan_path': str(plan_path), 'job_count': len(plan['jobs']),
               'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()}
    (admission / 'acceptance.json').write_text(json.dumps(receipt, indent=2) + '\n')
    command = [sys.executable, 'scripts/run_leading_experiments.py', '--plan', str(plan_path),
               '--root', str(RUN_ROOT), '--parallel', '8', '--batch-size', '64',
               '--workers', '0', '--threads', '2', '--max-utilization', '100',
               '--idle-seconds', '0', '--min-free-mib', '2048', '--poll-interval', '15']
    log = BASE / 'logs/full_training_launcher.log'
    with log.open('xb') as stream:
        child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
            stdout=stream, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONUNBUFFERED='1'),
            start_new_session=True)
    receipt.update(launcher_pid=child.pid, command=command, log=str(log))
    (admission / 'launch_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({'event': 'full_training_launched', 'pid': child.pid,
                      'jobs': len(plan['jobs']), 'log': str(log)}), flush=True)


if __name__ == '__main__':
    main()
