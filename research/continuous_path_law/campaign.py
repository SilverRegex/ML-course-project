"""Monitor only the local three-seed jobs; phase logs are durable before returning."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT/'runtime/continuous_path_law'


def run(stage):
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '6'
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONPATH='.:src:scripts', OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='4', OMP_NUM_THREADS='4', POLARS_MAX_THREADS='1', CUBLAS_WORKSPACE_CONFIG=':4096:8')
    if stage == 'fit':
        assert (HERE/'freeze.json').is_file()
    processes = []
    try:
        for seed in range(3):
            path = OUT/f'{stage}_{seed}.log'
            with path.open('x') as log:
                cmd = ['taskset','-c',f'{96+4*seed}-{99+4*seed}',sys.executable,'-Bu',str(HERE/f'{stage}.py'),str(seed)]
                processes.append(subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env=env))
        with (OUT/f'{stage}_monitor.jsonl').open('x',buffering=1) as log:
            while True:
                states = [proc.poll() for proc in processes]
                disk = sum(path.stat().st_size for base in (OUT,HERE) for path in base.rglob('*') if path.is_file())
                gpu = subprocess.check_output(['nvidia-smi','-i','6','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip()
                lines = [(OUT/f'{stage}_{seed}.log').read_text().splitlines() for seed in range(3)]
                log.write(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),pids=[proc.pid for proc in processes],returncodes=states,
                                          gpu_mib_percent=gpu,owned_bytes=disk,last=[line[-1] if line else '' for line in lines]))+'\n')
                if disk >= 250_000_000 or any(code not in (None,0) for code in states):
                    raise RuntimeError(f'{stage} failed: {states}; owned bytes {disk}; inspect stage logs')
                if all(code == 0 for code in states):
                    break
                if any(time.time()-(OUT/f'{stage}_{seed}.log').stat().st_mtime>300 and states[seed] is None for seed in range(3)):
                    raise RuntimeError(f'Stalled {stage} worker: over five minutes without progress')
                time.sleep(8)
    finally:
        for proc in processes:
            if proc.poll() is None:
                proc.terminate()
        for proc in processes:
            proc.wait()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('fit','predict','score'))
    run(parser.parse_args().stage)
