"""Launch the three CPU fits concurrently, heartbeat and stop siblings on an error."""
import os
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
RUN=ROOT/'runtime/all_player_pretraining'

def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('Explicit local CPU execution required')
    jobs={};start=time.monotonic()
    try:
        for arm in ('history','masked_native','ordinary_native'):
            with (RUN/f'{arm}.log').open('x') as log:
                jobs[arm]=subprocess.Popen([sys.executable,'-Bu',str(HERE/'train.py'),arm,'--threads','8'],stdout=log,stderr=subprocess.STDOUT,cwd=ROOT)
        while True:
            status={arm:p.poll() for arm,p in jobs.items()}
            print(f'{time.monotonic()-start:.1f}s {status}',flush=True)
            if any(v not in (None,0) for v in status.values()):raise RuntimeError(f'Fit failed: {status}')
            if all(v==0 for v in status.values()):break
            time.sleep(10)
    finally:
        for p in jobs.values():
            if p.poll() is None:p.terminate()
        for p in jobs.values():p.wait()

if __name__=='__main__': main()
