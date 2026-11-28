"""Run sixteen observation-only inference shards and score only after all have sealed."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import os
import subprocess
import sys
import threading

HERE = Path(__file__).resolve().parent


def run(dest, workers):
    if not 1 <= workers <= 16 or os.getenv('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('Use 1–16 CPU workers with CUDA hidden')
    dest.mkdir(parents=True, exist_ok=False); lock=threading.Lock(); done=[]
    def status(stage, **extra):
        tmp=dest/'status.tmp'; tmp.write_text(json.dumps(dict(stage=stage, pid=os.getpid(), sealed_weeks=sorted(done), utc=datetime.now(timezone.utc).isoformat(), **extra), indent=2)+'\n'); tmp.replace(dest/'status.json')
    def shard(w):
        with (dest/f'week_{w:02}.log').open('x') as log:
            subprocess.run([sys.executable,'-Bu',str(HERE/'predict.py'),str(w),str(dest)],check=True,stdout=log,stderr=subprocess.STDOUT)
        with lock:
            done.append(w);status('predicting');print(f'{len(done)}/16 weeks sealed',flush=True)
    try:
        status('predicting')
        with ThreadPoolExecutor(max_workers=workers) as pool:list(pool.map(shard,range(1,17)))
        status('scoring');subprocess.run([sys.executable,'-Bu',str(HERE/'score.py'),str(dest)],check=True)
        status('complete')
    except BaseException as e:
        status('failed',error=str(e));raise

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('dest',type=Path);ap.add_argument('--workers',type=int,default=8);args=ap.parse_args();run(args.dest.resolve(),args.workers)
