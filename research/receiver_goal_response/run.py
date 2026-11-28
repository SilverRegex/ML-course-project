"""Run all independent observation-only shards, then score only after they succeed."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('run',type=Path);a=ap.parse_args();a.run.mkdir(parents=True,exist_ok=False)
    if os.getenv('CUDA_VISIBLE_DEVICES')!='':raise ValueError('This study runs on CPU')
    def run(pair):
        w,k=pair
        with (a.run/f'w{w}_{k}.log').open('x') as log:
            subprocess.run([sys.executable,'-Bu',str(HERE/'predict.py'),str(w),str(k),'4',str(a.run)],stdout=log,stderr=subprocess.STDOUT,check=True)
        print('Sealed week/part:',w,k,flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(run,[(w,k) for w in (17,18) for k in range(4)]))
    subprocess.run([sys.executable,'-Bu',str(HERE/'score.py'),str(a.run)],check=True)
