"""Run sixteen isolated weekly predictors before admitting the label-aware scorer."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime,timezone
import json

HERE=Path(__file__).resolve().parent

def run(dest,workers):
    if not 1<=workers<=16 or os.getenv('CUDA_VISIBLE_DEVICES')!='':raise ValueError('Specify 1–16 CPU workers with GPUs hidden')
    dest.mkdir(parents=True,exist_ok=False);done=[]
    def status(stage,**extra):
        tmp=dest/'status.tmp';tmp.write_text(json.dumps(dict(stage=stage,pid=os.getpid(),sealed=sorted(done),utc=datetime.now(timezone.utc).isoformat(),**extra))+'\n');tmp.replace(dest/'status.json')
    def predict(w):
        with (dest/f'week_{w:02}.log').open('x') as f:subprocess.run([sys.executable,'-Bu',str(HERE/'predict.py'),str(w),str(dest)],stdout=f,stderr=subprocess.STDOUT,check=True)
        return w
    try:
        status('predicting')
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for job in as_completed([pool.submit(predict,w) for w in range(1,17)]):
                done.append(job.result());status('predicting');print(len(done),'/16 complete',flush=True)
        status('scoring');subprocess.run([sys.executable,'-Bu',str(HERE/'score.py'),str(dest)],check=True);status('complete')
    except BaseException as e:status('failed',error=repr(e));raise

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('dest',type=Path);p.add_argument('--workers',type=int,default=8);a=p.parse_args();run(a.dest.resolve(),a.workers)
