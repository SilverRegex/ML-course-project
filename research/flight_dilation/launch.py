"""Start both single-process CPU fits concurrently and persist their command lines and logs."""
import json
import os
from pathlib import Path
import subprocess
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]; RUN=ROOT/'runtime/flight_dilation'


def main():
    RUN.mkdir(exist_ok=True,parents=True)
    if any((RUN/n).exists() for n in ('real','dilated','launch.json')):raise FileExistsError('Existing experiment in output directory')
    jobs={};env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'8','MKL_NUM_THREADS':'8','OPENBLAS_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}
    for arm,affinity in [('real','20-33'),('dilated','60-73')]:
        cmd=['taskset','-c',affinity,'.venv-neural/bin/python','-u','research/flight_dilation/train.py','--arm',arm,'--threads','8','--output',f'runtime/flight_dilation/{arm}']
        log=RUN/f'{arm}.log'
        with log.open('x') as stream:p=subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        jobs[arm]=dict(pid=p.pid,command=cmd,started_unix=time.time(),log=str(log.relative_to(ROOT)),start_ticks=Path(f'/proc/{p.pid}/stat').read_text().split()[21])
    (RUN/'launch.json').write_text(json.dumps(jobs,indent=2)+'\n');print(json.dumps(jobs))


if __name__=='__main__':main()
