"""Run and monitor the two fixed-budget jobs locally, and release heads only after completion."""
import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]


def write(name,data):
    path=HERE/name;temp=path.with_suffix('.tmp');temp.write_text(json.dumps(data,indent=2)+'\n');temp.replace(path)


def run(jobs,phase):
    active=[]
    for label,command,card in jobs:
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=card,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
        path=HERE/'logs'/(label+'.log')
        with path.open('x') as log: proc=subprocess.Popen([sys.executable,'-u',*command],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        active.append((label,proc,path));print(f'{label}: PID {proc.pid}, {path}',flush=True)
    write(phase+'_start.json',dict(supervisor=os.getpid(),local_time=datetime.datetime.now().astimezone().isoformat(),jobs={n:p.pid for n,p,_ in active}))
    while True:
        size=int(subprocess.check_output(['du','-sb',HERE]).split()[0]);free=shutil.disk_usage(HERE).free
        state={label:dict(pid=proc.pid,exit=proc.poll(),seconds_since_log=round(time.time()-path.stat().st_mtime)) for label,proc,path in active}
        failures=[k for k,v in state.items() if v['exit'] not in (None,0)];stalled=[k for k,v in state.items() if v['exit'] is None and v['seconds_since_log']>300]
        record=dict(time=datetime.datetime.now().astimezone().isoformat(),phase=phase,states=state,study_bytes=size,filesystem_free=free,failures=failures,stalled=stalled)
        write('monitor.json',record)
        with (HERE/'logs/heartbeat.jsonl').open('a') as log: log.write(json.dumps(record)+'\n')
        if failures or stalled or free<400_000_000 or size>480_000_000: write('alert.json',record)
        if size>=490_000_000:
            for _,proc,_ in active:
                if proc.poll() is None:proc.terminate()
            raise RuntimeError('Approaching hard experiment disk budget')
        if all(v['exit'] is not None for v in state.values()):
            if failures: raise RuntimeError(f'{phase} failed: {failures}')
            return
        time.sleep(15)


if __name__=='__main__':
    run([(f'admission_{backend}_{seed}',[HERE/'release/train.py',str(seed),backend,'admission'],card) for backend,seed,card in [('cpu',0,''),('cuda',0,'4'),('cuda',1,'5')]],'admission')
    run([(f'full_cuda_{seed}',[HERE/'release/train.py',str(seed),'cuda','full'],str(4+seed)) for seed in (0,1)],'training')
    for seed in (0,1):
        report=json.loads((HERE/f'runs/full_cuda_{seed}/complete.json').read_text());assert report['epoch']==120 and report['cumulative_updates']==23520
    for stage in ('corridor','energy','predict'):
        run([(f'{stage}_{seed}',[HERE/'heads.py',stage,str(seed)],'') for seed in (0,1)],stage)
    run([('score',[HERE/'score.py'],'')],'score')
