"""Run three disjoint CPU training folds, monitor committed progress, then verify their merged predictions."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time

import psutil

ROOT = Path(__file__).resolve().parents[2]
FOLD = 'research/crossfit_champion/crossfit.py'
MASKS = (range(4,20), range(22,38), range(44,60))


def now(): return datetime.now(timezone.utc).isoformat()


def publish(path, obj, fresh=False):
    tmp = path.with_suffix('.writing')
    with tmp.open('x') as out:
        json.dump(obj, out, indent=2, allow_nan=False); out.write('\n');out.flush();os.fsync(out.fileno())
    if fresh:
        os.link(tmp,path);tmp.unlink()
    else: tmp.replace(path)


def run(commit):
    git = lambda *a: subprocess.check_output(['git', '-C', str(ROOT), *a],text=True).strip()
    if len(commit)!=40 or git('rev-parse',commit+'^{commit}') != commit:
        raise ValueError('Require the full frozen commit')
    if not set().union(*map(set,MASKS)) <= os.sched_getaffinity(0) or shutil.disk_usage(ROOT).free < 1800*2**20:
        raise RuntimeError('CPU affinity or free space below admission threshold')
    base=ROOT/'runtime/crossfit_full_cpu'/commit;base.mkdir(parents=True,exist_ok=False)
    checkout=base/'source';subprocess.run(['git','clone','-q','--shared','--no-checkout',str(ROOT),str(checkout)],check=True)
    subprocess.run(['git','-C',str(checkout),'checkout','-q','--detach',commit],check=True)
    script=checkout/FOLD;python=ROOT/'.venv-neural/bin/python'
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='0',
             OMP_NUM_THREADS='10',MKL_NUM_THREADS='10',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONPATH=str(checkout/'src'))
    cache=ROOT/'data/cache/leading_reference'; raw=ROOT/'data/raw/train'
    monitor=psutil.Process();owners={};children={};alerts=set();began=time.monotonic()
    for i,mask in enumerate(MASKS,1):
        folder=base/f'fold_{i}'; log=base/f'fold_{i}.log'
        cmd=['taskset','-c',f'{mask.start}-{mask.stop-1}',str(python),'-u',str(script),'fit','--fold',str(i),
             '--device','cpu','--threads','10','--workers','2','--cache',str(cache),'--raw-dir',str(raw),'--output',str(folder)]
        owners[i]=dict(command=cmd,log=str(log),directory=str(folder),intent_utc=now())
        publish(base/f'fold_{i}_intent.json',owners[i],True)
        with log.open('x') as f:child=subprocess.Popen(cmd,env=env,cwd=checkout,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
        children[i]=child;owners[i].update(pid=child.pid,created=psutil.Process(child.pid).create_time())
        publish(base/f'fold_{i}_process.json',owners[i],True)
    receipt=dict(commit=commit,host=socket.gethostname(),created_utc=now(),pid=os.getpid(),process_created=monitor.create_time(),
                 cpu_only=True,source_checkout=str(checkout),jobs=owners,goal='Three fixed final-pass teachers for weeks 1–16 only')
    publish(base/'launch.json',receipt,True);print('Launched',json.dumps(receipt),flush=True)
    while True:
        status={};finished=0
        for i,proc in children.items():
            d=Path(owners[i]['directory']);pointer=d/'training_state/latest.json'; rc=proc.poll()
            epoch=json.loads(pointer.read_bytes())['completed_pass'] if pointer.exists() else 0
            age=time.time()-pointer.stat().st_mtime if pointer.exists() else time.monotonic()-began
            state='running' if rc is None else ('complete' if rc==0 and (d/'receipt.json').is_file() else 'failed')
            if state!='running':finished+=1
            status[i]=dict(state=state,pid=proc.pid,returncode=rc,committed_pass=epoch,seconds_since_commit=round(age,1))
            if rc is None:
                p=psutil.Process(proc.pid);status[i]['cpu_seconds']=sum(p.cpu_times()[:2]);status[i]['rss_bytes']=p.memory_info().rss
            issue=(i,epoch,state) if (state=='failed' or (state=='running' and age>900)) else None
            if issue and issue not in alerts:
                alerts.add(issue)
                with (base/'alerts.jsonl').open('a') as a: print(json.dumps(dict(utc=now(),fold=i,detail=status[i])),file=a)
        free=shutil.disk_usage(base).free
        if free<650*2**20 and 'disk' not in alerts:
            alerts.add('disk')
            with (base/'alerts.jsonl').open('a') as a: print(json.dumps(dict(utc=now(),low_free_bytes=free)),file=a)
        beat=dict(utc=now(),stage='training',committed=status,free_bytes=free,seconds=round(time.monotonic()-began,1))
        publish(base/'status.json',beat)
        with (base/'monitor.jsonl').open('a') as f: print(json.dumps(beat),file=f)
        if finished==len(children):break
        time.sleep(30)
    if any(v['state']!='complete' for v in status.values()):raise RuntimeError('At least one fold failed; see status.json and fold logs')
    target=base/'merged';cmd=[str(python),'-u',str(script),'merge','--cache',str(cache),'--raw-dir',str(raw),
                            '--runs',*[str(base/f'fold_{i}')for i in (1,2,3)],'--output',str(target)]
    publish(base/'merge_intent.json',dict(utc=now(),command=cmd),True)
    with (base/'merge.log').open('x') as f:subprocess.run(cmd,cwd=checkout,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    result=json.loads((target/'receipt.json').read_bytes())
    if result['rows']!=498849 or result['games']!=240:raise ValueError('Invalid merged train-only predictions')
    publish(base/'status.json',dict(utc=now(),stage='complete',receipt=str(target/'receipt.json'),teacher_sha256=result['teacher_sha256']))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--commit',required=True)
    run(ap.parse_args().commit)
