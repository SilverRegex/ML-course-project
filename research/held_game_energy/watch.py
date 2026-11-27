"""Detached, read-only producer consumer. Every output of this process stays in this study."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import psutil

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];RUN=ROOT/'runtime/held_game_energy';RELEASE='fb16361988e0af7ea97ee9762605780b62ce3df5';BASE=ROOT/'runtime/crossfit_full_cpu'/RELEASE
PYTHON=ROOT/'.venv-neural/bin/python';SOURCES=('protocol.md','common.py','pilot.py','score.py','verify.py','watch.py','preflight.json','smoke.json','smoke_verification.json')


def now():return datetime.now(timezone.utc).isoformat()


def read(p):return json.loads(p.read_bytes())


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def fingerprints():return {n:sha(HERE/n) for n in SOURCES}


def publish(name,value):
    p=RUN/name;tmp=p.with_name(p.name+'.partial');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(p)


def size():return sum(p.stat().st_size for directory in (RUN,HERE) for p in directory.rglob('*') if p.is_file())


def child(step,args,freeze):
    if fingerprints()!=freeze:raise RuntimeError('Frozen consumer, preflight or smoke evidence changed')
    cmd=[str(PYTHON),'-Bu',str(HERE/args[0]),*map(str,args[1:])];log=RUN/(step+'.log');begin=time.monotonic()
    with log.open('x') as f:
        p=subprocess.Popen(cmd,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
        while True:
            publish('status.json',dict(utc=now(),stage=step,child_pid=p.pid,log=str(log),elapsed_seconds=time.monotonic()-begin,study_bytes=size()))
            try:rc=p.wait(timeout=20);break
            except subprocess.TimeoutExpired:pass
    if rc!=0:raise RuntimeError(f'{step} failed (exit {rc}); inspect {log}')
    if size()>=180_000_000:raise RuntimeError('Study exceeded storage budget')


def alive(launch):
    try:
        p=psutil.Process(launch['pid']);return abs(p.create_time()-launch['process_created'])<.02 and p.status()!=psutil.STATUS_ZOMBIE and any(Path(s).name=='run_cpu.py' for s in p.cmdline()) and p.cmdline()[-2:]==['--commit',RELEASE]
    except (psutil.NoSuchProcess,psutil.ZombieProcess):return False


def run():
    try:
        if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or len(os.sched_getaffinity(0))!=4:raise ValueError('Four local CPU cores required')
        launch=read(BASE/'launch.json');frozen=fingerprints();smoke=read(HERE/'smoke_verification.json');pre=read(HERE/'preflight.json');require=(launch['commit']==RELEASE and launch['cpu_only'] and pre['raw_rows']==498849 and len(pre['folds'])==3 and smoke['all_point_and_player_energy_intervals_verified'] and smoke['rows']==1264 and smoke['result_sha256']==frozen['smoke.json'])
        if not require:raise ValueError('Unverified preflight, smoke or producer release')
        proc=psutil.Process();publish('launch.json',dict(utc=now(),pid=proc.pid,process_created=proc.create_time(),session_id=os.getsid(0),affinity=sorted(os.sched_getaffinity(0)),command=sys.argv,producer=str(BASE),producer_pid=launch['pid'],source_sha256=frozen))
        while True:
            state=read(BASE/'status.json')
            if state['stage']=='complete':break
            if state['stage']!='training' or any(s['state']=='failed' for s in state['committed'].values()):raise RuntimeError('Producer reported a failed or unexpected stage')
            if not alive(launch):
                if read(BASE/'status.json')['stage']=='complete':break
                raise RuntimeError('Producer exited before publishing a verified merge')
            publish('status.json',dict(utc=now(),stage='waiting_for_verified_cpu_merge',producer_utc=state['utc'],committed_passes={n:v['committed_pass'] for n,v in state['committed'].items()},consumer_pid=proc.pid,producer_pid=launch['pid']))
            time.sleep(30)
        child('verify_merge',['verify.py','merge'],frozen)
        for fold in (1,2,3):
            output=RUN/'production'/f'fold_{fold}';output.mkdir(parents=True,exist_ok=False)
            child(f'fold_{fold}_fit',['pilot.py','fit','--fold',fold,'--out',output/'fit'],frozen)
            child(f'fold_{fold}_forecast',['pilot.py','forecast','--fold',fold,'--fitdir',output/'fit','--out',output/'release'],frozen)
        child('score',['score.py'],frozen);child('independent_verify',['verify.py','score'],frozen)
        r=read(HERE/'result.json');v=read(HERE/'verification.json');assert r['rows']==498849 and r['games']==240 and v['result_sha256']==sha(HERE/'result.json')
        publish('status.json',dict(utc=now(),stage='complete',result=str(HERE/'result.json'),verification=str(HERE/'verification.json'),result_sha256=v['result_sha256'],point=r['point']['all'],energy=r['per_player_energy'],study_bytes=size()))
    except Exception as e:
        publish('status.json',dict(utc=now(),stage='failed',error=repr(e)));traceback.print_exc();raise


def detach():
    if (RUN/'launch.json').exists() or (RUN/'consumer.log').exists():raise FileExistsError('A consumer has already been launched for this study')
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4','NUMEXPR_NUM_THREADS':'1','POLARS_MAX_THREADS':'1','PYTHONHASHSEED':'0'}
    with (RUN/'consumer.log').open('x') as f:p=subprocess.Popen(['taskset','-c','60-63',str(PYTHON),'-Bu',str(HERE/'watch.py'),'run'],env=env,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    for _ in range(100):
        if (RUN/'launch.json').exists() and (RUN/'status.json').exists():
            launch=read(RUN/'launch.json');status=read(RUN/'status.json');assert launch['pid']==p.pid and launch['session_id']==p.pid and status['stage']!='failed';print(json.dumps(dict(pid=p.pid,status=status,launch=str(RUN/'launch.json'))),flush=True);return
        if p.poll() is not None:raise RuntimeError('Consumer startup failed, see consumer.log')
        time.sleep(.1)
    raise RuntimeError('Consumer has not published a heartbeat yet')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['launch','run']);args=p.parse_args();(detach if args.action=='launch' else run)()
