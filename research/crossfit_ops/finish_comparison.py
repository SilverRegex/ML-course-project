"""Supervise the already-running producer and execute one verified correction comparison after merge."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import psutil

ROOT = Path(__file__).resolve().parents[2]
PRODUCER = 'fb16361988e0af7ea97ee9762605780b62ce3df5'
RUN = ROOT/'runtime/crossfit_full_cpu'/PRODUCER
HEAD = ROOT/'research/crossfit_correction'
SOURCES = ('after_merge.sh','after_merge.py','run.sh','consumer.py','correction.py','provenance.py',
           'protocol.md','native/checksums.json','native/receipt.json','native/head.pt')


def read(p): return json.loads(p.read_bytes())


def write(directory, name, value):
    p = directory/name; tmp = directory/(name+'.new')
    with tmp.open('x') as f:
        json.dump(value,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    tmp.replace(p)


def clock(): return datetime.now(timezone.utc).isoformat()


def fingerprints():
    return {name:hashlib.sha256((HEAD/name).read_bytes()).hexdigest() for name in SOURCES}


def owner_alive(launch):
    try:
        p=psutil.Process(launch['pid']); argv=p.cmdline()
        return (abs(p.create_time()-launch['process_created'])<.01 and p.status()!=psutil.STATUS_ZOMBIE
                and any(Path(a).name=='run_cpu.py' for a in argv) and argv[-2:]==['--commit',PRODUCER])
    except (psutil.NoSuchProcess,psutil.ZombieProcess): return False


def run(out):
    if out.parent!=RUN:raise ValueError('The comparison monitor must belong to this training run')
    out.mkdir(exist_ok=False); launch=read(RUN/'launch.json'); token=fingerprints();cmd=[str(HEAD/'after_merge.sh')]
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1'}
    try:
        if launch['commit']!=PRODUCER or not launch['cpu_only']:raise ValueError('Wrong producer release')
        with (out/'readiness.log').open('x') as f:subprocess.run(cmd+['--check-readiness'],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
        p=psutil.Process();write(out,'launch.json',dict(utc=clock(),pid=p.pid,created=p.create_time(),producer=PRODUCER,callback=cmd,source_sha256=token))
        while True:
            state=read(RUN/'status.json')
            if state['stage']=='complete':break
            if state['stage']!='training' or any(s['state']=='failed' for s in state['committed'].values()):raise RuntimeError('Producer reported failure; see its fold logs')
            if not owner_alive(launch):
                if read(RUN/'status.json')['stage']=='complete':break
                raise RuntimeError('Recorded producer process exited before a verified merge')
            write(out,'status.json',dict(utc=clock(),stage='waiting_for_verified_merge',producer_heartbeat=state['utc'],
                                         passes={n:v['committed_pass'] for n,v in state['committed'].items()}))
            time.sleep(30)
        if fingerprints()!=token:raise RuntimeError('Frozen correction or native comparator changed')
        write(out,'status.json',dict(utc=clock(),stage='checking_fold_states_and_scoring'))
        with (out/'score.log').open('x') as f:subprocess.run(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
        result=HEAD/'final/result.json';data=read(result);scores=data['pooled_rmse_yards']['all']
        if (scores['rows'],data['games'])!=(62758,32):raise ValueError('Incomplete comparison')
        write(out,'status.json',dict(utc=clock(),stage='scored',result=str(result),sha256=hashlib.sha256(result.read_bytes()).hexdigest(),
                                     scores=scores,goal_met_on_development=scores['out_of_game']<=.45))
    except Exception as e:
        write(out,'status.json',dict(utc=clock(),stage='failed',error=str(e)));raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,default=RUN/'comparison_monitor');args=parser.parse_args();run(args.output.resolve())
