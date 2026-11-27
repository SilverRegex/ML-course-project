"""Run matched fits on disjoint CPU cores from one immutable source snapshot."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import psutil

ROOT=Path(__file__).resolve().parents[2]
ARMS={'energy_frozen':'60-63','energy_end_to_end':'64-67','mean_mse':'68-71'}

def save(path,**kw):
    tmp=path.with_suffix('.writing');tmp.write_text(json.dumps(kw,indent=2,allow_nan=False)+'\n');os.replace(tmp,path)


def supervise(run,mode):
    check=run/'source';out=run/mode;out.mkdir(exist_ok=False)
    worker=check/'research/path_energy_ops/worker.py';env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='0');env.pop('PYTHONPATH',None)
    jobs={};records={};start=time.monotonic()
    try:
        for arm,mask in ARMS.items():
            cmd=['taskset','-c',mask,sys.executable,'-Bu',str(worker),'fit',mode,str(out),'--arm',arm]
            records[arm]=dict(command=cmd);save(out/'launch.json',jobs=records)
            with (out/(arm+'.log')).open('x') as log:p=subprocess.Popen(cmd,cwd=check,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            jobs[arm]=p;records[arm].update(pid=p.pid,created=psutil.Process(p.pid).create_time());save(out/'launch.json',jobs=records)
        alerts=set()
        while True:
            states={};failed=[]
            for arm,p in jobs.items():
                rc=p.poll();log=out/(arm+'.log');tail=log.read_text(errors='replace')[-5000:];passes=re.findall(r'\b(\d+) / \d+ updates (\d+)',tail)
                states[arm]=dict(pid=p.pid,exit_code=rc,completed_pass=int(passes[-1][0]) if passes else 0,process_cpu_seconds=sum(psutil.Process(p.pid).cpu_times()[:2]) if rc is None and psutil.pid_exists(p.pid) else None)
                if rc not in (None,0):failed.append(arm)
                age=time.time()-log.stat().st_mtime
                if age>900 and rc is None and arm not in alerts:
                    alerts.add(arm)
                    with (out/'alerts.jsonl').open('a') as f:print(json.dumps(dict(time=time.time(),arm=arm,seconds_since_log=age)),file=f)
            free=shutil.disk_usage(run).free;stamp=datetime.now(timezone.utc).isoformat()
            if free<600*2**20 and 'disk' not in alerts:
                alerts.add('disk')
                with (out/'alerts.jsonl').open('a') as f:print(json.dumps(dict(utc=stamp,available_bytes=free)),file=f)
            save(out/'status.json',stage='training',utc=stamp,jobs=states,free_bytes=free,wall_seconds=time.monotonic()-start)
            if failed:raise RuntimeError('Failed fits: '+','.join(failed))
            if all(p.returncode==0 for p in jobs.values()):break
            time.sleep(5 if mode=='preflight' else 30)
        save(out/'status.json',stage='verifying',jobs=states)
        prefix=['taskset','-c',ARMS['energy_frozen'],sys.executable,'-Bu'];
        with (out/'score.log').open('x') as f:subprocess.run(prefix+[str(worker),'score',mode,str(out)],env=env,cwd=check,stdout=f,stderr=subprocess.STDOUT,check=True)
        with (out/'verification.json').open('x') as f:subprocess.run(prefix+[str(check/'research/end_to_end_path_energy/accept.py'),'--directory',str(out)],env=env,cwd=check,stdout=f,stderr=None,check=True)
        verify=json.loads((out/'verification.json').read_bytes());assert verify['mode']==mode and verify['raw_rows']==(1205 if mode=='preflight' else 62758)
        save(out/'status.json',stage='complete',jobs=states,raw_rows=verify['raw_rows'],wall_seconds=time.monotonic()-start)
    except BaseException as exc:
        for p in jobs.values():
            if p.poll() is None:p.terminate()
        save(out/'status.json',stage='failed',error=str(exc),jobs=records);raise


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('run',type=Path);parser.add_argument('--mode',choices=('preflight','production'),required=True);a=parser.parse_args();run=a.run.resolve()
    if a.mode=='production':
        r=json.loads((run/'preflight/verification.json').read_bytes());require=(r['mode']=='preflight' and r['raw_rows']==1205 and json.loads((run/'preflight/status.json').read_bytes())['stage']=='complete')
        if not require:raise RuntimeError('Production requires independent preflight verification')
    supervise(run,a.mode)

if __name__=='__main__':main()
