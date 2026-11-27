"""Standalone local one-shot watcher, with no writes in the train or correction directories."""
from datetime import datetime,timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile
import time

from audit import COMMIT,HERE,OUT,PROTOCOL,ROOT,RUN,read,require,sha


def utc():return datetime.now(timezone.utc).isoformat()


def publish(path,data):
    with NamedTemporaryFile(mode='w',dir=path.parent,delete=False) as f:
        json.dump(data,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(f.name,path)


def run():
    OUT.mkdir(exist_ok=True)
    with (OUT/'consumer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        audit=read(OUT/'normalization_audit.json');require(audit['producer']==COMMIT and audit['protocol_sha256']==PROTOCOL and
            audit['full_normalization_recomputed'] and len(audit['folds'])==3,'Missing verified complement-only scales')
        allowed=set(audit['cpus']) & os.sched_getaffinity(0);require(0<len(allowed)<=2,'Study CPU affinity differs');os.sched_setaffinity(0,allowed)
        scripts=[HERE/n for n in ('protocol.md','audit.py','score.py','after_merge.py')]
        hashes={p.name:sha(p) for p in scripts};startup=dict(utc=utc(),pid=os.getpid(),session_id=os.getsid(0),
            producer=COMMIT,producer_root=str(RUN),cpus=sorted(allowed),source_sha256=hashes,
            protocol_sha256=PROTOCOL,normalization_audit_sha256=sha(OUT/'normalization_audit.json'),poll_seconds=60)
        publish(OUT/'launch.json',startup)
        def status(stage,**detail):publish(OUT/'status.json',dict(utc=utc(),pid=os.getpid(),stage=stage,**detail))
        last_error=None
        while True:
            s=read(RUN/'status.json');passed={k:v['committed_pass'] for k,v in s.get('committed',{}).items()}
            if s['stage']=='complete':
                try:
                    require(all(sha(p)==hashes[p.name] for p in scripts) and sha(OUT/'normalization_audit.json')==startup['normalization_audit_sha256'],
                            'Frozen consumer sources or normalization proof changed')
                    status('verifying_merge_and_scoring',producer_heartbeat=s['utc']);print(utc(),'checking verified merge and scoring',flush=True)
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',
                             NUMEXPR_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
                    with (OUT/'score.log').open('a') as log:
                        subprocess.run([sys.executable,'-Bu',str(HERE/'score.py')],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
                    result=OUT/'final/result.json';v=read(result)
                    require(v['development_rows']==62758 and v['development_games']==32 and v['protocol_sha256']==PROTOCOL,'Incomplete callback result')
                    status('complete',result=str(result),result_sha256=sha(result));print(utc(),'complete',result,flush=True);return
                except (OSError,ValueError,subprocess.SubprocessError) as e:
                    status('callback_error',error=str(e),log=str(OUT/'score.log'))
                    if str(e)!=last_error:print(utc(),repr(e),flush=True);last_error=str(e)
                    time.sleep(60);continue
            failed=[k for k,v in s.get('committed',{}).items() if v.get('state')=='failed']
            if failed or s['stage'] not in ('training','starting','merging'):
                status('producer_requires_attention',producer_stage=s['stage'],failed_folds=failed,passes=passed)
            else:
                status('waiting_for_verified_merge',producer_stage=s['stage'],producer_heartbeat=s['utc'],passes=passed)
            time.sleep(60)


if __name__=='__main__':run()
