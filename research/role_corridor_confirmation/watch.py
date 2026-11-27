"""Read-only consumer of the producer's atomic per-seed ready receipts on t_a800."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
import time

from identity import ARMS, FILES, HERE, OUT, REMOTE, ROOT, artifacts, load, require, sha, validate_ready

HOST='t_a800'
SSH_OPTS=['-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=12',
          '-o','ServerAliveInterval=15','-o','ServerAliveCountMax=2']
CPU_ENV=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')


def utc():return datetime.now(timezone.utc).isoformat()


def publish(path,obj):
    with NamedTemporaryFile(dir=path.parent,mode='w',delete=False) as stream:
        json.dump(obj,stream,indent=2,allow_nan=False);stream.write('\n');stream.flush();os.fsync(stream.fileno())
    os.replace(stream.name,path)


def remote_ready(seed):
    path=REMOTE/'ready'/f'seed_{seed}.json'
    # All path components are local constants and the seed is restricted to 1 or 2.
    cmd=['ssh',*SSH_OPTS,HOST,f'if test -f {path}; then cat {path}; else exit 3; fi']
    proc=subprocess.run(cmd,capture_output=True,timeout=45)
    if proc.returncode==3:return None
    proc.check_returncode();validate_ready(json.loads(proc.stdout),seed)
    return proc.stdout


def mirror(seed,payload):
    root=OUT/'inputs';root.mkdir(exist_ok=True);folder=root/f'seed_{seed}'
    if not folder.exists():
        with TemporaryDirectory(dir=root,prefix=f'.seed_{seed}-') as d:
            stage=Path(d)/'complete';stage.mkdir();(stage/'ready.json').write_bytes(payload)
            obj=json.loads(payload);validate_ready(obj,seed)
            def fetch(arm):
                name=f'{arm}_seed{seed}';row=obj['jobs'][name]
                for k,(rel,h) in FILES.items():
                    path=stage/name/rel;path.parent.mkdir(parents=True,exist_ok=True)
                    subprocess.run(['scp','-q',*SSH_OPTS,f'{HOST}:{row[k]}',str(path)],check=True,timeout=180)
                    require(sha(path)==row[h],f'Downloaded {name}/{rel} differs from ready receipt')
            with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(fetch,ARMS))
            stage.rename(folder)
    require((folder/'ready.json').read_bytes()==payload,'Immutable ready receipt changed')
    for files in artifacts(seed,folder).values():
        for k,(_,h) in FILES.items():require(sha(files[k])==files[h],'Staged artifact identity mismatch')
    return folder


def event(seed,state,**details):
    row=dict(utc=utc(),seed=seed,state=state,**details)
    with (OUT/'events.jsonl').open('a') as stream:print(json.dumps(row,allow_nan=False),file=stream,flush=True)
    print(json.dumps(row,allow_nan=False),flush=True)


def watch(interval,once):
    OUT.mkdir(exist_ok=True)
    with (OUT/'watch.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit('A local role-corridor watcher already owns the lock')
        state=dict(pid=os.getpid(),started_utc=utc(),host=HOST,producer_root=str(REMOTE),interval_seconds=interval,
                   consumer_sha256={p.name:sha(p) for p in (HERE/'watch.py',HERE/'callback.py',HERE/'identity.py')},seeds={})
        def status():
            state['updated_utc']=utc();publish(OUT/'watch_status.json',state)
        def update(seed,stage,**extra):
            key=str(seed);before=state['seeds'].get(key,{});row={'state':stage,**extra}
            if before.get('state')!=stage or before.get('error')!=extra.get('error'):event(seed,stage,**extra)
            state['seeds'][key]=dict(row,checked_utc=utc());status()
        status();done=set()
        while len(done)<2:
            for seed in (1,2):
                if seed in done:continue
                try:
                    payload=remote_ready(seed)
                    if payload is None:
                        update(seed,'waiting_for_ready');continue
                    h=hashlib.sha256(payload).hexdigest();update(seed,'receiving',ready_sha256=h)
                    directory=mirror(seed,payload)
                    require(all(sha(HERE/k)==v for k,v in state['consumer_sha256'].items()),'Live callback code changed')
                    update(seed,'evaluating',ready_sha256=h)
                    cmd=[sys.executable,'-u',str(HERE/'callback.py'),'--seed',str(seed),'--inputs',str(directory)]
                    with (OUT/f'seed_{seed}.log').open('a') as log:
                        subprocess.run(cmd,cwd=ROOT,env=CPU_ENV,stdout=log,stderr=subprocess.STDOUT,check=True)
                    result=OUT/f'seed_{seed}'/'result.json';r=load(result)
                    require(r['producer_ready_sha256']==h,'Callback did not publish scores for this receipt')
                    update(seed,'complete',ready_sha256=h,result=str(result),result_sha256=sha(result));done.add(seed)
                except (OSError,ValueError,KeyError,subprocess.SubprocessError) as exc:
                    update(seed,'retry_after_error',error=str(exc));continue
            if once or len(done)==2:break
            time.sleep(interval)
        if len(done)==2:
            rows={}
            for seed in sorted(done):
                r=load(OUT/f'seed_{seed}/result.json');rows[str(seed)]=dict(result_sha256=state['seeds'][str(seed)]['result_sha256'],
                    scores_yards={k:v['all'] for k,v in r['full_scores'].items()},paired=r['paired'],
                    passes_preregistered_screen=r['passes_preregistered_screen'])
            publish(OUT/'confirmation.json',dict(completed_utc=utc(),seeds=rows));event(None,'both_seeds_complete')
        return len(done)==2


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--poll-seconds',type=int,default=60)
    p.add_argument('--once',action='store_true',help='Check both seeds once and process any available receipts')
    a=p.parse_args();require(a.poll_seconds>0,'Polling interval must be positive');watch(a.poll_seconds,a.once)
