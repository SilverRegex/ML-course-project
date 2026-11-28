"""Install a self-contained incremental Git release on the authorized host; start once."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import re
import subprocess
import sys
import time

import psutil

BASE=Path('/AIRvePFS/dair/zcy-data/nfl-trajectory');PREVIOUS=BASE/'releases/release-clock-69d61d17c324';PARENT='69d61d17c324025724cd26a7561461580916e0f0';RAW=BASE/'releases/discovery-56f234f/out/neural/discovery_ops/final_scoring';SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','t_a800']

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def check(ok,msg):
    if not ok:raise ValueError(msg)

def run(cmd,**kw):return subprocess.run(cmd,check=True,**kw)

def install():
    import socket
    d=Path(__file__).resolve().parent;r=json.loads((d/'delivery.json').read_bytes());commit=r['commit'];check(socket.gethostname()=='nb-1501429561391958784-bwprxfytpdz4' and d==BASE/'delivery'/('temporal-sharing-'+commit[:12]),'Wrong remote staging root');check(all(sha(d/k)==v for k,v in r['files'].items()),'Changed delivered bytes')
    root=BASE/'releases'/('temporal-sharing-'+commit[:12]);check(shutil.disk_usage(BASE).free>20*2**30,'Insufficient space');root.mkdir(exist_ok=False)
    run(['git','clone','-q','--shared','--no-checkout',str(PREVIOUS),str(root)]);run(['git','bundle','verify',str(d/'release.bundle')],cwd=root,stdout=sys.stderr);run(['git','fetch','-q',str(d/'release.bundle'),'refs/heads/codex/leading-methods-study'],cwd=root);run(['git','checkout','-q','--detach',commit],cwd=root)
    check(subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()==commit and sha(root/'research/temporal_error_sharing/stage.py')==sha(Path(__file__)),'Stage differs from frozen commit');(root/'.venv-neural').symlink_to(BASE/'envs/neural',target_is_directory=True);cache=root/'data/cache/leading_reference';cache.mkdir(parents=True)
    for n in ('data.pkl','manifest.json','split.json'):os.link(PREVIOUS/'data/cache/leading_reference'/n,cache/n)
    ops=root/'out/neural/temporal_error_sharing';ref=ops/'references';ref.mkdir(parents=True);shutil.copyfile(d/'cpu_receipt.json',ops/'cpu_receipt.json');g=RAW/'full/champion_gaussian/evaluation/final_predictions.parquet';check(sha(g)=='8702a217465b87b11c6af2e21cf60dd883b328b5e1b31cb30a2a016a1b61ce61','Changed Gaussian raw replay');os.link(g,ref/'gaussian.parquet')
    for w in (17,18):n=f'output_2023_w{w}.csv';os.link(RAW/'raw'/n,ref/n)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(root/'src'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2');cmd=[str(root/'.venv-neural/bin/python'),'-u',str(root/'research/temporal_error_sharing/campaign.py'),'--remote',commit]
    with (ops/'controller.log').open('x') as f:proc=subprocess.Popen(cmd,cwd=root,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,env=env,start_new_session=True)
    created=psutil.Process(proc.pid).create_time();record=dict(host=socket.gethostname(),pid=proc.pid,created=created,commit=commit,command=cmd,ops=str(ops),staged_utc=datetime.now(timezone.utc).isoformat(),delivery=r,cpu_receipt=sha(ops/'cpu_receipt.json'))
    with (ops/'start.json').open('x') as f:json.dump(record,f,indent=2);f.write('\n')
    for _ in range(40):
        if proc.poll() is not None:raise RuntimeError(f'Controller exited {proc.returncode}; inspect {ops}/controller.log')
        if (ops/'status.json').is_file():print(json.dumps(dict(start=record,status=json.loads((ops/'status.json').read_text()))));return
        time.sleep(.5)
    raise RuntimeError(f'No initial heartbeat; inspect existing PID {proc.pid} before recovery')


def ship(cpu):
    root=Path(__file__).resolve().parents[2];commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip();check(not subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=root,text=True).strip(),'Uncommitted tracked source');d=root/'runtime/delivery'/('temporal-sharing-'+commit[:12]);d.mkdir(exist_ok=False);remote=BASE/'delivery'/d.name
    run(['git','bundle','create',str(d/'release.bundle'),'refs/heads/codex/leading-methods-study','^'+PARENT],cwd=root);shutil.copyfile(cpu,d/'cpu_receipt.json');shutil.copyfile(__file__,d/'stage.py');(d/'delivery.json').write_text(json.dumps(dict(commit=commit,parent=PARENT,files={n:sha(d/n) for n in ('release.bundle','cpu_receipt.json','stage.py')}),indent=2)+'\n')
    run(SSH+['mkdir',str(remote)]);run(['scp','-q','-o','BatchMode=yes',*[str(p) for p in sorted(d.iterdir())],'t_a800:'+str(remote)+'/']);r=run(SSH+[str(BASE/'envs/neural/bin/python'),str(remote/'stage.py'),'--install'],capture_output=True,text=True);rec=json.loads(r.stdout); check(rec['start']['delivery']==json.loads((d/'delivery.json').read_bytes()),'Delivery identity mismatch'); inspect(commit)

def inspect(commit):
    """Recover an existing launch receipt by reading the running process, never respawn."""
    check(re.fullmatch('[a-f0-9]{40}',commit),'A full commit is required')
    d=Path(__file__).resolve().parents[2]/'runtime/delivery'/('temporal-sharing-'+commit[:12])
    script="""import json,os,sys,psutil
from pathlib import Path
root=Path(sys.argv[1]);ops=root/'out/neural/temporal_error_sharing'
r=json.loads((ops/'start.json').read_text());o=json.loads((ops/'owner.json').read_text());s=json.loads((ops/'status.json').read_text());p=psutil.Process(r['pid'])
expected=[str(root/'.venv-neural/bin/python'),'-u',str(root/'research/temporal_error_sharing/campaign.py'),'--remote',r['commit']]
if p.cmdline()!=expected or r['command']!=expected or abs(p.create_time()-r['created'])>.01 or os.getsid(p.pid)!=p.pid or any(o[k]!=r[k] for k in ('pid','created','command','commit')):raise ValueError('Remote owner mismatch')
print(json.dumps(dict(start=r,status=s,checked_create_time=p.create_time(),detached=True)))"""
    root=BASE/'releases'/('temporal-sharing-'+commit[:12]);r=run(SSH+[str(BASE/'envs/neural/bin/python'),'-',str(root)],input=script,text=True,capture_output=True);out=json.loads(r.stdout)
    check(out['start']['commit']==commit and out['start']['delivery']==json.loads((d/'delivery.json').read_bytes()) and out['start']['cpu_receipt']==sha(d/'cpu_receipt.json'),'Existing remote delivery does not match local manifest')
    if not (d/'start.json').exists():
        with (d/'start.json').open('x') as f:json.dump(out,f,indent=2);f.write('\n')
    else:check(json.loads((d/'start.json').read_bytes())['start']==out['start'],'Conflicting previous launch receipt')
    print(json.dumps(out))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True);g.add_argument('--install',action='store_true');g.add_argument('--ship',type=Path);g.add_argument('--inspect');a=p.parse_args()
    if a.install:install()
    elif a.inspect:inspect(a.inspect)
    else:ship(a.ship)
