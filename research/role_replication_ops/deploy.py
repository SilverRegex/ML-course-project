"""Deploy the CPU-accepted campaign once; use an isolated checkout of the existing verified training release."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import socket
import subprocess
import sys
from tempfile import NamedTemporaryFile
import time

import psutil

HERE=Path(__file__).resolve().parent
BASE=Path('/AIRvePFS/dair/zcy-data/nfl-trajectory')
HOST='nb-1501429561391958784-bwprxfytpdz4'
COMMIT='5c817def2f9c008d4110490c97f64fb4fa903bc9'
TRAINING=BASE/'releases'/('pass-frame-'+COMMIT)
RELEASE=BASE/'releases/role-replication-seeds12-5c817de'
OPS=RELEASE/'out/neural/discovery_role_replication'
FILES=('campaign.py','deploy.py','training_plan.json','pass_frame_owner.json','cpu_receipt.json')
SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','-o','UpdateHostKeys=no','t_a800']
ENV=dict(CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='2',
         MKL_NUM_THREADS='2', NUMEXPR_NUM_THREADS='1', PYTHONHASHSEED='0')


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def read(path):return json.loads(path.read_bytes())


def publish(path,data):
    with NamedTemporaryFile(dir=path.parent) as f:
        f.write(json.dumps(data,indent=2,allow_nan=False).encode()+b'\n');f.flush();os.fsync(f.fileno());os.link(f.name,path)


def remote(package_sha):
    if socket.gethostname()!=HOST or os.environ.get('CUDA_VISIBLE_DEVICES')!='' or sha(HERE/'manifest.json')!=package_sha:
        raise ValueError('Wrong host, manifest or controller CUDA visibility')
    manifest=read(HERE/'manifest.json')
    if set(manifest['payload_sha256'])!=set(FILES) or manifest['source_commit']!=COMMIT:
        raise ValueError('Unexpected operations payload')
    for name,h in manifest['payload_sha256'].items():
        if sha(HERE/name)!=h:raise ValueError('Transport checksum mismatch: '+name)
    previous=read(TRAINING/'out/neural/pass_frame_pair/start_receipt.json')
    if previous!=read(HERE/'pass_frame_owner.json'):raise ValueError('Pass-frame predecessor changed')
    if shutil.disk_usage(BASE).free<20*2**30:raise OSError('Insufficient release storage')
    RELEASE.mkdir(exist_ok=False)  # Permanent campaign reservation, independent of payload versions.
    subprocess.run(['git','clone','-q','--no-checkout','--no-hardlinks',str(TRAINING),str(RELEASE)],check=True)
    subprocess.run(['git','-C',str(RELEASE),'checkout','-q','--detach',COMMIT],check=True)
    if subprocess.check_output(['git','-C',str(RELEASE),'rev-parse','HEAD'],text=True).strip()!=COMMIT:
        raise ValueError('Different training source after checkout')
    (RELEASE/'.venv-neural').symlink_to(BASE/'envs/neural',target_is_directory=True)
    dest=RELEASE/'data/cache/leading_reference'; dest.mkdir(parents=True)
    for n in ('manifest.json','split.json','data.pkl'):os.link(TRAINING/'data/cache/leading_reference'/n,dest/n)
    if sha(dest/'data.pkl')!='755699f90f1b62e38429cbd6e354b739fcdd47ce311af89062318cfce372b5dd':
        raise ValueError('Cache differs from accepted parent')
    OPS.mkdir(parents=True); payload=OPS/'payload';payload.mkdir()
    for n in (*FILES,'manifest.json'):
        shutil.copyfile(HERE/n,payload/n);(payload/n).chmod(0o444)
    env=dict(os.environ,**ENV,PYTHONPATH=str(RELEASE/'src'))
    cmd=[str(RELEASE/'.venv-neural/bin/python'),'-u',str(payload/'campaign.py')]
    # Read-only verification before detaching. The trainer/controller arguments for the
    # incumbent are inspected without changing its receipt, lock, process or GPU assignment.
    check="import sys;from pathlib import Path;sys.path.insert(0,sys.argv[1]);import campaign as c;c.checkout(True);full,short=c.plans();c.check_local(c.read(c.HERE/'cpu_receipt.json'),short);print(c.pass_status(c.read(c.HERE/'pass_frame_owner.json'),c.read(c.PASS/'start_receipt.json'),c.read(c.PASS/'status.json'),c.launcher.process_inventory()))"
    subprocess.run([cmd[0],'-c',check,str(payload)],cwd=RELEASE,env=env,stdout=sys.stderr,check=True)
    intent=dict(manifest,manifest_sha256=package_sha,command=cmd,release=str(RELEASE),root=str(OPS),host=HOST)
    publish(OPS/'deployment_intent.json',intent)
    with (OPS/'controller.log').open('xb') as log:
        child=subprocess.Popen(cmd,cwd=RELEASE,env=env,start_new_session=True,stdin=subprocess.DEVNULL,
                               stdout=log,stderr=subprocess.STDOUT)
    p=psutil.Process(child.pid)
    receipt=dict(intent,pid=p.pid,created=p.create_time(),utc=datetime.now(timezone.utc).isoformat())
    publish(OPS/'start_receipt.json',receipt)
    for _ in range(60):
        if child.poll() is not None:raise RuntimeError(f'Child exited; inspect {OPS}/controller.log')
        if (OPS/'status.json').is_file():
            state=read(OPS/'status.json')
            if state['stage']=='failed' or p.cmdline()!=cmd or p.create_time()!=receipt['created']:
                raise ValueError('Initial stage or live process identity differs')
            print(json.dumps(dict(receipt=receipt,status=state)),flush=True)
            return
        time.sleep(1)
    raise TimeoutError('Existing controller needs inspection: '+str(OPS))


def ship():
    delivery=HERE.parents[1]/'runtime/delivery/role_replication'
    if (HERE/'remote_start.json').exists():raise FileExistsError(HERE/'remote_start.json')
    package=delivery/'package'; package.mkdir(exist_ok=False)
    for n in FILES:shutil.copyfile(HERE/n,package/n)
    hashes={n:sha(package/n) for n in FILES}; publish(package/'manifest.json',dict(source_commit=COMMIT,payload_sha256=hashes))
    h=sha(package/'manifest.json'); destination=BASE/'delivery'/('role-replication-seeds12-'+h[:16])
    subprocess.run(SSH+[shlex.join(['mkdir',str(destination)])],check=True)
    subprocess.run(['scp','-q','-o','BatchMode=yes','-o','UpdateHostKeys=no',*[str(package/n) for n in (*FILES,'manifest.json')],
                    't_a800:'+str(destination)+'/'],check=True)
    command=['env',*[k+'='+v for k,v in ENV.items()],str(BASE/'envs/neural/bin/python'),str(destination/'deploy.py'),'--remote',h]
    response=subprocess.run(SSH+[shlex.join(command)],check=True,stdout=subprocess.PIPE,text=True)
    record=json.loads(response.stdout);publish(HERE/'remote_start.json',record);print(response.stdout)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--remote',metavar='MANIFEST_SHA256')
    args=parser.parse_args()
    if args.remote:remote(args.remote)
    else:ship()
