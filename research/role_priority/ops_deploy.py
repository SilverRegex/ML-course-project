"""Remote deployment entry point, fed the verified controller and signed bundle by ops_ship.py."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time

import psutil

BASE = Path('/AIRvePFS/dair/zcy-data/nfl-trajectory')
COMMIT = '02fc567318d972e1f6fc80f32b46b12039db5e4f'
PROXY = BASE / 'releases/proxy-after-receiver-4e87786'
ROOT = BASE / 'releases/role-priority-02fc567'
OPS = ROOT / 'out/neural/discovery_role_priority'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def deploy(package, bundle_hash, controller_hash, deploy_hash):
    source = BASE / 'delivery' / package
    if (source.parent != BASE / 'delivery' or socket.gethostname() != 'nb-1501429561391958784-bwprxfytpdz4'
            or digest(source/'signed.bundle') != bundle_hash or digest(source/'ops_controller.py') != controller_hash
            or digest(Path(__file__)) != deploy_hash):
        raise ValueError('Invalid host or package identity')
    ROOT.mkdir(exist_ok=False)  # Permanent one-shot reservation even on deployment failure.
    subprocess.run(['git','clone','--no-checkout','--no-hardlinks','--quiet',str(PROXY),str(ROOT)], check=True)
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()
    git('bundle','verify',str(source/'signed.bundle'))
    git('fetch','--quiet',str(source/'signed.bundle'),'refs/heads/signed')
    if git('rev-parse','FETCH_HEAD') != COMMIT:
        raise ValueError('Unexpected bundled commit')
    git('checkout','--quiet','--detach',COMMIT)
    (ROOT/'.venv-neural').symlink_to(BASE/'envs/neural', target_is_directory=True)
    cache = ROOT/'data/cache/leading_reference'
    cache.mkdir(parents=True)
    for name in ('data.pkl','manifest.json','split.json'):
        os.link(PROXY/'data/cache/leading_reference'/name,cache/name)
    if digest(cache/'data.pkl') != '755699f90f1b62e38429cbd6e354b739fcdd47ce311af89062318cfce372b5dd':
        raise ValueError('Release cache identity mismatch')
    OPS.mkdir(parents=True)
    for name in ('ops_deploy.py','ops_controller.py'):
        shutil.copyfile(source/name, OPS/name)
        (OPS/name).chmod(0o444)
    cmd=[str(ROOT/'.venv-neural/bin/python'),'-u',str(OPS/'ops_controller.py'),
         str(ROOT/'scripts/run_leading_experiments.py'),'--root',str(OPS)]
    intent=dict(host=socket.gethostname(),release=str(ROOT),commit=COMMIT,plan_sha256=digest(ROOT/'research/role_priority/training_plan.json'),
                controller_sha256=controller_hash,deploy_sha256=deploy_hash,bundle_sha256=bundle_hash,command=cmd)
    write(OPS/'deployment_intent.json',intent)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2')
    with (OPS/'controller.log').open('xb') as stream:
        child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    proc=psutil.Process(child.pid)
    receipt=dict(intent,pid=child.pid,created=proc.create_time())
    write(OPS/'deployment_receipt.json',receipt)
    for _ in range(60):
        if child.poll() is not None:
            raise RuntimeError((OPS/'controller.log').read_text()[-4000:])
        if (OPS/'status.json').exists() and proc.cmdline()==cmd:
            state=json.loads((OPS/'status.json').read_bytes())
            if state['stage']=='failed':
                raise RuntimeError(state['error'])
            print(json.dumps(dict(receipt=receipt,status=state)),flush=True)
            return
        time.sleep(1)
    raise TimeoutError(f'Inspect existing controller {child.pid} and {OPS}; no automatic start retry')


if __name__=='__main__':
    deploy(*sys.argv[1:])
