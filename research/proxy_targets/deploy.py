"""One-time deployment on t_a800: invoke via remote Python stdin with commit, bundle and SHA256."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def deploy(commit,bundle_name,bundle_hash):
    import psutil
    base=Path('/AIRvePFS/dair/zcy-data/nfl-trajectory'); prev=base/'releases/receiver-response-4e87786'
    root=base/'releases/proxy-after-receiver-4e87786';bundle=base/'delivery'/bundle_name
    if (socket.gethostname()!='nb-1501429561391958784-bwprxfytpdz4' or root.exists()
            or bundle.name!=bundle_name or sha(bundle)!=bundle_hash or len(commit)!=40): raise ValueError('Invalid bundle, host or existing release')
    def git(*args,cwd=None):return subprocess.check_output(['git',*args],cwd=cwd,text=True).strip()
    git('clone','--no-hardlinks','--no-checkout','-q',str(prev),str(root));git('bundle','verify',str(bundle),cwd=root)
    git('fetch','-q',str(bundle),'refs/heads/codex/leading-methods-study',cwd=root)
    if git('rev-parse','FETCH_HEAD',cwd=root)!=commit: raise ValueError('New release commit does not match bundle')
    git('checkout','-q','--detach',commit,cwd=root)
    env=base/'envs/neural';(root/'.venv-neural').symlink_to(env, target_is_directory=True)
    cache=root/'data/cache/leading_reference';cache.mkdir(parents=True)
    for name in ('data.pkl','split.json','manifest.json'):os.link(prev/'data/cache/leading_reference'/name,cache/name)
    if sha(cache/'data.pkl')!='755699f90f1b62e38429cbd6e354b739fcdd47ce311af89062318cfce372b5dd':raise ValueError('Broken shared cache')
    sub=root/'research/proxy_targets';ops=root/'out/neural/proxy_handoff';ops.mkdir(parents=True)
    roster=json.loads((root/'research/discovery_remote_20261127/startup_snapshot.json').read_bytes())['inventory']
    cmd=[str(root/'.venv-neural/bin/python'),'-u',str(sub/'queue_after_receiver.py'),'--expected-commit',commit,
         '--gpu-uuids',*[g['uuid'] for g in roster]]
    # Run the read-only gates before publishing the one-shot launch intent.
    envvars=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
    check="import sys,runpy,json;from pathlib import Path;p=Path(sys.argv[1]);m=runpy.run_path(str(p));m['verify_release'](Path.cwd(),sys.argv[2]);m['validate_spec'](m['read_json'](m['SPEC']),m['read_json'](m['SCREEN']));print('predecessors verified or pending:',m['ancestors_ready']())"
    subprocess.run([cmd[0],'-c',check,cmd[2],commit],cwd=root,env=envvars,check=True,stdout=sys.stderr)
    receipt=dict(host=socket.gethostname(),release=str(root),commit=commit,bundle_sha256=bundle_hash,controller_sha256=sha(sub/'queue_after_receiver.py'),
                 plan_sha256=sha(sub/'training_plan.json'),screen_sha256=sha(sub/'training_game_screen.json'),command=cmd)
    def publish(name,content):
        with (ops/name).open('x') as f:json.dump(content,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
    publish('start_intent.json',receipt)
    with (ops/'controller.log').open('xb') as log:p=subprocess.Popen(cmd,cwd=root,env=envvars,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    receipt.update(pid=p.pid,created=psutil.Process(p.pid).create_time(),utc=datetime.now(timezone.utc).isoformat());publish('launch_receipt.json',receipt)
    for _ in range(60):
        if p.poll() is not None: raise RuntimeError(f'Controller exited {p.returncode}; inspect {ops}/controller.log')
        if (ops/'status.json').is_file():
            print(json.dumps(dict(receipt=receipt,stage=json.loads((ops/'status.json').read_bytes())),indent=2));return
        time.sleep(.25)
    raise RuntimeError('No verified initial controller state')


if __name__=='__main__': deploy(*sys.argv[1:])
