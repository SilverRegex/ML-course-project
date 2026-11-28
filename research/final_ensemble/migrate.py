"""Move four slow owned remote fits to currently idle local A800s."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from common import RUN,ROOT,HERE,put,read,require,sha
from dispatch import remote,REMOTE,RPY

JOBS=[('fold_1/role_seed0',0),('fold_2/long_seed0',3),('fold_2/role_seed0',6),('fold_1/native_seed0',7)]


def one(name,device):
    receipt=read(RUN/'remote_processes'/f"{name.replace('/','_')}.json")
    info=remote('''import json,sys,psutil,signal,hashlib
from pathlib import Path
root=Path(sys.argv[1]);name=sys.argv[2];rec=json.loads(sys.argv[3]);d=root/'runtime/final_ensemble'/name
p=psutil.Process(rec['pid']);assert p.create_time()==rec['creation_time']and p.cmdline()==rec['argv']
assert not(d/'fit.json').exists();p.send_signal(signal.SIGSTOP)
ptr=json.loads((d/'state/latest.json').read_bytes());path=d/'state'/ptr['file'];assert hashlib.file_digest(path.open('rb'),'sha256').hexdigest()==ptr['sha256']
print(json.dumps(dict(pointer=ptr,identity_sha256=hashlib.file_digest((d/'identity.json').open('rb'),'sha256').hexdigest(),at_unix=__import__('time').time())))''',REMOTE,name,json.dumps(receipt))
    directory=RUN/name;directory.mkdir(parents=True,exist_ok=False)
    # Preserve the suspended remote trainer and its exact committed state until
    # the local continuation is accepted and mirrored back. It executes no steps.
    command=['rsync','-a','--include=*/','--include=identity.json','--include=normalization.json','--include=epochs.jsonl',
        '--include=latest.json','--include='+info['pointer']['file'],'--exclude=*','-e','ssh -o BatchMode=yes -o ConnectTimeout=10',
        't_a800:'+REMOTE+'/runtime/final_ensemble/'+name+'/',str(directory)+'/']
    subprocess.run(command,check=True,stdout=subprocess.DEVNULL)
    require(sha(directory/'identity.json')==info['identity_sha256'] and sha(directory/'state'/info['pointer']['file'])==info['pointer']['sha256'],'Migration input transfer changed')
    from ops import inventory
    card=inventory()[device];require(card['free_mib']>=16000,'Migration card no longer free')
    intent=dict(remote_process=receipt,remote_root=REMOTE+'/runtime/final_ensemble/'+name,completed_pass=info['pointer']['completed_pass'],
       identity_sha256=info['identity_sha256'],state_pointer_sha256=sha(directory/'state/latest.json'),actual_local_gpu=dict(index=device,**card),
       remote_suspended=True,reason='Measured remote co-tenancy slower than newly free local A800; preserve committed state and budget')
    put(directory/'migration_intent.json',intent)
    log=RUN/'logs'/f"migrated_{name.replace('/','_')}.log";cmd=[sys.executable,'-B','-u',str(HERE/'continue_fit.py'),str(directory)]
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=card['uuid'],CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='3',MKL_NUM_THREADS='3')
    with log.open('x')as stream:child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
    put(directory/'migration_process.json',dict(pid=child.pid,argv=cmd,at_unix=time.time()))
    result=child.wait();require(result==0,'Migration continuation failed; remote remains safely suspended')
    final=read(directory/'fit.json');require(final['final_pass']==120 and final['final_sha256']==sha(directory/'final.pt'),'Migration final invalid')
    # Fit receipt is sent last, after full state and model hashes are verifiable.
    subprocess.run(['rsync','-a','--exclude=fit.json','--exclude=post_acceptance.json','--exclude=heads','--exclude=storage_archive*',
       '-e','ssh -o BatchMode=yes -o ConnectTimeout=10',str(directory)+'/', 't_a800:'+REMOTE+'/runtime/final_ensemble/'+name+'/'],check=True,stdout=subprocess.DEVNULL)
    remote('''import json,hashlib,sys,psutil,signal
from pathlib import Path
d=Path(sys.argv[1]);rec=json.loads(sys.argv[2]);expect=json.loads(sys.argv[3]);assert hashlib.file_digest((d/'final.pt').open('rb'),'sha256').hexdigest()==expect['final_sha256']
ptr=json.loads((d/'state/latest.json').read_bytes());assert ptr['completed_pass']==120 and hashlib.file_digest((d/'state'/ptr['file']).open('rb'),'sha256').hexdigest()==ptr['sha256']
with(d/'fit.json').open('x')as f:json.dump(expect,f,indent=2)
p=psutil.Process(rec['pid']);assert p.create_time()==rec['creation_time'];p.send_signal(signal.SIGTERM);p.send_signal(signal.SIGCONT)
print(json.dumps(dict(final_mirrored=True,remote_original_terminated=True)))''',REMOTE+'/runtime/final_ensemble/'+name,json.dumps(receipt),json.dumps(final))
    from archive import archive_completed_run
    archive_completed_run(directory)
    put(directory/'migration_complete.json',dict(final_sha256=final['final_sha256'],remote_final_reconciled=True,at_unix=time.time()))


if __name__=='__main__':
    with ThreadPoolExecutor(4)as pool:
        for result in pool.map(lambda pair:one(*pair),JOBS):print(result,flush=True)
