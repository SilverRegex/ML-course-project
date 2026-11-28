"""Adopt ongoing local fits and execute still-pending folds on authorized remote GPUs."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

from common import RUN,ROOT,HERE,read,put,sha,require
from ops import inventory,start,publish,verify_source
from archive import archive_completed_run

REMOTE='/AIRvePFS/dair/zcy-data/nfl-trajectory/final_ensemble_20261128/compute'
RPY='/AIRvePFS/dair/zcy-data/nfl-trajectory/envs/neural/bin/python'
SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','t_a800']


def remote(code,*args):
    result=subprocess.run(SSH+[shlex.join([RPY,'-c',code,*args])],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    require(result.returncode==0,'Remote action failed: '+result.stderr[-2000:])
    return json.loads(result.stdout)


def remote_inventory():
    return remote('import subprocess,json; s=subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,memory.free","--format=csv,noheader,nounits"],text=True); print(json.dumps([{ "index":int(a),"uuid":b,"free_mib":int(c)}for a,b,c in (l.split(", ")for l in s.strip().splitlines())]))')


def launch_remote(job,card):
    require(read(RUN/'gates/remote_long/gate_acceptance.json')['all_state_tensors_equal'],'Remote CUDA gate not accepted')
    code='''import subprocess,os,json,time,sys
from pathlib import Path
root=Path(sys.argv[1]);job=json.loads(sys.argv[2]);card=json.loads(sys.argv[3]);run=root/'runtime/final_ensemble';out=run/job['name'];log=run/'logs'/(job['name'].replace('/','_')+'.log');log.parent.mkdir(parents=True,exist_ok=True)
cmd=[sys.executable,'-B','-u',str(root/'research/final_ensemble/train.py'),'fit','--model',job['family'],'--fold',str(job['fold']),'--seed','0','--output',str(out),'--device','cuda','--threads','3']
intent=run/'remote_intents'/(job['name'].replace('/','_')+'.json');intent.parent.mkdir(exist_ok=True)
with intent.open('x')as f:json.dump(dict(argv=cmd,gpu=card,time=time.time()),f)
env=dict(os.environ,CUDA_VISIBLE_DEVICES=card['uuid'],CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='3',MKL_NUM_THREADS='3')
with log.open('x')as f:p=subprocess.Popen(cmd,cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
import psutil
rec=dict(pid=p.pid,creation_time=psutil.Process(p.pid).create_time(),argv=cmd,gpu=card)
with intent.with_name(intent.stem+'_process.json').open('x')as f:json.dump(rec,f)
print(json.dumps(rec))
'''
    receipt=remote(code,REMOTE,json.dumps(job),json.dumps(card))
    put(RUN/'remote_processes'/f"{job['name'].replace('/','_')}.json",receipt)
    return receipt


def remote_status(live):
    return remote('''import json,sys,psutil
from pathlib import Path
root=Path(sys.argv[1]);jobs=json.loads(sys.argv[2]);out={}
for name,rec in jobs.items():
 d=root/'runtime/final_ensemble'/name;p=d/'epochs.jsonl';last=json.loads(p.read_text().splitlines()[-1])if p.exists()and p.stat().st_size else {};alive=False
 try:
  proc=psutil.Process(rec['pid']);alive=proc.is_running()and proc.status()!=psutil.STATUS_ZOMBIE and proc.create_time()==rec['creation_time'] and proc.cmdline()==rec['argv']
 except psutil.NoSuchProcess:pass
 out[name]=dict(alive=alive,complete=(d/'fit.json').exists(),last=last)
print(json.dumps(out))''',REMOTE,json.dumps(live))


def collect_remote(name):
    destination=RUN/name;destination.mkdir(parents=True,exist_ok=True)
    cmd=['rsync','-a','--include=*/','--include=final.pt','--include=identity.json','--include=fit.json','--include=normalization.json','--include=epochs.jsonl','--exclude=*',
       '-e','ssh -o BatchMode=yes -o ConnectTimeout=10','t_a800:'+REMOTE+'/runtime/final_ensemble/'+name+'/',str(destination)+'/']
    subprocess.run(cmd,check=True,stdout=subprocess.DEVNULL)
    report=remote('''import json,hashlib,sys
from pathlib import Path
d=Path(sys.argv[1]);print(json.dumps({p.name:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()for p in d.iterdir()if p.is_file()and p.name in ('final.pt','identity.json','normalization.json','fit.json','epochs.jsonl')}))''',REMOTE+'/runtime/final_ensemble/'+name)
    require(set(report)=={'final.pt','identity.json','normalization.json','fit.json','epochs.jsonl'} and all(sha(destination/k)==v for k,v in report.items()),'Remote final transfer hashes differ')
    fit=read(destination/'fit.json');require(fit['final_sha256']==sha(destination/'final.pt') and fit['final_pass']==120 and not fit['smoke'],'Invalid remote fixed final')
    put(destination/'remote_final_receipt.json',dict(remote_root=REMOTE+'/runtime/final_ensemble/'+name,files=report,states_retained_remote=True))


def handoff():
    import psutil,signal
    pid=read(RUN/'controller_start.json')['pid'];process=psutil.Process(pid)
    require(str(HERE/'ops.py') in process.cmdline(),'Wrong controller process')
    process.send_signal(signal.SIGSTOP)
    status=read(RUN/'status.json');require(not status['completed'] and not status['failed'],'Handoff expected prior to first completion')
    pending={j['name']:j for j in read(RUN/'training_plan.json')['jobs'] if j['name'] in status['pending']}
    require(len(pending)==10 and all(n.startswith('fold_')or n=='all18/native_seed2' for n in pending),'Unexpected pending ownership')
    for name,entry in status['running'].items():
        child=psutil.Process(entry['pid']);require(child.is_running() and str(RUN/name) in child.cmdline(),'Trainer identity mismatch')
        entry['creation_time']=child.create_time();entry['argv']=child.cmdline()
    put(RUN/'dispatch_handoff.json',dict(prior_controller=pid,prior_status=status,pending=pending,at_unix=time.time()))
    process.send_signal(signal.SIGTERM);process.send_signal(signal.SIGCONT)
    process.wait(timeout=10)
    print('Controller retired; all eight training processes retained',flush=True)


def run():
    import psutil
    with (RUN/'controller.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        hand=read(RUN/'dispatch_handoff.json');local={}
        plan={j['name']:j for j in read(RUN/'training_plan.json')['jobs']}
        for name,entry in hand['prior_status']['running'].items():
            p=psutil.Process(entry['pid']);require(p.create_time()==entry['creation_time'] and p.cmdline()==entry['argv'],'Cannot adopt local trainer')
            local[name]=(plan[name],p,entry['gpu'])
        pending=list(hand['pending'].values());remote_live={};done=[];failed=[];archiving={};pool=ThreadPoolExecutor(3)
        put(RUN/'dispatch_controller.json',dict(pid=os.getpid(),at_unix=time.time()))
        begun=time.monotonic()
        while pending or local or remote_live or archiving:
            verify_source()
            for name,(job,process,card) in list(local.items()):
                try:alive=process.is_running() and process.status()!=psutil.STATUS_ZOMBIE
                except psutil.NoSuchProcess:alive=False
                if alive:continue
                d=RUN/name
                if not (d/'fit.json').exists():failed.append(dict(name=name,error='local trainer exited without final receipt'))
                else:
                    rec=read(d/'fit.json');require(rec['final_pass']==120 and rec['final_sha256']==sha(d/'final.pt'),'Invalid adopted final')
                    archiving[name]=pool.submit(archive_completed_run,d)
                del local[name]
            for name,future in list(archiving.items()):
                if future.done():future.result();done.append(name);del archiving[name]
            if remote_live:
                states=remote_status(remote_live)
                for name,state in states.items():
                    if state['complete']:
                        collect_remote(name);done.append(name);del remote_live[name]
                    elif not state['alive']:failed.append(dict(name=name,error='remote trainer stopped without final receipt'));del remote_live[name]
                    else:remote_live[name]['last']=state['last']
            # Use newly freed local cards immediately, with the ninth final member first.
            for job in list(pending):
                cards=inventory();used={card['index']for _,_,card in local.values()};available=[i for i,c in cards.items()if i not in used and c['free_mib']>=14000]
                if available:
                    i=max(available,key=lambda i:cards[i]['free_mib']);card=dict(index=i,**cards[i]);child=start(job,card);p=psutil.Process(child.pid);local[job['name']]=(job,p,card);pending.remove(job)
            if any(j['fold']for j in pending):
                cards=remote_inventory();used={rec['gpu']['index']for rec in remote_live.values()}
                for job in list(pending):
                    if not job['fold']:continue
                    eligible=[c for c in cards if c['index'] not in used and c['free_mib']>=14000]
                    if not eligible:break
                    card=max(eligible,key=lambda c:c['free_mib']);receipt=launch_remote(job,card);remote_live[job['name']]=receipt;used.add(card['index']);pending.remove(job)
            running={}
            for name,(job,p,card)in local.items():
                path=RUN/name/'epochs.jsonl';lines=path.read_text().splitlines()if path.exists()else[]
                running[name]=dict(pid=p.pid,gpu=card,last=json.loads(lines[-1])if lines else {},host='local')
            for name,rec in remote_live.items():running[name]=dict(pid=rec['pid'],gpu=rec['gpu'],last=rec.get('last',{}),host='t_a800')
            report=dict(stage='training'if pending or running or archiving else ('failed'if failed else 'backbones_complete'),at_unix=time.time(),elapsed_seconds=time.monotonic()-begun,
                completed=done,failed=failed,pending=[j['name']for j in pending],running=running,archiving=list(archiving),disk_free_bytes=__import__('shutil').disk_usage(RUN).free,alerts=[])
            publish(RUN/'status.json',report)
            with (RUN/'dispatch_monitor.jsonl').open('a')as f:print(json.dumps(report),file=f)
            if not pending and not running and not archiving:break
            time.sleep(20)
        require(not failed,'Dispatch recorded failures; inspect before recovery')


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='handoff':handoff()
    else:run()
