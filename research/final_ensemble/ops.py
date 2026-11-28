"""Detached bounded-storage scheduler for the corrected final submission fits."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE))
from common import RUN,put,read,sha,require

PYTHON=ROOT/'.venv-neural/bin/python'
RELEASE=RUN/'source'


def publish(path,value):
    tmp=path.with_suffix('.partial');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def inventory():
    output=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free','--format=csv,noheader,nounits'],text=True)
    return {int(i):dict(uuid=u,free_mib=int(m)) for line in output.strip().splitlines() for i,u,m in [line.split(', ')]}


def env(uuid=None):
    return dict(os.environ,CUDA_VISIBLE_DEVICES='' if uuid is None else uuid,PYTHONDONTWRITEBYTECODE='1',
        PYTHONHASHSEED='0',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='3',MKL_NUM_THREADS='3',NUMEXPR_NUM_THREADS='1',
        CUBLAS_WORKSPACE_CONFIG=':4096:8')


def stage():
    require(not RELEASE.exists(),'Source already staged; inspect existing controller')
    RELEASE.mkdir(parents=True);files={}
    # Only the execution closure, not historical research checkouts or caches.
    from train import sources
    import heads  # Include the correction/energy execution dependencies in the closure.
    names=set(sources())|set(heads.SOURCE_FILES)|{str(p.relative_to(ROOT)) for p in HERE.glob('*.py')}
    names.update(('research/final_ensemble/archive.py',))
    for name in sorted(names):
        p=ROOT/name;require(p.is_file(),f'Missing frozen dependency {name}')
        target=RELEASE/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target);files[name]=sha(target)
    for p in HERE.glob('*.md'):
        target=RELEASE/p.relative_to(ROOT);shutil.copyfile(p,target);files[str(p.relative_to(ROOT))]=sha(target)
    p=HERE/'game_folds.json';target=RELEASE/p.relative_to(ROOT);shutil.copyfile(p,target);files[str(p.relative_to(ROOT))]=sha(target)
    for name in ('data','runtime'):(RELEASE/name).symlink_to(ROOT/name,target_is_directory=True)
    put(RUN/'source_seal.json',dict(files=files,at_unix=time.time(),base_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()))


def verify_source():
    value=read(RUN/'source_seal.json')
    require(all(sha(RELEASE/p)==v for p,v in value['files'].items()),'Frozen release changed')


def plan():
    # Start final members first; all nine cross-fit members are equally mandatory.
    jobs=[]
    for seed in (0,1,2):
        for family in ('role','long','native'):
            jobs.append(dict(name=f'all18/{family}_seed{seed}',family=family,seed=seed,fold=0))
    for fold in (1,2,3):
        for family in ('role','long','native'):
            jobs.append(dict(name=f'fold_{fold}/{family}_seed0',family=family,seed=0,fold=fold))
    return jobs


def start(job,card):
    output=RUN/job['name'];log=RUN/'logs'/f"{job['name'].replace('/','_')}.log"
    command=[str(PYTHON),'-B','-u',str(RELEASE/'research/final_ensemble/train.py'),'fit','--model',job['family'],
             '--fold',str(job['fold']),'--seed',str(job['seed']),'--output',str(output),'--device','cuda','--threads','3']
    put(RUN/'intents'/f"{job['name'].replace('/','_')}.json",dict(argv=command,gpu=card,at_unix=time.time(),source=sha(RUN/'source_seal.json')))
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('x') as f:
        process=subprocess.Popen(command,cwd=RELEASE,env=env(card['uuid']),stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
    put(RUN/'processes'/f"{job['name'].replace('/','_')}.json",dict(pid=process.pid,argv=command,gpu=card,at_unix=time.time()))
    return process


def main(slots):
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/'controller.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(not (RUN/'controller.json').exists(),'Prior controller receipt exists; reconcile manually')
        verify_source();jobs=plan();put(RUN/'training_plan.json',dict(jobs=jobs,max_owned_per_gpu=slots,source=sha(RUN/'source_seal.json')))
        put(RUN/'controller.json',dict(pid=os.getpid(),argv=sys.argv,at_unix=time.time()))
        live={};done=[];failed=[];pending=list(jobs);begun=time.monotonic()
        while pending or live:
            verify_source()
            for name,(job,process,card) in list(live.items()):
                exit_=process.poll()
                if exit_ is None:continue
                if exit_!=0:
                    failed.append(dict(name=name,exit=exit_));del live[name];continue
                out=RUN/name;receipt=read(out/'fit.json');require(receipt['final_pass']==120 and not receipt['smoke'] and receipt['final_sha256']==sha(out/'final.pt'),'Invalid full result')
                done.append(name);del live[name]
                # Verified whole state moves only after final hash/count acceptance.
                helper=RELEASE/'research/final_ensemble/archive.py'
                require(helper.exists(),'Missing storage archival helper')
                logfile=RUN/'logs'/f"archive_{name.replace('/','_')}.log"
                with logfile.open('x') as stream:
                    result=subprocess.run([str(PYTHON),'-B',str(helper),'completed',str(out)],cwd=RELEASE,env=env(),stdout=stream,stderr=subprocess.STDOUT)
                require(result.returncode==0,'Completed-state archival failed; inspect before more launches')
            cards=inventory();free=shutil.disk_usage(RUN).free
            while pending:
                counts={i:sum(c['index']==i for _,_,c in live.values()) for i in cards}
                available=[i for i,c in cards.items() if counts[i]<slots and c['free_mib']>=14000]
                # Keep headroom for eight bounded states and atomic next-state writes.
                if not available or free<400*2**20:break
                i=min(available,key=lambda i:(counts[i],-cards[i]['free_mib'],i));job=pending.pop(0)
                card=dict(index=i,**cards[i]);process=start(job,card);live[job['name']]=(job,process,card)
                cards[i]['free_mib']-=10000;free-=100*2**20
            report=dict(stage='training' if pending or live else ('failed' if failed else 'backbones_complete'),at_unix=time.time(),
                elapsed_seconds=time.monotonic()-begun,completed=done,failed=failed,pending=[j['name'] for j in pending],running={},disk_free_bytes=shutil.disk_usage(RUN).free,alerts=[])
            for name,(job,process,card) in live.items():
                path=RUN/name/'epochs.jsonl';last={}
                if path.exists():
                    lines=path.read_text().splitlines()
                    if lines:last=json.loads(lines[-1])
                    if time.time()-path.stat().st_mtime>300:report['alerts'].append(f'{name} progress stale')
                report['running'][name]=dict(pid=process.pid,gpu=card,last=last)
            if report['disk_free_bytes']<400*2**20:report['alerts'].append('Disk admission paused below 400 MiB')
            publish(RUN/'status.json',report)
            with (RUN/'monitor.jsonl').open('a') as f:print(json.dumps(report),file=f)
            if not pending and not live:break
            time.sleep(20)
        require(not failed,'Some jobs failed; no automatic retries')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=('stage','run'));ap.add_argument('--slots-per-gpu',type=int,default=1);args=ap.parse_args()
    stage() if args.mode=='stage' else main(args.slots_per_gpu)
