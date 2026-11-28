"""Finish the entire authorized campaign after verified fits and consumers complete."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from common import ROOT,RUN,HERE,read,put,require,sha


def publish(path,value):
    temp=path.with_suffix('.partial');temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temp.replace(path)


def execute(name,script,*arguments,cwd=ROOT,threads=4,isolated=False):
    target=RUN/'finish'/name;require(not target.exists(),'Stage already attempted; inspect rather than refit or resubmit')
    target.mkdir(parents=True)
    command=[sys.executable,*(['-I'] if isolated else []),'-B','-u',str(script),*map(str,arguments)]
    put(target/'intent.json',dict(argv=command,cwd=str(cwd),source_sha256=sha(script),at_unix=time.time()))
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS=str(threads),MKL_NUM_THREADS=str(threads))
    with (target/'execution.log').open('x') as stream:
        child=subprocess.Popen(command,cwd=cwd,env=env,stdout=stream,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
    put(target/'process.json',dict(pid=child.pid,argv=command,at_unix=time.time()))
    while child.poll() is None:
        publish(RUN/'finish_status.json',dict(stage=name,child_pid=child.pid,at_unix=time.time(),log=str(target/'execution.log')))
        time.sleep(15)
    put(target/'exit.json',dict(exit=child.returncode,at_unix=time.time()))
    require(child.returncode==0,f'{name} failed; inspect {target}/execution.log')


def main():
    import psutil
    (RUN/'finish').mkdir(exist_ok=True)
    with (RUN/'finish_controller.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        put(RUN/'finish_controller.json',dict(pid=os.getpid(),at_unix=time.time(),argv=sys.argv,
              files={p.name:sha(p) for p in HERE.glob('*.py')}))
        while True:
            train=read(RUN/'status.json');post=read(RUN/'post_status.json')
            require(not train['failed'] and not post['failed'],'Upstream failure must be repaired explicitly')
            if train['stage']=='backbones_complete' and post['stage']=='complete':break
            alive={}
            for role,path in [('training','controller_start.json'),('post','post_start.json')]:
                pid=read(RUN/path)['pid']
                try:p=psutil.Process(pid);alive[role]=p.is_running() and p.status()!=psutil.STATUS_ZOMBIE
                except psutil.NoSuchProcess:alive[role]=False
            # A terminal controller is acceptable only once its receipt says complete.
            require(alive['training'] or train['stage']=='backbones_complete','Training controller stopped without completion')
            require(alive['post'] or post['stage']=='complete','Post controller stopped without completion')
            publish(RUN/'finish_status.json',dict(stage='waiting_for_models_and_forecasts',at_unix=time.time(),
              backbones_complete=len(train['completed']),post_complete=len(post['completed']),live=alive))
            time.sleep(30)
        frozen=RUN/'source/research/final_ensemble'
        selection=RUN/'selection';selection.mkdir(exist_ok=False)
        execute('freeze_selection',frozen/'selection.py','freeze-inputs','--runtime',RUN,'--assignment',HERE/'game_folds.json','--output',selection/'inputs.json')
        execute('prepare_selection',frozen/'selection.py','prepare','--manifest',selection/'inputs.json','--output',selection/'prepared')
        execute('select_ensemble',frozen/'selection.py','decide','--prepared',selection/'prepared','--output',selection/'decision')
        execute('build_delivery',HERE/'package.py')
        execute('verify_delivery',HERE/'isolate_delivery.py',isolated=True)
        execute('stage_official',HERE/'official.py','build')
        execute('local_gateway',HERE/'official.py','mock',threads=1)
        execute('submit_official',HERE/'official.py','submit',threads=1)
        result=read(RUN/'official/official_result.json')
        require(result['status']=='COMPLETE' and result['all_weeks_refit'] and result['private_score'] is not None,'Official final result missing')
        import kaggle
        verification=kaggle.api.get_submission(result['reference'])
        require(verification.status.name=='COMPLETE' and float(verification.private_score)==float(result['private_score']),
            'Independent official result query disagrees')
        put(RUN/'complete.json',dict(official_result_sha256=sha(RUN/'official/official_result.json'),
             submission=result['reference'],private_score=result['private_score'],all_weeks_refit=True,
             selection_sha256=sha(selection/'decision/decision.json'),at_unix=time.time()))
        publish(RUN/'finish_status.json',dict(stage='complete',at_unix=time.time(),result=result))


if __name__=='__main__':main()
