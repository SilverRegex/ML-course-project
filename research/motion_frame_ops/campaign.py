"""Run the four immutable jobs on t_a800, disjoint from the previously assigned queue."""
import argparse
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys

import psutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from preflight import check_rows, cpu, validated_plan, launcher
sys.path.insert(0, str(ROOT/'research/pass_frame_ops'))
import controller as admission
from run_next_iteration_after_current import preflight_plan, admitted_plan, launcher_command, verify_complete

p = admission.prior
OPS = ROOT/'out/neural/motion_frame_ops'
from device_policy import Reservations


def require(ok, message):
    if not ok:raise ValueError(message)


def train_phase(plan, short, commit):
    label='preflight' if short else 'full'; dest=OPS/label; spec=OPS/(label+'_plan.json'); p.publish(spec,plan)
    policy=Reservations(); policy.allowed(launcher.query_gpus()); allowed=policy.fixed; jobs=launcher.validate_jobs(plan)
    require(shutil.disk_usage(OPS).free>20*2**30,'Insufficient remote experiment storage')
    cmd=launcher_command(spec,dest,p.CACHE);cmd[cmd.index(str(ROOT/'scripts/run_leading_experiments.py'))]=str(HERE/'admitted_launcher.py');cmd[cmd.index('--parallel')+1]='2';cmd[cmd.index('--workers')+1]='0' if short else '2';cmd+=['--gpus',*map(str,sorted(allowed))]
    p.publish(OPS/(label+'_command.json'),dict(argv=cmd,allowed=allowed,reservation_policy=p.digest(HERE/'device_policy.py'),admission_wrapper=p.digest(HERE/'admitted_launcher.py')));p.status(OPS,label+'_running',state=str(dest/'state.json'))
    with (OPS/(label+'_launcher.log')).open('x') as f:subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
    sch=p.read_json(dest/'plan.json');require(p.completed_queue(dest,sch,[j.name for j in jobs]),'Incomplete '+label);reports={}
    for j,row in zip(jobs,plan['jobs'],strict=True):
        run=dest/'runs'/j.name;record=p.read_json(dest/'jobs'/(j.name+'.json'));launcher.validate_record(record,sch,j,run)
        require(allowed.get(record['gpu'])==record['gpu_uuid'] and launcher.completion(run,j,record),'Foreign run or physical GPU')
        cond=p.read_json(run/'conditions.json');sources=launcher.training_source_hashes(ROOT/'scripts/train_leading.py',jobs=[j]);require(cond['git_commit']==commit and sources==cond['training_identity']['source_sha256'] and cond['training_plays']==(128 if short else 12544) and cond['normalization']['contract_sha256']==p.NORM,'Unverified source or cohort')
        import json
        epochs=[json.loads(s) for s in (run/'epochs.jsonl').read_text().splitlines()];peak=admission.epoch_checks(epochs,j);require(all({'position_loss','motion_loss'}<=e['train_components'].keys() for e in epochs),'Missing Gaussian components')
        verify_complete(run,row,preflight=short,expected_sources=sources);e=admission.replay(run,OPS/'replay'/label/j.name,row,commit,short)
        require('src/nfl_motion_frame.py' in sources and e['training_source_sha256']==sources,'Motion model missing from frozen replay');reports[j.name]=dict(model=j.model,controls=j.controls,seed=j.seed,rmse=e['replay_rmse_yards'],evaluation=e,peak_gpu_memory_bytes=peak,gpu=record['gpu'],gpu_uuid=record['gpu_uuid']);print(label,j.name,reports[j.name]['rmse'],flush=True)
    p.publish(OPS/(label+'_acceptance.json'),reports);return list(reports.values())


def run(commit):
    require(socket.gethostname()==p.HOST and ROOT==p.BASE/('motion-frame-'+commit[:12]) and os.environ.get('CUDA_VISIBLE_DEVICES')=='','Wrong training release, host or controller device')
    git=lambda *a:subprocess.check_output(['git',*a],cwd=ROOT,text=True).strip()
    require(git('rev-parse','HEAD')==commit and not git('status','--porcelain','--untracked-files=no'),'Not the frozen release')
    with p.claim(OPS,dict(pid=os.getpid(),created=psutil.Process().create_time(),command=psutil.Process().cmdline(),commit=commit)):
        try:
            p.status(OPS,'checking_reservations');policy=Reservations();policy.wait_for_peer_assignments();plan=validated_plan();short=preflight_plan(plan);p.status(OPS,'cpu_running',log=str(OPS/'controller.log'));c=cpu(OPS/'cpu',commit);p.publish(OPS/'cpu_receipt.json',c); require(c['plan_sha256']==p.digest(HERE/'training_plan.json') and c['cache_sha256']==p.CACHE,'Invalid CPU acceptance');check_rows(c['jobs'],launcher.validate_jobs(short),commit)
            profiles=train_phase(short,True,commit);train_phase(admitted_plan(plan,profiles),False,commit)
            from compare import compare
            compare(OPS);p.status(OPS,'complete',result_sha256=p.digest(OPS/'comparison/result.json'))
        except BaseException as exc:p.status(OPS,'failed',error=repr(exc));raise

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--remote',required=True);run(ap.parse_args().remote)
