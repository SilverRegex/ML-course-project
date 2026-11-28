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
from preflight import check_rows, launcher
sys.path.insert(0, str(ROOT/'research/pass_frame_ops'))
import controller as admission
from run_next_iteration_after_current import preflight_plan, admitted_plan, launcher_command, verify_complete

p = admission.prior
OPS = ROOT/'out/neural/temporal_error_sharing'
PREVIOUS = p.BASE/'release-clock-69d61d17c324/out/neural/release_clock_alignment'
PREVIOUS_PLAN = '302c1a2ea5bba574e37ab40b8dd90141797d012973d57adcc918660beeb46464'


def require(ok, message):
    if not ok: raise ValueError(message)


def remaining_devices(inventory, peer_rows):
    """Exclude even completed peer allocations to eliminate the exit/reap race."""
    if len(peer_rows)!=4 or any(state not in ('running','complete') for _,_,state in peer_rows):
        raise ValueError('Peer still has pending assignments or failed')
    reserved = set()
    for i, uuid, _ in peer_rows:
        require(inventory.get(i)==uuid and i not in reserved,'Unsettled or duplicated device identity')
        reserved.add(i)
    return sorted(set(inventory)-reserved)


def admission_devices():
    devices=launcher.query_gpus()
    ids={v['index']:v['uuid'] for v in p.read_json(ROOT/'research/discovery_remote_20261127/startup_snapshot.json')['inventory']}
    admission.validate_inventory(devices,ids)
    phase=PREVIOUS/'full'; spec=p.read_json(phase/'plan.json'); state=p.read_json(phase/'state.json'); rows=[]
    require(p.digest(phase/'plan.json')==PREVIOUS_PLAN and state['plan_id']==spec['plan_id'],'Unknown peer plan')
    owner=p.read_json(PREVIOUS/'owner.json'); start=p.read_json(ROOT/'research/release_clock_alignment/verified_start.json')['start']; peer_stage=p.read_json(PREVIOUS/'status.json')['stage'];require(all(owner[k]==start[k] for k in ('command','created','commit','pid')) and peer_stage in ('full_running','complete'),'Peer controller identity or state differs')
    if peer_stage!='complete':
        proc=psutil.Process(owner['pid']);require(abs(proc.create_time()-owner['created'])<.01 and proc.cmdline()==owner['command'],'Peer controller is not the recorded live process')
    known={str(phase)}; jobs=launcher.validate_jobs(p.read_json(PREVIOUS/'full_plan.json'))
    require({j.name for j in jobs}==set(state['jobs']),'Unknown peer trainer')
    for j in jobs:
        rec=p.read_json(phase/'jobs'/(j.name+'.json'));dest=phase/'runs'/j.name
        launcher.validate_record(rec,spec,j,dest);known.add(str(dest));rows.append((rec['gpu'],rec['gpu_uuid'],state['jobs'][j.name]['state']))
    other=set(admission.other_launchers(launcher.process_inventory(),OPS));require(other<=known,'Unrecognized competing project owner: '+str(other-known))
    chosen=remaining_devices(ids,rows);require(chosen and len(chosen)<=4,'Invalid GPU partition');return {i:ids[i] for i in chosen}


def train_phase(plan, short, commit):
    label='preflight' if short else 'full'; dest=OPS/label; spec=OPS/(label+'_plan.json'); p.publish(spec,plan)
    allowed=admission_devices();jobs=launcher.validate_jobs(plan)
    require(shutil.disk_usage(OPS).free>20*2**30,'Insufficient remote experiment storage')
    cmd=launcher_command(spec,dest,p.CACHE);cmd[cmd.index('--parallel')+1]=str(len(allowed));cmd[cmd.index('--workers')+1]='0' if short else '2';cmd+=['--gpus',*map(str,sorted(allowed))]
    p.publish(OPS/(label+'_command.json'),dict(argv=cmd,allowed=allowed,excludes_peer_plan=PREVIOUS_PLAN));p.status(OPS,label+'_running',state=str(dest/'state.json'))
    with (OPS/(label+'_launcher.log')).open('x') as f:subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
    sch=p.read_json(dest/'plan.json');require(p.completed_queue(dest,sch,[j.name for j in jobs]),'Incomplete '+label);reports={}
    for j,row in zip(jobs,plan['jobs'],strict=True):
        run=dest/'runs'/j.name;record=p.read_json(dest/'jobs'/(j.name+'.json'));launcher.validate_record(record,sch,j,run)
        require(allowed.get(record['gpu'])==record['gpu_uuid'] and launcher.completion(run,j,record),'Foreign run or physical GPU')
        cond=p.read_json(run/'conditions.json');sources=launcher.training_source_hashes(ROOT/'scripts/train_leading.py',jobs=[j]);require(cond['git_commit']==commit and sources==cond['training_identity']['source_sha256'] and cond['training_plays']==(128 if short else 12544) and cond['normalization']['contract_sha256']==p.NORM,'Unverified source or cohort')
        import json
        epochs=[json.loads(s) for s in (run/'epochs.jsonl').read_text().splitlines()];peak=admission.epoch_checks(epochs,j);require(all('position_loss' in e['train_components'] for e in epochs),'Missing training component')
        verify_complete(run,row,preflight=short,expected_sources=sources);e=admission.replay(run,OPS/'replay'/label/j.name,row,commit,short)
        reports[j.name]=dict(model=j.model,controls=j.controls,seed=j.seed,rmse=e['replay_rmse_yards'],evaluation=e,peak_gpu_memory_bytes=peak,gpu=record['gpu'],gpu_uuid=record['gpu_uuid']);print(label,j.name,reports[j.name]['rmse'],flush=True)
    p.publish(OPS/(label+'_acceptance.json'),reports);return list(reports.values())


def run(commit):
    require(socket.gethostname()==p.HOST and ROOT==p.BASE/('temporal-sharing-'+commit[:12]) and os.environ.get('CUDA_VISIBLE_DEVICES')=='','Wrong training release, host or controller device')
    git=lambda *a:subprocess.check_output(['git',*a],cwd=ROOT,text=True).strip()
    require(git('rev-parse','HEAD')==commit and not git('status','--porcelain','--untracked-files=no'),'Not the frozen release')
    with p.claim(OPS,dict(pid=os.getpid(),created=psutil.Process().create_time(),command=psutil.Process().cmdline(),commit=commit)):
        try:
            plan=p.read_json(HERE/'training_plan.json');short=preflight_plan(plan);c=p.read_json(OPS/'cpu_receipt.json'); require(c['plan_sha256']==p.digest(HERE/'training_plan.json') and c['cache_sha256']==p.CACHE,'Invalid CPU acceptance');check_rows(c['jobs'],launcher.validate_jobs(short))
            profiles=train_phase(short,True,commit);train_phase(admitted_plan(plan,profiles),False,commit)
            from compare import compare
            compare(OPS);p.status(OPS,'complete',result_sha256=p.digest(OPS/'comparison/result.json'))
        except BaseException as exc:p.status(OPS,'failed',error=repr(exc));raise

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--remote',required=True);run(ap.parse_args().remote)
