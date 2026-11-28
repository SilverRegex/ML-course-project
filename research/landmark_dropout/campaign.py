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
OPS = ROOT/'out/neural/landmark_dropout'
PREVIOUS = p.BASE/'release-clock-69d61d17c324/out/neural/release_clock_alignment'
PREVIOUS_PLAN = '302c1a2ea5bba574e37ab40b8dd90141797d012973d57adcc918660beeb46464'


def require(ok, message):
    if not ok: raise ValueError(message)


TEMPORAL = p.BASE/'temporal-sharing-5c569f017e97/out/neural/temporal_error_sharing'
TEMPORAL_COMMAND = 'f3fc2ee08a11cc00ce5878136f3039dcdae5f8e941da8f84a5f2f5530a9e2c61'


def controller_stage(ops, campaign):
    start = p.read_json(ROOT/'research'/campaign/'verified_start.json')['start']
    owner = p.read_json(ops/'owner.json'); stage = p.read_json(ops/'status.json')['stage']
    require(stage in ('full_running','complete') and all(owner[k]==start[k] for k in ('pid','created','command','commit')), 'Unknown peer controller')
    if stage != 'complete':
        proc = psutil.Process(owner['pid']); require(abs(proc.create_time()-owner['created'])<.01 and proc.cmdline()==owner['command'], 'Lost peer controller')


def admission_devices():
    ids = {v['index']:v['uuid'] for v in p.read_json(ROOT/'research/discovery_remote_20261127/startup_snapshot.json')['inventory']}
    admission.validate_inventory(launcher.query_gpus(),ids)
    controller_stage(TEMPORAL,'temporal_error_sharing'); controller_stage(PREVIOUS,'release_clock_alignment')
    require(p.digest(TEMPORAL/'full_command.json')==TEMPORAL_COMMAND, 'Unknown temporal reservation')
    permanent = {int(k):v for k,v in p.read_json(TEMPORAL/'full_command.json')['allowed'].items()}
    require(len(permanent)==4 and all(ids[k]==v for k,v in permanent.items()), 'Peer GPU remapping')
    processes = launcher.process_inventory(); peers = set(admission.other_launchers(processes,OPS)); known=set(); blocked=set(permanent)
    for phase in (TEMPORAL/'full',PREVIOUS/'full'):
        spec=p.read_json(phase/'plan.json'); states=p.read_json(phase/'state.json'); known.add(str(phase))
        if phase.parent==PREVIOUS: require(p.digest(phase/'plan.json')==PREVIOUS_PLAN,'Unknown clock reservation')
        jobs=launcher.validate_jobs(p.read_json(phase.parent/'full_plan.json'))
        require(states['plan_id']==spec['plan_id'] and {j.name for j in jobs}==set(states['jobs']), 'Unknown trainer roster')
        for j in jobs:
            state=states['jobs'][j.name]['state']; require(state in ('complete','running','pending'),'Failed peer trainer')
            record=phase/'jobs'/(j.name+'.json'); dest=phase/'runs'/j.name; known.add(str(dest))
            if state=='pending':
                require(phase.parent==TEMPORAL,'Unassigned clock job could compete'); continue
            row=p.read_json(record);launcher.validate_record(row,spec,j,dest);i=row['gpu'];require(ids[i]==row['gpu_uuid'],'Foreign physical assignment')
            if phase.parent==TEMPORAL: require(i in permanent,'Temporal job escaped reservation')
            else:
                require(i not in permanent,'Conflicting predecessor reservations')
                if state=='running' or str(dest) in peers:blocked.add(i)
    require(peers<=known,'Unknown live project trainer: '+str(peers-known))
    chosen={i:ids[i] for i in ids if i not in blocked};require(1<=len(chosen)<=4,'No eligible disjoint device')
    return chosen


def train_phase(plan, short, commit):
    label='preflight' if short else 'full'; dest=OPS/label; spec=OPS/(label+'_plan.json'); p.publish(spec,plan)
    allowed=admission_devices();jobs=launcher.validate_jobs(plan)
    require(shutil.disk_usage(OPS).free>20*2**30,'Insufficient remote experiment storage')
    cmd=launcher_command(spec,dest,p.CACHE);cmd[cmd.index('--parallel')+1]=str(len(allowed));cmd[cmd.index('--workers')+1]='0' if short else '2';cmd+=['--gpus',*map(str,sorted(allowed))]
    p.publish(OPS/(label+'_command.json'),dict(argv=cmd,allowed=allowed,temporal_reservation=TEMPORAL_COMMAND,clock_plan=PREVIOUS_PLAN));p.status(OPS,label+'_running',state=str(dest/'state.json'))
    with (OPS/(label+'_launcher.log')).open('x') as f:subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
    sch=p.read_json(dest/'plan.json');require(p.completed_queue(dest,sch,[j.name for j in jobs]),'Incomplete '+label);reports={}
    for j,row in zip(jobs,plan['jobs'],strict=True):
        run=dest/'runs'/j.name;record=p.read_json(dest/'jobs'/(j.name+'.json'));launcher.validate_record(record,sch,j,run)
        require(allowed.get(record['gpu'])==record['gpu_uuid'] and launcher.completion(run,j,record),'Foreign run or physical GPU')
        cond=p.read_json(run/'conditions.json');sources=launcher.training_source_hashes(ROOT/'scripts/train_leading.py',jobs=[j]);require(cond['git_commit']==commit and sources==cond['training_identity']['source_sha256'] and cond['training_plays']==(128 if short else 12544) and cond['normalization']['contract_sha256']==p.NORM,'Unverified source or cohort')
        import json
        epochs=[json.loads(s) for s in (run/'epochs.jsonl').read_text().splitlines()];peak=admission.epoch_checks(epochs,j);require(all({'position_loss','motion_loss','hidden_play_fraction'}<=e['train_components'].keys() and (e['train_components']['hidden_play_fraction']==0. if j.controls['landmarks']=='continuous' else .15<e['train_components']['hidden_play_fraction']<.85) for e in epochs),'Missing Gaussian components or wrong mask fraction')
        verify_complete(run,row,preflight=short,expected_sources=sources);e=admission.replay(run,OPS/'replay'/label/j.name,row,commit,short)
        reports[j.name]=dict(model=j.model,controls=j.controls,seed=j.seed,rmse=e['replay_rmse_yards'],evaluation=e,peak_gpu_memory_bytes=peak,gpu=record['gpu'],gpu_uuid=record['gpu_uuid']);print(label,j.name,reports[j.name]['rmse'],flush=True)
    p.publish(OPS/(label+'_acceptance.json'),reports);return list(reports.values())


def run(commit):
    require(socket.gethostname()==p.HOST and ROOT==p.BASE/('landmark-dropout-'+commit[:12]) and os.environ.get('CUDA_VISIBLE_DEVICES')=='','Wrong training release, host or controller device')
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
