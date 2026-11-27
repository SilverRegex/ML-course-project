"""Gate the fixed four-job campaign on CPU, actual CUDA and immutable raw replays."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time

import psutil

ROOT=Path(__file__).resolve().parents[2]; HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'research/pass_frame_ops'),str(ROOT/'research/pass_frame_registry'),str(ROOT/'scripts'),str(ROOT/'src')]
import controller as parent
import cpu_preflight
from run_next_iteration_after_current import admitted_plan, preflight_plan, launcher_command, verify_complete

prior=parent.prior; launcher=parent.launcher
CACHE=prior.CACHE; EXPECTED='5c817def2f9c008d4110490c97f64fb4fa903bc9'
OWNER=ROOT/'research/role_replication_ops/remote_start.json'
OPS=ROOT/'out/neural/scene_relative_risk'

def check(ok,message):
    if not ok:raise ValueError(message)


def closures(jobs):
    tr=ROOT/'scripts/train_leading.py'; return {j.name:launcher.training_source_hashes(tr,jobs=[j]) for j in jobs}


def cpu(root):
    plan=prior.read_json(HERE/'training_plan.json'); small=preflight_plan(plan); jobs=launcher.validate_jobs(small); root.mkdir(parents=True,exist_ok=False)
    settings=dict(root=str(root),python=sys.executable,trainer=str(ROOT/'scripts/train_leading.py'),cache=str(ROOT/'data/cache/leading_reference'),batch_size=64,workers=0,threads=2)
    check(launcher.validate_assets(jobs,Path(settings['cache']),Path(settings['trainer']))==CACHE,'Wrong preflight data')
    # A bounded gate keeps only the input receipts, epochs, and validated raw predictions.
    def gate(job):
        row=cpu_preflight.run_job(job,settings);d=root/'runs'/job.name
        for n in ('training_state','best.pt','final.pt'):
            p=d/n
            if p.is_dir():shutil.rmtree(p)
            elif p.exists():p.unlink()
        print(job.name,row['optimizer_updates'],row['evaluation']['raw_target_rows'],flush=True);return row
    with ThreadPoolExecutor(max_workers=2) as pool: rows=list(pool.map(gate,jobs))
    verify_cpu(rows,jobs);prior.publish(root/'receipt.json',dict(plan_sha256=prior.digest(HERE/'training_plan.json'),jobs=rows))


def verify_cpu(rows,jobs):
    sources=closures(jobs); check([r['job'] for r in rows]==[j.name for j in jobs],'Wrong CPU roster')
    for j,r in zip(jobs,rows,strict=True):
        e=r['evaluation']; check(e['model']==j.model and e['controls']==j.controls and e['seed']==j.seed and e['training_source_sha256']==sources[j.name] and 'src/nfl_scene_risk.py' in sources[j.name] and e['training_backend']=='cpu' and e['cache_sha256']==CACHE and e['normalization_contract_sha256']==prior.NORM and e['raw_target_rows']==1205 and e['epoch']==2 and r['optimizer_updates']==4 and e['absolute_difference_yards']<2e-6,'Incomplete CPU gate '+j.name)
    check(len({r['parameters'] for r in rows})==1 and len({r['evaluation']['run_split_sha256'] for r in rows})==1,'Unmatched CPU controls')


def predecessor():
    owner=prior.read_json(OWNER)['receipt']; root=Path(owner['root']);check(owner['source_commit']==EXPECTED and root==parent.BASE/'role-replication-seeds12-5c817de/out/neural/discovery_role_replication','Wrong previous campaign')
    while True:
        status=prior.read_json(root/'status.json'); proc=launcher.process_inventory();matching=[p for p in proc if p.pid==owner['pid'] and abs(p.created-owner['created'])<.01];check(not matching or list(matching[0].command)==owner['command'],'Predecessor identity changed')
        check(status['stage']!='failed' and (matching or status['stage']=='complete'),'Failed or disappeared predecessor')
        other=parent.other_launchers(proc,OPS)
        if status['stage']=='complete' and not matching and not other:
            accepted=prior.read_json(root/'full_acceptance.json');check(len(accepted)==6 and all(prior.read_json(root/'ready'/f'seed_{n}.json')['rows']==62758 for n in (1,2)),'Predecessor missing final receipts');return
        prior.status(OPS,'waiting_for_predecessor',prior_stage=status['stage'],other_launchers=other);time.sleep(30)


def phase(plan,short,commit):
    label='preflight' if short else 'full';dest=OPS/label;fp=OPS/(label+'_plan.json');prior.publish(fp,plan)
    jobs=launcher.validate_jobs(plan);cl=closures(jobs); allowed={a['index']:a['uuid'] for a in prior.read_json(ROOT/'research/discovery_remote_20261127/startup_snapshot.json')['inventory']}
    parent.validate_inventory(launcher.query_gpus(),allowed)
    check(not parent.other_launchers(launcher.process_inventory(),OPS) and shutil.disk_usage(OPS).free>20*2**30,'Competing project launch or insufficient storage')
    cmd=launcher_command(fp,dest,CACHE);cmd[cmd.index('--parallel')+1]='4';cmd[cmd.index('--workers')+1]='0' if short else '2';cmd+=['--gpus',*map(str,sorted(allowed))]
    prior.publish(OPS/(label+'_command.json'),dict(command=cmd,commit=commit,allowed_gpu_uuids=allowed));prior.status(OPS,label+'_running',state=str(dest/'state.json'))
    with (OPS/(label+'_launcher.log')).open('x') as f:subprocess.run(cmd,cwd=ROOT,check=True,stdout=f,stderr=subprocess.STDOUT)
    schedule=prior.read_json(dest/'plan.json');check(prior.completed_queue(dest,schedule,[j.name for j in jobs]),'Incomplete '+label); reports={}
    for j,row in zip(jobs,plan['jobs'],strict=True):
        run=dest/'runs'/j.name;rec=prior.read_json(dest/'jobs'/(j.name+'.json'));launcher.validate_record(rec,schedule,j,run)
        check(allowed[rec['gpu']]==rec['gpu_uuid'] and launcher.completion(run,j,rec),'Wrong run or device')
        c=prior.read_json(run/'conditions.json');check(c['git_commit']==commit and c['training_identity']['source_sha256']==cl[j.name] and c['training_plays']==(128 if short else 12544),'Wrong frozen training runtime')
        epochs=[json.loads(s) for s in (run/'epochs.jsonl').read_text().splitlines()];peak=parent.epoch_checks(epochs,j)
        verify_complete(run,row,preflight=short,expected_sources=cl[j.name]);rep=parent.replay(run,OPS/'replay'/label/j.name,row,commit,short)
        reports[j.name]=dict(model=j.model,controls=j.controls,seed=j.seed,rmse=rep['replay_rmse_yards'],peak_gpu_memory_bytes=peak,evaluation=rep)
        print('Raw replay:',label,j.name,rep['raw_target_rows'],rep['replay_rmse_yards'],flush=True)
    prior.publish(OPS/(label+'_acceptance.json'),reports);return list(reports.values())


def remote(commit):
    check(socket.gethostname()==prior.HOST and ROOT==parent.BASE/('scene-relative-'+commit[:12]) and os.environ.get('CUDA_VISIBLE_DEVICES')=='','Wrong remote release or host')
    git=lambda *cmd:subprocess.check_output(['git',*cmd],cwd=ROOT,text=True).strip()
    check(git('rev-parse','HEAD')==commit and not git('status','--porcelain','--untracked-files=no'),'Changed release')
    with prior.claim(OPS,dict(pid=os.getpid(),created=psutil.Process().create_time(),command=psutil.Process().cmdline(),commit=commit)):
        try:
            plan=prior.read_json(HERE/'training_plan.json');short=preflight_plan(plan);receipt=prior.read_json(OPS/'cpu_receipt.json'); check(receipt['plan_sha256']==prior.digest(HERE/'training_plan.json'),'CPU receipt plan mismatch');verify_cpu(receipt['jobs'],launcher.validate_jobs(short))
            predecessor(); profiles=phase(short,True,commit);phase(admitted_plan(plan,profiles),False,commit)
            from compare import compare
            compare(OPS);prior.status(OPS,'complete',result_sha256=prior.digest(OPS/'comparison/result.json'))
        except BaseException as exc:
            prior.status(OPS,'failed',error=repr(exc));raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True);g.add_argument('--cpu',type=Path);g.add_argument('--remote');a=p.parse_args()
    if a.cpu:cpu(a.cpu.resolve())
    else:remote(a.remote)
