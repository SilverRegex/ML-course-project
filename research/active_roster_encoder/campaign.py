"""Run the four fixed CUDA jobs from the reviewed sparse checkout, two at a time."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RELEASE = HERE/'local/release'
OPS = RELEASE/'out/neural/active_roster'
SHA = '46fc1aa11bff583e58a848904a4d05aa568043d6'
PLAN_SHA = '2c3ef9eb922b344b01605b91efccb267531fbfdc5a259bc570c3022b07c70b30'
CPU_SHA = '872bc0a95a8f02feb21cf6a56fbe22465a3ef633d1abafb5e793fb987e818756'
DEVICES = ['GPU-563e13d9-298c-c8e3-2eb1-9583de6ca819', 'GPU-24475045-c77c-fe68-dc91-11884f40a247']
PYTHON = str(ROOT/'.venv-neural/bin/python')
sys.path.insert(0, str(RELEASE/'scripts'))
import run_leading_experiments as launcher


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def verify_source():
    require(subprocess.check_output(['git','rev-parse','HEAD'],cwd=RELEASE,text=True).strip()==SHA, 'Wrong release')
    require(not subprocess.check_output(['git','status','--porcelain'],cwd=RELEASE), 'Dirty release')
    plan = RELEASE/'research/active_roster_encoder/training_plan.json'
    require(launcher.digest(plan)==PLAN_SHA and launcher.digest(HERE/'production_cpu/receipt.json')==CPU_SHA, 'Wrong plan or CPU gate')
    jobs = launcher.validate_jobs(read(plan))
    for job in jobs:
        sources = launcher.training_source_hashes(RELEASE/'scripts/train_leading.py',workspace=RELEASE,jobs=[job])
        require({'src/nfl_active_roster.py','src/nfl_champion.py'}<=sources.keys(), 'Incomplete factory closure')
    return jobs


def resource_check(gpu):
    info = subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=uuid,memory.used,memory.free','--format=csv,noheader,nounits'], text=True).strip().split(', ')
    require(info[0] == DEVICES[gpu] and int(info[1])<100 and int(info[2])>12000, 'Device already occupied or remapped '+str(info))
    # Two trainers, including overlapping old and new states, need under 500 MiB.
    # Finished full jobs retain their final EMA and replay. All gate states are compacted.
    occupied = int(subprocess.check_output(['du','-sb',str(HERE)]).split()[0])
    require(occupied < 525*2**20 and shutil.disk_usage(HERE).free>320*2**20, 'Insufficient space to admit a trainer')
    return dict(uuid=info[0],used_mib=int(info[1]),free_mib=int(info[2]),study_bytes=occupied,disk_free=shutil.disk_usage(HERE).free)


def compact(run, short):
    # Only after independent replay verifies the committed pass, all tensor bytes and original keys.
    pointer = read(run/'training_state/latest.json')
    state = run/'training_state'/pointer['file']
    require(state.parent == run/'training_state' and launcher.digest(state)==pointer['sha256'], 'Unverified transient state')
    paths = [state, run/'best.pt', run/'validation_predictions.parquet']
    for path in (run/'training_state/selected').glob('pass_*'):
        paths.extend([path/'best.pt',path/'validation_predictions.parquet'])
    if short:
        paths.append(run/'final.pt')
    for path in paths:
        require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(run), 'Unexpected compact target')
    write(run/'compaction.json', {str(path.relative_to(run)):dict(bytes=path.stat().st_size,sha256=launcher.digest(path)) for path in paths})
    for path in paths:
        path.unlink()


def execute(job, gpu, phase):
    short = phase=='cuda_gate'
    directory = OPS/phase
    directory.mkdir(parents=True,exist_ok=True)
    run = directory/'runs'/job.name
    receipt = directory/(job.name+'.json')
    if receipt.exists():
        row=read(receipt)
        require(row['evaluation']['training_commit']==SHA and launcher.digest(run/'evaluation/final_predictions.parquet')==row['evaluation']['prediction_sha256'], 'Invalid prior acceptance')
        if not short:
            require(launcher.digest(run/'final.pt')==row['evaluation']['checkpoint_sha256'], 'Invalid prior final weights')
        return row
    if short:
        job = replace(job,epochs=2,limit_train_plays=128,limit_val_plays=32,ema_start=0,ema_decay=.9)
    settings = dict(root=str(directory),python=PYTHON,trainer=str(RELEASE/'scripts/train_leading.py'),
                    cache='data/cache/leading_reference',batch_size=64,workers=0 if short else 3,threads=3)
    cmd=launcher.build_command(job,settings,gpu)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=DEVICES[gpu],CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='0',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='3',MKL_NUM_THREADS='3',NUMEXPR_NUM_THREADS='1')
    run.parent.mkdir(exist_ok=True)
    status_path=run/'status.json'
    done=status_path.exists() and read(status_path).get('state')=='complete'
    log=directory/(job.name+'.log')
    if not done:
        inventory=resource_check(gpu)
        if run.exists():
            require((run/'training_state/latest.json').exists(), 'Incomplete first pass; inspect before restart')
            cmd.append('--resume')
        stamp=str(time.time_ns())
        with log.open('a') as stream:
            proc=subprocess.Popen(cmd,cwd=RELEASE,env=env,stdout=stream,stderr=subprocess.STDOUT)
            write(directory/(job.name+'_launch_'+stamp+'.json'), dict(argv=cmd,pid=proc.pid,gpu=gpu,environment={k:env[k] for k in ('CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','CUBLAS_WORKSPACE_CONFIG')},inventory=inventory,commit=SHA,start_unix=time.time()))
            print(phase,job.name,'pid',proc.pid,'gpu',gpu,flush=True)
            code=proc.wait()
            require(code==0, f'{job.name} exited {code}; see {log}')
    conditions=read(run/'conditions.json')
    require(conditions['git_commit']==SHA and not conditions['git_status'] and conditions['training_plays']==(128 if short else 12544) and conditions['cuda_visible_devices']==DEVICES[gpu], 'Source, data or device mismatch')
    require(conditions['training_identity']['source_sha256']==launcher.training_source_hashes(RELEASE/'scripts/train_leading.py',workspace=RELEASE,jobs=[job]), 'Training identity closure mismatch')
    rows=[json.loads(line) for line in (run/'epochs.jsonl').read_text().splitlines()]
    require([r['pass'] for r in rows]==list(range(1,job.epochs+1)) and all(r['skipped_optimizer_steps']==0 and all(math.isfinite(r[k]) for k in ('train_loss','validation_rmse_yards')) for r in rows), 'Incomplete or nonfinite trajectory')
    cpu_env=dict(env,CUDA_VISIBLE_DEVICES='')
    with log.open('a') as stream:
        def cpu(script, args):
            subprocess.run([PYTHON,'-B',str(RELEASE/'scripts'/script),*map(str,args)],cwd=RELEASE,env=cpu_env,stdout=stream,stderr=subprocess.STDOUT,check=True)
        if not (run/'final.pt').is_file():
            cpu('export_discovery_final.py',['--run',run,'--output',run/'final.pt','--expected-passes',job.epochs])
        if not (run/'evaluation').is_dir():
            cpu('evaluate_discovery_final.py',['--run',run,'--checkpoint',run/'final.pt','--release',RELEASE,'--raw-dir',ROOT/'data/raw/train','--output-dir',run/'evaluation','--threads','3']+(['--preflight'] if short else []))
    report=read(run/'evaluation/final_evaluation.json')
    require(report['raw_target_rows']==(1205 if short else 62758) and report['epoch']==job.epochs and report['model_kind']=='ema' and report['absolute_difference_yards']<=2e-6, 'Wrong raw replay')
    record=dict(evaluation=report,peak_gpu_allocated_bytes=max(r['peak_gpu_memory_bytes'] for r in rows),training_seconds=rows[-1]['elapsed_seconds'],gpu=gpu,gpu_uuid=DEVICES[gpu])
    write(receipt,record)
    compact(run,short)
    print(phase,job.name,'verified',report['replay_rmse_yards'],flush=True)
    return record


def campaign(phase):
    OPS.mkdir(parents=True,exist_ok=True)
    jobs=verify_source()
    if phase=='full':
        require(set(read(HERE/'cuda_gate_acceptance.json'))=={j.name for j in jobs},'Four CUDA admissions required')
    with (OPS/'owner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        reports={}
        def queue(gpu):
            for seed in (0,1):
                job=jobs[2*seed+gpu]
                reports[job.name]=execute(job,gpu,phase)
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(queue, [0,1]))
        write(HERE/(phase+'_acceptance.json'), reports)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=['cuda_gate','full'],required=True)
    campaign(parser.parse_args().phase)
