"""CPU controller, immutable source checkout as cwd; the common launcher owns all CUDA trainers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
from tempfile import NamedTemporaryFile
import time
from unittest.mock import patch

import psutil

ROOT = Path.cwd().resolve()
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT/'research/pass_frame_ops'), str(ROOT/'research/pass_frame_registry'), str(ROOT/'scripts'), str(ROOT/'src')]
import controller as handoff
import cpu_preflight
from run_next_iteration_after_current import admitted_plan, preflight_plan, verify_complete

prior = handoff.prior
launcher = prior.launcher
read, digest = prior.read_json, prior.digest
COMMIT = '5c817def2f9c008d4110490c97f64fb4fa903bc9'
RELEASE = prior.BASE/'role-replication-seeds12-5c817de'
OPS = ROOT/'out/neural/discovery_role_replication'
PASS = prior.BASE/('pass-frame-'+COMMIT)/'out/neural/pass_frame_pair'
CACHE = prior.CACHE
RAW = handoff.DISCOVERY/'raw'
SEEDS = (1, 2)
ARMS = ('role_specialized','role_shared','champion_huber')
CPU_ENV = dict(handoff.CPU_ENV, PYTHONPATH=str(ROOT/'src'), NUMEXPR_NUM_THREADS='1')


def publish(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent) as f:
        f.write(json.dumps(obj, indent=2, allow_nan=False).encode()+b'\n')
        f.flush()
        os.fsync(f.fileno())
        os.link(f.name, path)


def status(stage, **fields):
    prior.status(OPS, stage, **fields)


def alert(msg):
    row = dict(utc=datetime.now(timezone.utc).isoformat(), message=msg)
    with (OPS/'alerts.jsonl').open('a') as stream:
        print(json.dumps(row), file=stream, flush=True)
    print(json.dumps(row), flush=True)


def plans():
    full = read(HERE/'training_plan.json')
    role = {j['name']:j for j in read(ROOT/'research/role_priority/training_plan.json')['jobs']}
    champ, = [j for j in read(ROOT/'research/discovery_20261127_plan.json')['jobs'] if j['name']=='champion_temporal_huber']
    arms = [role['role_specialized'], role['role_shared'], champ]
    expected = [dict(j, name=f'{name}_seed{seed}',seed=seed) for seed in SEEDS for name,j in zip(ARMS,arms,strict=True)]
    if full['source_commit']!=COMMIT or full['jobs']!=expected:
        raise ValueError('Campaign differs from the seed-zero recipes')
    jobs = launcher.validate_jobs(full)
    if len(jobs)!=6 or any((j.epochs,j.precision,j.hidden_dim,j.normalization)!=(120,'float32',256,'research/discovery_20261127_normalization.json') for j in jobs):
        raise ValueError('Invalid matched budgets, hidden widths, precision or normalization')
    short = preflight_plan(full)  # 128 training / 32 validation, batch 64, two passes, EMA .9 from pass one.
    return full,short


def closure(job):
    return launcher.training_source_hashes(ROOT/'scripts/train_leading.py',jobs=[job])


def checkout(remote=False):
    git = lambda *a:subprocess.check_output(['git',*a],cwd=ROOT,text=True).strip()
    if git('rev-parse','HEAD')!=COMMIT or git('status','--porcelain','--untracked-files=no') or git(
            'ls-files','--others','--exclude-standard','--','src','scripts','research/pass_frame_ops',
            'research/pass_frame_registry','research/proxy_targets','research/role_priority') or os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise ValueError('Wrong or modified source checkout or controller device')
    if remote and (ROOT!=RELEASE or socket.gethostname()!=prior.HOST):
        raise ValueError('Wrong t_a800 release or host')


def check_local(receipt, short):
    jobs = launcher.validate_jobs(short)
    if receipt['training_plan_sha256']!=digest(HERE/'training_plan.json') or [r['job'] for r in receipt['jobs']]!=[j.name for j in jobs]:
        raise ValueError('CPU evidence does not cover the frozen six-job plan')
    for j,r in zip(jobs,receipt['jobs'],strict=True):
        e=r['evaluation']
        expected = dict(training_commit=COMMIT,training_source_sha256=closure(j),selection='fixed_final_pass',preflight=True,
                        epoch=2, model_kind='ema',training_backend='cpu', evaluation_backend='cpu',seed=j.seed, model=j.model,
                        controls=j.controls, batch_size=64, cache_sha256=CACHE, normalization_contract_sha256=prior.NORM,
                        validation_plays=32,raw_target_rows=1205)
        if (any(e.get(k)!=v for k,v in expected.items()) or r['optimizer_updates']!=4 or r['train_plays']!=128 or
                not math.isclose(e['replay_rmse_yards'],e['recorded_final_rmse_yards'],abs_tol=2e-6,rel_tol=0)):
            raise ValueError('CPU acceptance mismatch for '+j.name)
    if len({(r['evaluation']['run_split_sha256'],json.dumps(r['evaluation']['raw_target_sha256'],sort_keys=True)) for r in receipt['jobs']})!=1:
        raise ValueError('CPU gate cohorts differ')


def local_gate(output):
    checkout()
    _,short=plans();jobs=launcher.validate_jobs(short)
    cache=ROOT/'data/cache/leading_reference';trainer=ROOT/'scripts/train_leading.py'
    if launcher.validate_assets(jobs,cache,trainer)!=CACHE:
        raise ValueError('Unknown local cache')
    output.mkdir(parents=True, exist_ok=False)
    settings=dict(root=str(output),cache=str(cache),trainer=str(trainer),python=sys.executable,batch_size=64,workers=0,threads=2)
    # Stagger in pairs so disk and CPU consumption remain bounded on the shared local server.
    results=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for offset in range(0,len(jobs),2):
            new=list(pool.map(lambda j: cpu_preflight.run_job(j,settings),jobs[offset:offset+2]))
            results.extend(new)
            for r in new:
                run=output/'runs'/r['job']
                print(json.dumps(dict(cpu_done=r['job'], rows=r['evaluation']['raw_target_rows'])),flush=True)
                # CPU smoke weights are reproducible; keep raw evaluations, predictions, conditions and logs.
                for name in ('training_state','best.pt','final.pt'):
                    p=run/name
                    if p.is_dir(): shutil.rmtree(p)
                    else: p.unlink()
    receipt=dict(training_plan_sha256=digest(HERE/'training_plan.json'), jobs=results)
    check_local(receipt,short)
    publish(output/'cpu_receipt.json',receipt)


def pass_status(expected, actual, state, processes):
    if actual!=expected or Path(expected['root'])/'out/neural/pass_frame_pair'!=PASS or expected['commit']!=COMMIT:
        raise ValueError('Pass-frame start receipt differs')
    matching=[p for p in processes if p.pid==actual['pid'] and abs(p.created-actual['created'])<.01]
    if matching and list(matching[0].command)!=actual['command']:
        raise ValueError('Pass-frame controller command changed')
    if state['stage']=='failed' or (not matching and state['stage']!='complete'):
        raise RuntimeError('Unresolved pass-frame controller: '+state['stage'])
    return state['stage']=='complete' and not matching


def wait_for_pass():
    expected=read(HERE/'pass_frame_owner.json')
    last_alert=time.monotonic()
    while True:
        processes=launcher.process_inventory(); state=read(PASS/'status.json')
        actual=read(PASS/'start_receipt.json'); released=pass_status(expected,actual,state,processes)
        competitors=handoff.other_launchers(processes,OPS)
        if released and not competitors:
            if not prior.ancestors_ready() or any(handoff.prior_stage(folder,owner,processes)!=('complete',False)
                    for folder,owner in handoff.prior_owners().items()):
                raise RuntimeError('Ancestor completion disagrees with pass-frame release')
            plan = read(PASS/'full/plan.json'); names = list(handoff.NAMES)
            if ([r['name'] for r in read(PASS/'full_acceptance.json')]!=names or state['jobs']!=names or
                    plan['settings']['root']!=str(PASS/'full') or plan['cache_sha256']!=CACHE or
                    not prior.completed_queue(PASS/'full',plan,names)):
                raise ValueError('Pass-frame scoring or training acceptance missing')
            for row in plan['jobs']:
                prior.verify_replay(PASS/'replay/full'/row['name'],PASS/'full/runs'/row['name'],row,COMMIT)
            return
        status('waiting_for_pass_frame',predecessor_stage=state['stage'],predecessor_pid=actual['pid'],competing_paths=competitors)
        if time.monotonic()-last_alert>=3600:
            alert('Waiting for predecessor reservations: '+state['stage']); last_alert=time.monotonic()
        time.sleep(30)


def launcher_phase(phase,plan,roster,completed=None):
    dest=OPS/phase; pp=OPS/(phase+'_plan.json')
    publish(pp,plan)
    cmd=prior.launcher_command(pp,dest,CACHE)
    cmd[cmd.index('--parallel')+1]='6';cmd[cmd.index('--workers')+1]='0' if phase=='preflight' else '2'
    cmd.extend(['--gpus',*map(str,sorted(roster))])
    publish(OPS/(phase+'_intent.json'),dict(argv=cmd, devices=roster, plan_sha256=digest(pp)))
    status(phase+'_running', state=str(dest/'state.json'))
    query,choose,writer=launcher.query_gpus,launcher.job_gpu_candidates,launcher.write_json
    emitted=set(); waiting={}; verification_error=[]

    def admission(job,devices,selected,reserved,*args,**kwargs):
        if verification_error:
            raise ValueError('Fixed-pass verification failed; pause further assignment')
        other=handoff.other_launchers(launcher.process_inventory(),OPS)
        if other:
            message='Competing project owners: '+', '.join(other)
            if message not in emitted: alert(message); emitted.add(message)
            return None
        gpu=choose(job,devices,selected,reserved,*args,**kwargs)
        if gpu is None and time.monotonic()-waiting.setdefault(job.name,time.monotonic())>=600:
            alert(f'{job.name} waiting for {job.min_free_mib} MiB free on an unreserved GPU');waiting[job.name]=time.monotonic()
        return gpu

    def write(path, obj, **kwargs):
        if Path(path)==dest/'state.json':
            issues=[obj.get('gpu_error')]
            for name,row in obj['jobs'].items():
                progress=row.get('progress',{})
                issues.extend(f'{name}: {x}' for x in [row.get('error'),row.get('alert'),*progress.get('alerts',[]),*progress.get('errors',[])] if x)
            if shutil.disk_usage(OPS).free<20*2**30: issues.append('Under 20 GiB free on the training filesystem')
            for msg in issues:
                if msg and msg not in emitted: alert(msg);emitted.add(msg)
        return writer(path,obj,**kwargs)
    if shutil.disk_usage(OPS).free<20*2**30:raise OSError('Insufficient free training storage')
    with patch.object(launcher,'query_gpus',lambda:handoff.validate_inventory(query(),roster)), \
         patch.object(launcher,'job_gpu_candidates',admission),patch.object(launcher,'write_json',write):
        with ThreadPoolExecutor(max_workers=1) as pool:
            future=pool.submit(launcher.run,launcher.parser().parse_args(cmd[3:]))
            while not future.done():
                if completed is not None and not verification_error and (dest/'state.json').is_file():
                    try:
                        completed(dest,read(dest/'state.json'))
                    except Exception as error:
                        verification_error.append(error)
                        alert(f'{phase} fixed-pass verification failed: {error!r}')
                time.sleep(3)
            if verification_error:
                raise verification_error[0]
            if completed is not None and (dest/'state.json').is_file():
                completed(dest,read(dest/'state.json'))
            if future.result():
                raise RuntimeError(phase+' launcher reported a failure; inspect state and logs')
    return dest


def accept_job(dest, schedule, job, row, short, roster):
    run=dest/'runs'/job.name
    record=read(dest/'jobs'/(job.name+'.json'))
    launcher.validate_record(record,schedule,job,run)
    if record['gpu_uuid']!=roster[record['gpu']] or not launcher.completion(run,job,record):
        raise ValueError('Unverified trainer/physical allocation for '+job.name)
    c=read(run/'conditions.json'); pinned=closure(job)
    if (c['git_commit']!=COMMIT or c['training_identity']['source_sha256']!=pinned or
            schedule['job_source_sha256'][job.name]!=pinned or c['training_identity']['backend']!='cuda' or
            c['normalization']['contract_sha256']!=prior.NORM or c['cache_sha256']!=CACHE or
            c['training_plays']!=(128 if short else 12544) or c['validation_plays']!=(32 if short else 1559) or
            c['arguments']['batch_size']!=64 or c['arguments']['workers']!=(0 if short else 2)):
        raise ValueError('Training source, data, batch size or device mismatch for '+job.name)
    epochs=[json.loads(s) for s in (run/'epochs.jsonl').read_text().splitlines()]
    peak=handoff.epoch_checks(epochs,job)
    result=verify_complete(run,row,preflight=short,expected_sources=pinned)
    target=OPS/'replay'/('preflight' if short else 'full')/job.name
    e=handoff.replay(run,target,row,COMMIT,short)
    verified=dict(run=str(run),checkpoint=str(target/'final.pt'),predictions=str(target/'evaluation/final_predictions.parquet'),
                  evaluation=str(target/'evaluation/final_evaluation.json'),checkpoint_sha256=e['checkpoint_sha256'],
                  prediction_sha256=e['prediction_sha256'],evaluation_sha256=digest(target/'evaluation/final_evaluation.json'),
                  replay_rmse_yards=e['replay_rmse_yards'],model=job.model,controls=job.controls,seed=job.seed,
                  epoch=job.epochs,split_sha256=e['run_split_sha256'],raw_sha256=e['raw_target_sha256'],
                  peak_gpu_memory_bytes=peak,gpu_uuid=record['gpu_uuid'],parameter_count=c['parameter_count'])
    publish(target/'verified.json',dict(verified,trainer_checks=result))
    return verified


def paired(seed,jobs):
    import pandas as pd
    from analyze_leading import align_predictions, normalize_keys, paired_game_bootstrap, squared_errors
    names=[f'{a}_seed{seed}' for a in ARMS]; reference=jobs[names[0]]
    if any((v['seed'],v['epoch'],v['split_sha256'],v['raw_sha256'])!=(seed,120,reference['split_sha256'],reference['raw_sha256'])
           for v in jobs.values()) or set(names)!=set(jobs) or len({v['checkpoint_sha256'] for v in jobs.values()})!=3:
        raise ValueError('Three unique matched pass-120 seed exports required')
    if reference['parameter_count']!=jobs[names[1]]['parameter_count']:
        raise ValueError('Role and shared parameter counts differ')
    truth=normalize_keys(pd.read_parquet(reference['predictions']),names[0]);errors={}
    if (len(truth),truth.game_id.nunique(),len(truth[['game_id','play_id']].drop_duplicates()))!=(62758,32,1559):
        raise ValueError('Unexpected raw validation universe')
    for name,v in jobs.items():
        _,residual,_=align_predictions(truth,pd.read_parquet(v['predictions']),name)
        errors[name]=squared_errors(residual)
    return {names[0]+'_vs_'+name:paired_game_bootstrap(errors[names[0]],errors[name],truth.game_id,2000,0) for name in names[1:]}


def acceptance_monitor(phase,plan,roster):
    short=phase=='preflight';jobs=launcher.validate_jobs(plan);accepted={};ready=set()
    def monitor(dest, state):
        schedule=read(dest/'plan.json')
        prior.verify_queue_identity(state,schedule)
        if (set(state['jobs'])!={j.name for j in jobs} or schedule['jobs']!=[launcher.job_spec(j) for j in jobs]
                or schedule['cache_sha256']!=CACHE or schedule['settings']['root']!=str(dest)):
            raise ValueError('Unexpected queue identity')
        for j,row in zip(jobs,plan['jobs'],strict=True):
            if j.name not in accepted and state['jobs'][j.name]['state']=='complete':
                accepted[j.name]=accept_job(dest,schedule,j,row,short,roster)
        if not short:
            for seed in SEEDS:
                group={k:v for k,v in accepted.items() if v['seed']==seed}
                if seed not in ready and len(group)==3:
                    comparisons=paired(seed,group)
                    publish(OPS/'ready'/f'seed_{seed}.json',dict(schema='role-replication-fixed-pass-v1',seed=seed,
                            epoch=120,commit=COMMIT,cache_sha256=CACHE,normalization_contract_sha256=prior.NORM,
                            rows=62758,jobs=group,comparisons=comparisons))
                    ready.add(seed)
    return monitor,accepted


def main():
    checkout(remote=True)
    intent=read(OPS/'deployment_intent.json')
    if intent['source_commit']!=COMMIT or any(digest(HERE/name)!=sha for name,sha in intent['payload_sha256'].items()):
        raise ValueError('Frozen operations payload changed')
    with prior.claim(OPS,dict(pid=os.getpid(),created=psutil.Process().create_time(),commit=COMMIT,command=psutil.Process().cmdline())):
        try:
            full,short=plans();check_local(read(HERE/'cpu_receipt.json'),short)
            wait_for_pass()
            roster={r['index']:r['uuid'] for r in read(ROOT/'research/discovery_remote_20261127/startup_snapshot.json')['inventory']}
            if len(roster)!=8 or len(set(roster.values()))!=8:raise ValueError('Ambiguous physical inventory')
            for phase in ('preflight','full'):
                checkout(remote=True)
                if any(digest(HERE/name)!=sha for name,sha in intent['payload_sha256'].items()):raise ValueError('Changed ops payload')
                plan=short if phase=='preflight' else admitted_plan(full,list(profiles.values()))
                monitor,profiles=acceptance_monitor(phase,plan,roster)
                dest=launcher_phase(phase,plan,roster,completed=monitor)
                if set(profiles)!={r['name'] for r in plan['jobs']} or not prior.completed_queue(dest,read(dest/'plan.json'),list(profiles)):
                    raise ValueError('Incomplete verified '+phase)
                publish(OPS/(phase+'_acceptance.json'),profiles)
            status('complete',seeds=list(SEEDS),ready=[str(OPS/'ready'/f'seed_{n}.json') for n in SEEDS])
        except BaseException as e:
            alert(repr(e));status('failed',error=repr(e));raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--local-gate',type=Path)
    args=parser.parse_args()
    if args.local_gate:local_gate(args.local_gate.resolve())
    else:main()
