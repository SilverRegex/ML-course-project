"""Admit the two receiver-response jobs only when the preceding portfolio releases two slots."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

BASE = Path('/AIRvePFS/dair/zcy-data/nfl-trajectory/releases')
ROOT = BASE / 'receiver-response-4e87786'
PREVIOUS = BASE / 'discovery-56f234f/out/neural/discovery_full'
OPS = ROOT / 'out/neural/receiver_response_ops'
PARENT_HASH = '24a8418bc2ada7848611e44ad253be48e5785225f995003a202201556a365904'
SPEC_HASH = '19acbf858bc223af8fe9463503cb6017e125ca3a7e4d5b83a90de50d3866c736'
CACHE = '755699f90f1b62e38429cbd6e354b739fcdd47ce311af89062318cfce372b5dd'
NORM = 'cc08c0d2e8b077ce40793cb8ff8ad2ca22f1ce0c32e56142cb6e6ed7edf90aaf'


def persist(path, value, new=False):
    data = json.dumps(value, indent=2, allow_nan=False) + '\n'
    if new:
        with path.open('x') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
    else:
        stage = path.with_suffix('.partial')
        stage.write_text(data)
        stage.replace(path)


def event(stage, **info):
    record = dict(stage=stage, pid=os.getpid(), time_utc=datetime.now(timezone.utc).isoformat(), **info)
    persist(OPS / 'status.json', record)
    print(json.dumps(record), flush=True)


def free_cards(state, names, devices):
    # Once every original row has been assigned, this immutable first-launch queue will
    # never fill a card again. A failure, pending row or ambiguous owner blocks sharing.
    jobs = state['jobs']
    if set(jobs) != set(names) or not all(j['state'] in ('complete', 'running', 'pending') for j in jobs.values()):
        raise ValueError('Predecessor incomplete or failed; cannot take over physical cards')
    if any(j['state'] == 'pending' for j in jobs.values()):
        return []
    occupied = [j['gpu'] for j in jobs.values() if j['state'] == 'running']
    if len(set(occupied)) != len(occupied) or any(type(i) is not int or not 0 <= i < 8 for i in occupied):
        raise ValueError('Ambiguous GPU ownership')
    eligible = [d for d in devices if d.index in range(8) and d.index not in occupied and d.free_mib >= 8192]
    return sorted(eligible, key=lambda d: (-d.free_mib, d.index))[:2]


def main():
    if Path.cwd().resolve() != ROOT or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('Use the dedicated remote checkout and CPU-only controller')
    sys.path.insert(0, str(ROOT / 'scripts'))
    from run_next_iteration_after_current import (admitted_plan, completion, digest, launcher_command, preflight_plan,
              queue_counts, read_json, validate_jobs, verify_complete, verify_queue_identity)
    from run_leading_experiments import query_gpus
    import psutil
    spec = ROOT / 'research/receiver_response/training_plan.json'
    if (subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip() != '4e87786e0a015edd08a43a61495c58769069e559'
            or digest(PREVIOUS/'plan.json') != PARENT_HASH or digest(spec) != SPEC_HASH):
        raise ValueError('Frozen predecessor, implementation or experiment specification changed')
    parent = read_json(PREVIOUS/'plan.json'); names = [j['name'] for j in parent['jobs']]
    if len(names) != 18 or parent['plan_id'] != '6d6964b2a5804a3baca00424fd2717a3':
        raise ValueError('Wrong predecessor')
    persist(OPS/'controller_owner.json', {'pid':os.getpid(),'created':psutil.Process().create_time(),
                'command':psutil.Process().cmdline(),'plan_sha256':SPEC_HASH,'predecessor_plan_sha256':PARENT_HASH}, new=True)
    while True:
        state = read_json(PREVIOUS/'state.json'); verify_queue_identity(state,parent); counts=queue_counts(state,names)
        if time.time()-(PREVIOUS/'state.json').stat().st_mtime > 600 and counts['complete'] != len(names):
            raise RuntimeError('Stale predecessor; no GPU launches allowed')
        cards=free_cards(state,names,query_gpus()); event('waiting_for_two_released_slots',predecessor=counts,
                                                             eligible=[d.index for d in cards]);
        if len(cards)==2: break
        time.sleep(30)
    gpu_ids=[d.index for d in cards]; identities={d.index:d.uuid for d in cards}
    def execute(phase, plan):
        if shutil.disk_usage(OPS).free < 20*2**30: raise OSError('Destination has less than 20 GiB free')
        current_uuids = {d.index: d.uuid for d in query_gpus()}
        if any(current_uuids.get(i) != uid for i, uid in identities.items()):
            raise RuntimeError('GPU identity changed')
        pp=OPS/(phase+'_plan.json'); persist(pp,plan,new=True); output=ROOT/'out/neural'/('receiver_response_'+phase)
        if output.exists(): raise FileExistsError(output)
        cmd=launcher_command(pp,output,CACHE);cmd[cmd.index('--parallel')+1]='2'
        if phase=='full':cmd[cmd.index('--workers')+1]='2'
        cmd.extend(['--gpus',*map(str,gpu_ids)])
        persist(OPS/(phase+'_intent.json'),dict(command=cmd,devices=identities),new=True)
        with (OPS/(phase+'_launcher.log')).open('xb') as stream:
            child=subprocess.Popen(cmd,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        persist(OPS/(phase+'_receipt.json'),dict(pid=child.pid,created=psutil.Process(child.pid).create_time(),command=cmd),new=True)
        while child.poll() is None:
            event(phase+'_running',launcher_pid=child.pid,devices=gpu_ids)
            try: child.wait(timeout=30)
            except subprocess.TimeoutExpired: pass
        if child.returncode: raise RuntimeError(f'{phase} launcher exited {child.returncode}; no retries')
        schedule=read_json(output/'plan.json');state=read_json(output/'state.json');verify_queue_identity(state,schedule)
        jobs = plan['jobs']
        if queue_counts(state, [j['name'] for j in jobs])['complete'] != len(jobs):
            raise ValueError('Launcher exited with an incomplete queue')
        accepted=[]
        for j in jobs:
            name=j['name'];d=output/'runs'/name;record=read_json(output/'jobs'/(name+'.json'))
            if record['gpu_uuid']!=identities[record['gpu']] or not completion(d,validate_jobs([j])[0],record):
                raise ValueError('Completion or device does not match launch: '+name)
            c = read_json(d / 'conditions.json')
            if c['cache_sha256'] != CACHE or c['normalization']['contract_sha256'] != NORM:
                raise ValueError('Data or training normalization mismatch: ' + name)
            accepted.append(verify_complete(d,j,preflight=phase=='preflight',expected_sources=schedule['job_source_sha256'][name]))
        persist(OPS/(phase+'_acceptance.json'),accepted,new=True)
        return accepted,output
    full_plan=read_json(spec)
    profiles,_=execute('preflight',preflight_plan(full_plan)); accepted=admitted_plan(full_plan,profiles)
    _,output=execute('full',accepted); event('full_complete_verifying_fixed_pass',devices=gpu_ids)
    raw=PREVIOUS.parent/'discovery_ops/final_scoring/raw'; python=str(ROOT/'.venv-neural/bin/python')
    cpu_env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2')
    for job in accepted['jobs']:
        n=job['name'];d=output/'runs'/n;dest=OPS/n;dest.mkdir(exist_ok=False)
        for part in (['scripts/export_discovery_final.py','--expected-passes','120','--run',str(d),'--output',str(dest/'final.pt')],
                     ['scripts/evaluate_discovery_final.py','--run',str(d),'--checkpoint',str(dest/'final.pt'),'--release',str(ROOT),
                      '--raw-dir',str(raw),'--output-dir',str(dest/'evaluation')]):
            subprocess.run([python,*part],cwd=ROOT,env=cpu_env,check=True,timeout=3600)
    event('complete',jobs=[j['name'] for j in accepted['jobs']])


if __name__=='__main__':
    try:main()
    except Exception as exc:
        owner = OPS / 'controller_owner.json'
        if Path.cwd().resolve() == ROOT and owner.is_file() and json.loads(owner.read_text()).get('pid') == os.getpid():
            event('failed', error=str(exc))
        raise
