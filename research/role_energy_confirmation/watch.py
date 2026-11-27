"""Attach the CPU-only, single-owner consumer to the local corridor receipts."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time

from common import HERE, OUT, ROOT, UP, PROTO, PILOT, binding, read, require, sha, verify_code, write

SCRIPTS = ('protocol.md', 'stage.py', 'common.py', 'score.py', 'watch.py', 'start.py')
PHASES = ('fit', 'forecast', 'score')
CAP = 120_000_000
HEADROOM = 16_000_000


def now(): return datetime.now(timezone.utc).isoformat()


def source(): return {n: sha(HERE/n) for n in SCRIPTS}


def disk_check(reserve):
    used=sum(p.stat().st_size for root in (HERE, OUT) for p in root.rglob('*') if p.is_file())
    require(used + reserve < CAP and shutil.disk_usage(OUT).free > reserve, 'Insufficient disk budget or free disk')
    return used


def synced(path):
    fd=os.open(path, os.O_RDONLY)
    try: os.fsync(fd)
    finally: os.close(fd)


def immutable(path, obj):
    if path.exists(): require(read(path)==obj, f'Immutable receipt differs: {path}')
    else: write(path,obj,once=True); synced(path.parent)


def seed_summary(folder, seed):
    r=read(folder/'evaluation/result.json'); require(r['seed']==seed and r['protocol_sha256']==PROTO,'Wrong scored seed')
    require(read(folder/'inputs.json')==r['inputs'] and r['inputs']['seed']==seed,'Score binding differs')
    return dict(result_sha256=sha(folder/'evaluation/result.json'), protocol_sha256=PROTO,
                source_sha256=source(), inputs=r['inputs'], rows=r['scores']['all']['rows'],
                rmse_yards=r['scores']['all']['rmse_yards'], paired_gains=r['paired_point_gains']['all'],
                positive_against_both=r['positive_against_both'], meets_absolute_goal=r['meets_absolute_goal'],
                artifacts_sha256={str(p.relative_to(folder)):sha(p) for name in ('fit','release','evaluation')
                                 for p in sorted((folder/name).iterdir()) if p.is_file()})


def publish_seed(seed):
    stage=OUT/f'.seed_{seed}'; final=OUT/f'seed_{seed}'
    folder=final if final.exists() else stage
    require(not (stage.exists() and final.exists()),'Conflicting published and staged seed')
    summary=seed_summary(folder,seed)
    if seed:
        require((folder/'verified_score.json').is_file() and read(folder/'verified_score.json')['files']==phase_files(folder,'score'), 'Missing successful verification')
    else:
        r=read(folder/'evaluation/result.json'); ref=read(ROOT/'research/role_corridor_energy/result.json')
        require(r['fixture_parity']['both_state_dicts_exact'] and r['fixture_parity']['all_sealed_prediction_files_exact'],'Fixture parity not established')
        require(all(summary['artifacts_sha256']['fit/'+a+'.pt']==ref['training']['fits'][a]['checkpoint_sha256'] for a in ('mean_mse','player_energy')) and
                all(summary['artifacts_sha256']['release/'+n]==h for n,h in ref['seal']['hashes'].items()),'Fixture bytes changed')
        summary.update(fixture_parity=r['fixture_parity'],pilot_sha256=PILOT)
    immutable(folder/'receipt.json',summary)
    if folder==stage:
        for p in stage.rglob('*'):
            if p.is_file(): synced(p)
        for p in stage.iterdir():
            if p.is_dir(): synced(p)
        synced(stage); stage.rename(final); synced(OUT)
    if not seed: immutable(HERE/'seed0_parity.json',summary)
    return summary


def phase_files(folder, phase):
    names={'fit':('fit/mean_mse.pt','fit/player_energy.pt','fit/fit.json'),
           'forecast':('release/means.parquet','release/offsets.npz','release/probabilities.parquet','release/sealed.json'),
           'score':('evaluation/point_games.csv','evaluation/energy_games.csv','evaluation/result.json')}[phase]
    return {name:sha(folder/name) for name in names}


def phase(folder, action, lock, pins, seed):
    require(source()==pins, 'Confirmation source changed while armed');verify_code()
    receipt=folder/f'verified_{action}.json'; dest=folder/{'fit':'fit','forecast':'release','score':'evaluation'}[action]
    if receipt.exists():
        expected=read(receipt);require(expected==dict(source=pins, files=phase_files(folder,action)), f'Completed {action} artifacts changed');return
    # An unexpected shutdown may leave partial files. An inherited owner lock
    # excludes a surviving child before restart; only its unreceipted phase replays.
    if dest.exists():
        require(dest.parent==folder and folder==OUT/f'.seed_{seed}' and not dest.is_symlink(), 'Unsafe stage destination')
        shutil.rmtree(dest)
    disk_check(HEADROOM)
    script=('score.py',) if action=='score' else ('stage.py',action)
    cmd=[sys.executable,'-u',str(HERE/script[0]),*script[1:],str(folder)]
    with (OUT/f'seed_{seed}.log').open('a') as log:
        print(now(),action,flush=True,file=log)
        subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,cwd=ROOT,check=True,pass_fds=(lock.fileno(),),timeout=1800)
    require(source()==pins, 'Confirmation source changed during computation')
    files=phase_files(folder,action)
    for n in files: synced(folder/n)
    synced(dest); immutable(receipt,dict(source=pins,files=files)); disk_check(0)


def decision(rows):
    require(set(rows)=={'1','2'},'Both independent seeds are required')
    return dict(protocol_sha256=PROTO,seeds=rows,
                direction_replicated=all(r['positive_against_both'] for r in rows.values()),
                absolute_goal_yards=0.45,absolute_goal_met_by_seed={k:r['meets_absolute_goal'] for k,r in rows.items()},
                same_development_games_across_seeds=True)


def watch(interval):
    verify_code();pins=source();zero=read(HERE/'seed0_parity.json')
    require(zero==seed_summary_with_parity() and zero['source_sha256']==pins,'Fixture or pinned source changed')
    with (OUT/'watch.lock').open('a') as lock:
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: raise SystemExit('Live watcher or stage already holds the lock')
        state=dict(pid=os.getpid(),process_group=os.getpgrp(),started_utc=now(),host=socket.gethostname(),
                   local_upstream=str(UP),affinity=sorted(os.sched_getaffinity(0)),cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],
                   poll_seconds=interval,source_sha256=pins,fixture_sha256=sha(HERE/'seed0_parity.json'),seeds={})
        def update(seed,stage,**extra):
            row=dict(state=stage,**extra); changed=state['seeds'].get(str(seed))!=row
            state['seeds'][str(seed)]=row;state['updated_utc']=now();write(OUT/'watch_status.json',state)
            if changed:print(now(),seed,stage,extra,flush=True)
        rows={};failed=set()
        while True:
            for seed in (1,2):
                if str(seed) in rows or seed in failed: continue
                fail=OUT/f'failure_seed_{seed}.json'
                try:
                    if fail.exists():failed.add(seed);update(seed,'failed',receipt=str(fail));continue
                    require(pins==source(),'Code changed while waiting')
                    upstream=UP/'watch_status.json'
                    status=read(upstream)['seeds'].get(str(seed),{}) if upstream.is_file() else {}
                    if status.get('state')!='complete':
                        detail={'upstream_error':status['error']} if 'error' in status else {}
                        update(seed,'waiting_for_corridor',upstream_state=status.get('state','unreported'),**detail);continue
                    b=binding(seed);require(b is not None,'Complete upstream signal without result')
                    folder=OUT/f'.seed_{seed}'; final=OUT/f'seed_{seed}'
                    if not final.exists():
                        folder.mkdir(exist_ok=True);immutable(folder/'inputs.json',b)
                        for a in PHASES: update(seed,a);phase(folder,a,lock,pins,seed)
                    require(binding(seed)==b,'Upstream input changed during execution')
                    s=publish_seed(seed);require(s['inputs']==b,'Published inputs disagree with upstream')
                    rows[str(seed)]={k:s[k] for k in ('result_sha256','rmse_yards','paired_gains','positive_against_both','meets_absolute_goal')}
                    update(seed,'complete',result_sha256=s['result_sha256'],receipt_sha256=sha(final/'receipt.json'))
                except Exception as e:
                    immutable(fail,dict(utc=now(),seed=seed,error=repr(e),source_sha256=pins));failed.add(seed);update(seed,'failed',receipt=str(fail),error=repr(e))
            if len(rows)+len(failed)==2: break
            time.sleep(interval)
        if failed:raise SystemExit('At least one seed failed; inspect failure_seed_N.json')
        immutable(OUT/'confirmation.json',decision(rows));print(now(),'Both independent seeds verified',flush=True)


def seed_summary_with_parity():
    f=OUT/'seed_0'; s=seed_summary(f,0);s.update(fixture_parity=read(f/'evaluation/result.json')['fixture_parity'],pilot_sha256=PILOT)
    require(s==read(f/'receipt.json'),'Published fixture receipt changed');return s


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['finalize-fixture','watch']);p.add_argument('--interval',type=int,default=60);a=p.parse_args()
    require(a.interval>0,'Expected positive interval');verify_code()
    if a.action=='finalize-fixture':
        require(binding(0)==read((OUT/('seed_0' if (OUT/'seed_0').exists() else '.seed_0'))/'inputs.json'),'Fixture inputs changed')
        publish_seed(0)
    else:watch(a.interval)
