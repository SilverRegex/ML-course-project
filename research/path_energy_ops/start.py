"""Create a commit-pinned local checkout, then run admission and production in a detached session."""
import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time

ROOT=Path(__file__).resolve().parents[2]
FILES=['src','scripts','research/end_to_end_path_energy','research/path_energy_ops',
       'research/origin_innovation/extract.py','research/public_solutions/code/chack3/nfl2026-1st-place-train/source.py']
INPUTS=['data/cache/leading_reference/'+f for f in ('data.pkl','manifest.json','split.json')]+[
       f'data/raw/train/{kind}_2023_w{w}.csv' for w in (17,18) for kind in ('input','output')]+[
       'runtime/role_corridor/role_final.pt','runtime/role_final_pair/role_specialized/final_predictions.parquet']


def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def put(path,rec):
    tmp=path.with_suffix('.writing');tmp.write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def chain(run):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='0',OPENBLAS_NUM_THREADS='1');env.pop('PYTHONPATH',None)
    for phase in ('preflight','production'):
        put(run/'status.json',dict(stage=phase,utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid()))
        cmd=[sys.executable,'-Bu',str(run/'source/research/path_energy_ops/run.py'),str(run),'--mode',phase]
        try:
            subprocess.run(cmd,env=env,cwd=run/'source',check=True)
            if phase=='preflight':
                prior=json.loads((run/'source/research/end_to_end_path_energy/preflight.json').read_bytes());actual=json.loads((run/'preflight/receipt.json').read_bytes())
                for arm,ref in prior['fits'].items():
                    for k in ('model_state_sha256','initial_sha256','shuffle_sha256','updates'):
                        if actual['fits'][arm][k]!=ref[k]:raise ValueError(f'Parallel preflight changed {arm}.{k}')
                for metric in ('raw_rmse_yards','raw_player_energy_yards'):
                    if any(abs(actual[metric][a]-v)>1e-12 for a,v in prior[metric].items()):raise ValueError('Parallel metric replay differs')
                put(run/'preflight/parallel_parity.json',dict(reference_sha256=digest(run/'source/research/end_to_end_path_energy/preflight.json'),
                      receipt_sha256=digest(run/'preflight/receipt.json'),all_three_final_states_exact=True,raw_metrics_within_1e_12=True,rows=actual['raw_dev_rows']))
        except BaseException as e:
            put(run/'status.json',dict(stage='failed',phase=phase,error=str(e),utc=datetime.now(timezone.utc).isoformat()));raise
    put(run/'status.json',dict(stage='complete',production_acceptance_sha256=digest(run/'production/verification.json'),utc=datetime.now(timezone.utc).isoformat()))


def launch(commit):
    if len(commit)!=40 or subprocess.check_output(['git','rev-parse',commit+'^{commit}'],cwd=ROOT,text=True).strip()!=commit:raise ValueError('Full commit required')
    if not set(range(60,72))<=os.sched_getaffinity(0) or shutil.disk_usage(ROOT).free<900*2**20:raise RuntimeError('Insufficient CPU affinity or disk space')
    run=ROOT/'runtime/path_energy_full_cpu'/commit;run.mkdir(parents=True,exist_ok=False);check=run/'source';check.mkdir()
    buf=subprocess.check_output(['git','archive',commit,'--',*FILES],cwd=ROOT)
    with tarfile.open(fileobj=io.BytesIO(buf),mode='r:') as tar:tar.extractall(check,filter='data')
    h={}
    for name in INPUTS:
        dst=check/name;dst.parent.mkdir(parents=True,exist_ok=True);os.link(ROOT/name,dst);h[name]=digest(dst)
    cmd=[sys.executable,'-Bu',str(check/'research/path_energy_ops/start.py'),'--chain',str(run)]
    intent=dict(commit=commit,command=cmd,source_archive_sha256=hashlib.sha256(buf).hexdigest(),input_sha256=h,cpu_only=True)
    put(run/'intent.json',intent)
    with (run/'supervisor.log').open('x') as out:p=subprocess.Popen(cmd,cwd=check,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
    kickoff=time.monotonic();status=run/'status.json'
    while not status.exists() and time.monotonic()-kickoff<15 and p.poll() is None:time.sleep(.1)
    if not status.exists() or p.poll() is not None:raise RuntimeError(f'Startup failed: {run}/supervisor.log')
    put(run/'launch.json',{**intent,'pid':p.pid,'session':os.getsid(p.pid),'utc':datetime.now(timezone.utc).isoformat()});print(run,p.pid,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);g=parser.add_mutually_exclusive_group(required=True);g.add_argument('--commit');g.add_argument('--chain',type=Path);arg=parser.parse_args()
    if arg.chain:chain(arg.chain)
    else:launch(arg.commit)
