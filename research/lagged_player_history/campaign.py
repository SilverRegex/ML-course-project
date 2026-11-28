"""Single-attempt launcher and periodic resource/checkpoint monitor. Never restarts a trainer."""
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent;PROJECT=HERE.parents[1];RUN=HERE/'run';RELEASE=RUN/'release';DATA=PROJECT/'data/cache/leading_reference'
BASE='d307fa79c516317d834f4ace7feafc2560ce9790';PROTO='270321a1a3e66893e70cfa623ae09be5c520f463c02e96ffffd747274f44cd0e';ARMS=('synchronous','delayed')


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):return json.loads(path.read_bytes())


def write(path,info):
    with path.open('x') as stream:json.dump(info,stream,indent=2)


def now():return datetime.now(timezone.utc).isoformat()


def check(value,text):
    if not value:raise ValueError(text)


def run():
    local=RELEASE/'research/lagged_player_history';check(sha(local/'protocol.md')==PROTO,'Wrong protocol');gates={};params=[];initial=[]
    for tag,arms in [('cpu',ARMS),('cuda2',(ARMS[0],)),('cuda3',(ARMS[1],))]:
        path=RUN/(tag+'.json');r=read(path);check(r['protocol']==PROTO and r['code']==sha(local/'admit.py') and r['model']==sha(local/'model.py') and all(r['smoke'][arm]['ema_updates']==2 for arm in arms),'Wrong gate')
        gates[tag]=sha(path);params.extend(r['smoke'][arm]['parameters'] for arm in arms);initial.extend(r['smoke'][arm]['initial'] for arm in arms)
    check(len(set(params))==len(set(initial))==1,'Unmatched initial state or capacity');frozen={}
    for folder in ('scripts','src','research'):
        for path in sorted((RELEASE/folder).rglob('*')):
            if path.is_file():frozen[str(path.relative_to(RELEASE))]=sha(path);path.chmod(0o444)
    manifest=RELEASE/'frozen.json';write(manifest,dict(utc=now(),upstream_git=BASE,admission=gates,protocol=PROTO,files=frozen));manifest.chmod(0o444)
    env=dict(PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',POLARS_MAX_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONHASHSEED='0')
    commands={};processes={};gpu=subprocess.check_output(['nvidia-smi','-i','2,3','--query-gpu=index,uuid,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().splitlines()
    check(all(int(row.split(',')[2])>20000 for row in gpu) and shutil.disk_usage(HERE).free>450_000_000,'Insufficient starting disk/GPU resources')
    for arm,gpu_id,cores in zip(ARMS,('2','3'),('32-39','40-47')):
        argv=['taskset','-c',cores,str(PROJECT/'.venv-neural/bin/python'),'-Bu','research/lagged_player_history/train.py','--model','champion','--output',f'jobs/{arm}','--cache',str(DATA),'--controls',json.dumps(dict(clock=arm)),
            '--normalization','research/discovery_20261127_normalization.json','--epochs','120','--seed','0','--batch-size','64','--hidden-dim','256','--loss','gaussian','--optimizer','radam','--precision','float32','--learning-rate','.0005','--weight-decay','.0001','--clip-norm','200','--ema-start','30','--ema-decay','.9995','--workers','2','--threads','4','--device','cuda:0','--progress-seconds','20']
        commands[arm]=dict(argv=argv,env={**env,'CUDA_VISIBLE_DEVICES':gpu_id},cwd=str(RELEASE))
    intent=RUN/'intent.json';write(intent,dict(utc=now(),commands=commands,release=sha(manifest),gates=gates,inventory=gpu,supervisor=os.getpid(),controller_sha256=sha(HERE/'campaign.py'),budgets=dict(epochs=120,updates=23520,ema_updates=17640,parameters=params[0])))
    for arm,cmd in commands.items():
        stream=(RUN/f'logs/{arm}.log').open('x');processes[arm]=subprocess.Popen(cmd['argv'],cwd=cmd['cwd'],env={**os.environ,**cmd['env']},stdout=stream,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True);stream.close()
    write(RUN/'launch.json',dict(utc=now(),intent=sha(intent),pids={arm:proc.pid for arm,proc in processes.items()}));print('launched',now(),{arm:proc.pid for arm,proc in processes.items()},flush=True)
    start=time.monotonic()
    while True:
        rows={};alerts=[]
        for arm,proc in processes.items():
            folder=RELEASE/'jobs'/arm;pointer=folder/'training_state/latest.json';status=folder/'status.json';log=RUN/f'logs/{arm}.log';exitcode=proc.poll()
            row=dict(pid=proc.pid,exit=exitcode,committed=read(pointer)['completed_pass'] if pointer.exists() else 0);state=read(status) if status.exists() else {};row['status']=state.get('state','starting');row['eta_s']=state.get('estimated_remaining_seconds')
            if exitcode not in (None,0) or (exitcode==0 and row['committed']!=120):alerts.append(arm+': exited unexpectedly; no automatic retry')
            if exitcode is None and time.time()-log.stat().st_mtime>180:alerts.append(arm+': no trainer progress for 180s')
            rows[arm]=row
        used=int(subprocess.check_output(['du','-sb',str(HERE)],text=True).split()[0]);free=shutil.disk_usage(HERE).free
        if used>420_000_000 or free<180_000_000:alerts.append('Low disk headroom; inspect; no automatic deletion')
        status=dict(utc=now(),elapsed_s=time.monotonic()-start,bytes=used,free_bytes=free,gpu=subprocess.check_output(['nvidia-smi','-i','2,3','--query-gpu=index,utilization.gpu,memory.used','--format=csv,noheader'],text=True).splitlines(),jobs=rows,alerts=alerts)
        with (RUN/'monitor.jsonl').open('a') as stream:stream.write(json.dumps(status)+'\n')
        if alerts:print('ALERT',status,flush=True)
        if all(proc.poll() is not None for proc in processes.values()):break
        time.sleep(30)
    write(RUN/'training_completion.json',status);check(all(row['exit']==0 and row['committed']==120 for row in rows.values()),'Full fit failed; no retry')


if __name__=='__main__':run()
