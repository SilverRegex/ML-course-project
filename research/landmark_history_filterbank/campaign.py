import argparse
import datetime
import os
import shutil
import signal
import subprocess
import sys
import time
import traceback

from common import CACHE,CACHE_SHA,HOME,NORM,NORM_SHA,PROJECT,REFERENCE,ROLE,RUN,SOURCE,check,check_freeze,read,sha,write

ARMS=('innovation','slow_proxy')
RELEASE=RUN/'release'
ARCHIVE='research/public_solutions/code/chack3/nfl2026-1st-place-train/source.py'
DEPENDS=('research/role_corridor_energy/release_data.py','research/role_corridor_serving/predictor.py','research/joint_energy_decoder/scene.py','research/flight_corridor/features.py')


def now():return datetime.datetime.now().astimezone().isoformat()


def freeze():
    check(SOURCE==PROJECT and not (HOME/'freeze.json').exists(),'Use a fresh source release')
    files=[*HOME.glob('*.py'),HOME/'protocol.md',* (PROJECT/'src').glob('*.py'),* (PROJECT/'scripts').glob('*.py'),PROJECT/ARCHIVE,NORM,*[PROJECT/path for path in DEPENDS]]
    refs={REFERENCE:'da4596d8da4b4a4756ee7b8a5cf8c44f930818e04ce1fe356b42f9a69bbed289',ROLE:'30f8507cfcdc3ac2294c6a6881787efab5704d298e99d43146237f9f7adfe41b',
          PROJECT/'runtime/objective_transport/forecasts.parquet':'a295a3b87514472cefb42855a58a21281d817b34a15865930f0cc1bf23731f60',CACHE/'split.json':'c0c979e0572556c80ade0f72bff93551b122d3b1900e326a132ab0989d6ea48a',CACHE/'manifest.json':'cd12c663f1a9205544bf151e216eb9c0fd4829ac033c6c1fcf2d9ddb7e4c1d45'}
    check(all(sha(path)==digest for path,digest in refs.items()),'Invalid reference identity');RELEASE.mkdir(parents=True,exist_ok=False);digests={}
    for path in files:
        relative=path.relative_to(PROJECT);dest=RELEASE/relative;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,dest);dest.chmod(0o444);digests[str(relative)]=sha(dest)
    write(HOME/'freeze.json',dict(frozen_at=now(),protocol=digests[str((HOME/'protocol.md').relative_to(PROJECT))],cache=CACHE_SHA,normalization=NORM_SHA,files=digests,
          references={str(path.relative_to(PROJECT)):digest for path,digest in refs.items()},seed=0,passes=120,batch_size=64,weight=0.5,devices={'innovation':6,'slow_proxy':7},
          launch='FILTERBANK_PROJECT=<project> .venv-neural/bin/python -B research/landmark_history_filterbank/run/release/research/landmark_history_filterbank/campaign.py run'))
    (HOME/'freeze.json').chmod(0o444)


def event(event_type,**data):
    import json
    with (RUN/'events.jsonl').open('a') as stream:stream.write(json.dumps(dict(time=now(),event=event_type,**data))+'\n')
    print(now(),event_type,data,flush=True)


def gpu_state():return subprocess.check_output(['nvidia-smi','-i','6,7','--query-gpu=index,uuid,memory.used,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().splitlines()


def jobs(stage,commands):
    live={};logs=[];start=time.time();last_token=None;last_progress=start
    try:
        for name,cores,gpu,script,args in commands:
            env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',FILTERBANK_PROJECT=str(PROJECT),CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',
                     TMPDIR=str(RUN/'tmp'),POLARS_MAX_THREADS='1',NUMEXPR_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONPATH=os.pathsep.join(str(SOURCE/local) for local in ('src','scripts','.')))
            logfile=RUN/f'{stage}_{name}.log';log=logfile.open('x');logs.append(log)
            command=['taskset','-c',cores,sys.executable,'-B','-u',str(SOURCE/'research/landmark_history_filterbank'/script),*args]
            proc=subprocess.Popen(command,cwd=SOURCE,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);live[name]=proc
            event('spawn',stage=stage,name=name,pid=proc.pid,log=str(logfile.relative_to(PROJECT)),argv=command,device=gpu)
        while live:
            for name,proc in list(live.items()):
                status=proc.poll()
                if status is not None:
                    check(status==0,f'{stage}/{name} exited {status}; see {stage}_{name}.log');event('finished',stage=stage,name=name);del live[name]
            if not live:break
            disk=sum(path.stat().st_size for path in HOME.rglob('*') if path.is_file());check(disk<450_000_000,'Owned disk limit');token={name:(RUN/f'{stage}_{name}.log').stat().st_size for name in live}
            if token!=last_token:last_progress=time.time();last_token=token
            check(time.time()-last_progress<300,'No progress from live processes for 300 s')
            event('health',stage=stage,pids={name:proc.pid for name,proc in live.items()},seconds=int(time.time()-start),bytes=disk,gpus=gpu_state(),log_bytes=token);time.sleep(10 if stage!='full' else 30)
    finally:
        for proc in live.values():
            if proc.poll() is None:os.killpg(proc.pid,signal.SIGTERM)
        for log in logs:log.close()


def run():
    check(SOURCE==RELEASE,'Must execute frozen release');ident=check_freeze();(RUN/'tmp').mkdir(exist_ok=True);event('campaign',pid=os.getpid(),freeze=ident,gpus=gpu_state());cpus=['96-105','106-115']
    check(all(int(row.split(',')[-2])>=18000 for row in gpu_state()),'Insufficient reserved GPU RAM')
    for stage in ('cpu_gate','cuda_gate','full'):
        jobs(stage,[(arm,cpus[index],'' if stage=='cpu_gate' else str(6+index),'fit.py',[stage,arm]) for index,arm in enumerate(ARMS)])
        receipts=[read(RUN/stage/arm/'receipt.json') for arm in ARMS]
        check(len({receipt['initial'] for receipt in receipts})==1 and len({receipt['parameters'] for receipt in receipts})==1,'Arms not initialized identically')
        for key in ('order','sampled_augmented_batches','updates','ema_updates','shifted'):
            check(receipts[0]['final'][key]==receipts[1]['final'][key],f'Arm stream mismatch: {key}')
        if stage=='cuda_gate':
            for receipt in receipts:
                cpu=read(RUN/'cpu_gate'/receipt['arm']/'receipt.json');check(cpu['initial']==receipt['initial'] and cpu['final']['sampled_augmented_batches']==receipt['final']['sampled_augmented_batches'] and receipt['peak_cuda_bytes']>0,'CUDA gate mismatch')
        event('verified',stage=stage,updates=receipts[0]['final']['updates'],initial=receipts[0]['initial'],order=receipts[0]['final']['order'])
    for script in ('raw','score'):jobs(script,[(script,'96-103','',script+'.py',[])])
    event('complete',result_sha256=sha(HOME/'fixed_final/result.json'))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('freeze','run'));args=parser.parse_args()
    if args.action=='freeze':freeze()
    else:
        try:run()
        except BaseException as exc:event('FAILED',error=str(exc),traceback=traceback.format_exc());raise
