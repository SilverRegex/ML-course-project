"""Track both registered CUDA queues, free memory and study disk growth until replay completes."""
import json
from pathlib import Path
import shutil
import subprocess
import time

HERE=Path(__file__).resolve().parent
FULL=HERE/'local/release/out/neural/active_roster/full'
MIB=2**20


def read(path):
    return json.loads(path.read_bytes())


def sample():
    now=time.time()
    jobs={}
    alarms=[]
    for path in sorted((FULL/'runs').glob('*/status.json')):
        status=read(path)
        run=path.parent
        pointer=run/'training_state/latest.json'
        complete=(FULL/(run.name+'.json')).is_file()
        current=dict(state=status['state'],step=status.get('pass'),committed=read(pointer)['completed_pass'] if pointer.is_file() else 0,
                     age_seconds=round(now-path.stat().st_mtime),raw_replay=complete)
        jobs[run.name]=current
        if not complete and current['age_seconds']>240:
            alarms.append(run.name+' has a stale heartbeat')
    devices=subprocess.check_output(['nvidia-smi','-i','0,1','--query-gpu=index,uuid,memory.used,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().splitlines()
    for device in devices:
        index, uuid, used_mib, free_mib, utilization = device.split(', ')
        if int(free_mib)<4096:
            alarms.append(f'GPU {index} has {free_mib} MiB free')
    used=int(subprocess.check_output(['du','-sb',str(HERE)]).split()[0]); free=shutil.disk_usage(HERE).free
    if used>=700*MIB or free<=400*MIB:
        alarms.append('Storage approaching limit')
    return dict(time_unix=now,study_bytes=used,disk_free=free,devices=devices,jobs=jobs,alarms=alarms)


if __name__=='__main__':
    with (HERE/'monitor.jsonl').open('a',buffering=1) as log:
        while True:
            record=sample()
            log.write(json.dumps(record)+'\n')
            if record['alarms']:
                print('ALARM',record['alarms'],flush=True)
            if (HERE/'full_acceptance.json').is_file():
                break
            time.sleep(15)
