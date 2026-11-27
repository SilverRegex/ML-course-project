"""Launch the local one-shot watcher detached and attest its live OS identity."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from common import HERE, OUT, ROOT, read, require, sha, write


def start():
    require(sys.executable==str(ROOT/'.venv-neural/bin/python'), 'Run with .venv-neural/bin/python')
    if (OUT/'confirmation.json').exists():
        print('Already complete:',OUT/'confirmation.json');return
    require((HERE/'seed0_parity.json').is_file(),'Seed-0 parity must pass first')
    os.sched_setaffinity(0,{0,1,2,3})
    cmd=[sys.executable,'-u',str(HERE/'watch.py'),'watch','--interval','60']
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',POLARS_MAX_THREADS='1',PYTHONOPTIMIZE='0')
    with (OUT/'watch.log').open('a') as log:
        proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    for _ in range(100):
        require(proc.poll() is None, f'Watcher exited; see {OUT}/watch.log')
        path=OUT/'watch_status.json'
        if path.is_file():
            state=read(path)
            if state['pid']==proc.pid and state['seeds']:break
        time.sleep(.1)
    else: raise RuntimeError(f'No live startup heartbeat from PID {proc.pid}: inspect watch.log and PID before restarting')
    p=Path('/proc')/str(proc.pid)
    actual=(p/'cmdline').read_bytes().rstrip(b'\0').split(b'\0')
    require(actual==list(map(os.fsencode,cmd)) and os.getsid(proc.pid)==os.getpgid(proc.pid)==proc.pid and
            sorted(os.sched_getaffinity(proc.pid))==[0,1,2,3] and b'CUDA_VISIBLE_DEVICES=' in (p/'environ').read_bytes().split(b'\0'),'Detached identity differs')
    proof=dict(pid=proc.pid,proc_start_ticks=(p/'stat').read_text().rsplit(')',1)[1].split()[19],
               boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),cmd=cmd,detached_session=proc.pid,
               cwd=str((p/'cwd').resolve()),status=state,receipt_sha256=sha(HERE/'seed0_parity.json'),
               owned_bytes=sum(f.stat().st_size for root in (HERE,OUT) for f in root.rglob('*') if f.is_file()))
    archive=OUT/f'start_{proc.pid}_{proof["proc_start_ticks"]}.json';write(archive,proof,once=True)
    write(HERE/'watcher_start.json',proof);print(json.dumps(proof,indent=2))


if __name__=='__main__':start()
