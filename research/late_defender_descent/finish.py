"""Complete one owned CPU run after its detached fitter exits; never restart a failed fit."""
import argparse
from datetime import datetime, timezone
import os
import json
from pathlib import Path
import subprocess
import sys
import time

import psutil

HERE=Path(__file__).resolve().parent


def finish(run, pid, created):
    run=run.resolve(); directory=run.parent
    def record(stage, **extra):
        path=directory/'finish_status.tmp';path.write_text(json.dumps(dict(stage=stage,utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),fit_pid=pid,**extra),indent=2)+'\n');path.replace(directory/'finish_status.json')
    expected=[sys.executable,'-Bu',str(HERE/'study.py'),'fit',str(run)]
    with (directory/'finish_owner.json').open('x') as f:json.dump(dict(pid=os.getpid(),fit_pid=pid,fit_creation_time=created,fit_argv=expected),f)
    try:
        while psutil.pid_exists(pid):
            try:
                p=psutil.Process(pid)
                if abs(p.create_time()-created)>.01 or p.status()==psutil.STATUS_ZOMBIE:break
                if p.cmdline()!=expected:raise ValueError('Unexpected fitter command; refusing handoff')
            except psutil.NoSuchProcess:break
            record('awaiting_fit');time.sleep(15)
        if not (run/'fit.json').is_file():raise RuntimeError('Fitter exited without completed model files; see fit.log')
        for stage,script in [('predict','study.py'),('score','score.py'),('verify','score.py')]:
            record(stage)
            with (directory/f'{stage}.log').open('x') as f:subprocess.run([sys.executable,'-Bu',str(HERE/script),stage,str(run)],check=True,stdout=f,stderr=subprocess.STDOUT)
        record('complete',result=str(run/'fixed_final/result.json'))
    except BaseException as ex:
        record('failed',error=repr(ex));raise


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('run',type=Path);ap.add_argument('--fit-pid',type=int,required=True);ap.add_argument('--fit-created',type=float,required=True);a=ap.parse_args();finish(a.run,a.fit_pid,a.fit_created)
