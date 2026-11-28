"""Verify each final mirror once, independently of the corresponding trainer."""
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import time

from verify import CLOCK, GOAL, ROOT, read, sha, verify


def publish(path, value):
    tmp = path.with_suffix('.tmp'); tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n'); os.replace(tmp,path)


def mirror_stage(folder, status):
    """Older monitors published remote completion before the local transfer finished."""
    stage = status['stage']
    if stage == 'failed':
        raise RuntimeError(status.get('error', 'Campaign monitor failed'))
    if stage == 'complete' and 'files' not in status:
        if status.get('remote', {}).get('status', {}).get('stage') == 'complete':
            return 'mirroring'
        raise ValueError('Completion receipt missing the local hash inventory')
    if stage == 'complete' and (not status['files'] or not (folder/'final/hashes.json').is_file()):
        raise ValueError('Local completion receipt published without sealed final artifacts')
    return stage


def main():
    folder = ROOT/'runtime/trajectory_verification'; folder.mkdir(exist_ok=True)
    with (folder/'watch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        pending = {GOAL,CLOCK}; states = {}
        while pending:
            for study in sorted(pending):
                mirror=ROOT/'runtime'/study/'monitor'; terminal=folder/(study+'.json')
                try:
                    status=read(mirror/'status.json'); stage=mirror_stage(mirror,status); states[study]=stage
                    if stage!='complete': continue
                    stamp=verify(study)
                    if terminal.exists() and read(terminal)!=stamp: raise ValueError('Conflicting verification result')
                    if not terminal.exists(): publish(terminal,stamp)
                    states[study]='verified'; pending.remove(study)
                except Exception as exc:
                    # Leave the other campaign's verifier operational; surface the failure.
                    states[study]={'error':repr(exc)}; pending.remove(study)
            publish(folder/'status.json',dict(utc=datetime.now(timezone.utc).isoformat(),states=states,verifier=sha(Path(__file__).with_name('verify.py'))))
            if pending: time.sleep(60)
        if any(v!='verified' for v in states.values()): raise RuntimeError(states)


if __name__=='__main__': main()
