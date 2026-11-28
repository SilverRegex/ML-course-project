"""Resolve live placement and pass counts, including migrated continuations."""
import json
from pathlib import Path
import time

from common import RUN,read


def snapshot():
    import psutil
    status=read(RUN/'status.json');entries=[]
    for name,entry in status['running'].items():
        directory=RUN/name;migrated=directory/'migration_process.json';host=entry.get('host','local');last=entry['last'];pid=entry['pid']
        if migrated.exists() and not (directory/'migration_complete.json').exists():
            host='local_migration';pid=read(migrated)['pid'];path=directory/'epochs.jsonl'
            lines=path.read_text().splitlines()if path.exists()else[]
            if lines:last=json.loads(lines[-1])
        live=None
        if host.startswith('local'):
            try:p=psutil.Process(pid);live=p.is_running()and p.status()!=psutil.STATUS_ZOMBIE
            except psutil.NoSuchProcess:live=False
        entries.append(dict(name=name,host=host,pid=pid,live=live,pass_number=last.get('epoch'),
                            skipped_updates=last.get('skipped_updates')))
    actual_final=[p for p in (RUN/'all18').glob('*/fit.json')]
    result=dict(at_unix=time.time(),running=entries,finished_backbone_files=len(list(RUN.glob('*/**/fit.json'))),
       final_all18_backbones=len(actual_final),queue_completed=status['completed'],queue_failed=status['failed'],
       post=read(RUN/'post_status.json'),finish=read(RUN/'finish_status.json'),free_bytes=__import__('shutil').disk_usage(RUN).free)
    return result


if __name__=='__main__':print(json.dumps(snapshot(),indent=2))
