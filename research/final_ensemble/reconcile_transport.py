"""Preserve byte-identical fit receipts after an already-running migration.

The migration bridge serializes an equivalent receipt without its final newline.
The dispatcher must not copy those different bytes over a sealed local receipt.
Only serialization is repaired, after complete migration, before dispatch resumes.
"""
import base64
import fcntl
import json
import os
from pathlib import Path
import signal
import time

from common import RUN, HERE, read, put, require, sha
from dispatch import remote, REMOTE

JOBS = ('fold_1/role_seed0', 'fold_2/long_seed0',
        'fold_2/role_seed0', 'fold_1/native_seed0')


def publish(value):
    path = RUN/'receipt_transport_status.json'
    temporary = path.with_suffix('.partial')
    temporary.write_text(json.dumps(dict(at_unix=time.time(), **value), indent=2)+'\n')
    temporary.replace(path)


def reconcile(name):
    directory = RUN/name
    require(read(directory/'migration_complete.json')['remote_final_reconciled'],
            'Migration is not complete')
    raw = (directory/'fit.json').read_bytes()
    expected = read(directory/'fit.json')
    require(expected['final_pass'] == 120 and expected['final_sha256'] == sha(directory/'final.pt'),
            'Local fixed-final export differs')
    result = remote('''import base64,hashlib,json,os,sys,tempfile
from pathlib import Path
d=Path(sys.argv[1]);incoming=base64.b64decode(sys.argv[2]);p=d/'fit.json';old=p.read_bytes()
assert json.loads(old)==json.loads(incoming), 'Receipt content differs, not just serialization'
assert hashlib.sha256((d/'final.pt').read_bytes()).hexdigest()==json.loads(incoming)['final_sha256']
if old!=incoming:
 with tempfile.NamedTemporaryFile(dir=d,delete=False) as f:
  f.write(incoming);f.flush();os.fsync(f.fileno());temporary=Path(f.name)
 try:
  assert p.read_bytes()==old, 'Concurrent receipt modification'
  os.replace(temporary,p)
 finally:
  temporary.unlink(missing_ok=True)
names=('final.pt','identity.json','fit.json','normalization.json','epochs.jsonl')
print(json.dumps(dict(old_sha256=hashlib.sha256(old).hexdigest(),
 files={n:hashlib.sha256((d/n).read_bytes()).hexdigest() for n in names},
 semantic_receipt_unchanged=True)))''', REMOTE+'/runtime/final_ensemble/'+name,
                    base64.b64encode(raw).decode())
    require(all(sha(directory/file) == digest for file, digest in result['files'].items()),
            'Final migrated source files differ from local sealed bytes')
    put(directory/'receipt_transport_reconciliation.json',
        dict(**result, at_unix=time.time(), source_sha256=sha(Path(__file__))))
    return dict(name=name, **result)


def main():
    import psutil
    with (RUN/'receipt_transport.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pause = read(RUN/'dispatch_receipt_transport_pause.json')
        dispatcher = psutil.Process(pause['pid'])
        require(dispatcher.create_time() == pause['creation_time'] and
                dispatcher.cmdline() == pause['argv'] and dispatcher.status() == psutil.STATUS_STOPPED,
                'Dispatcher pause ownership differs')
        started = time.monotonic()
        pending = list(JOBS)
        records = []
        while pending:
            for name in list(pending):
                if (RUN/name/'migration_complete.json').exists():
                    records.append(reconcile(name)); pending.remove(name)
            publish(dict(stage='reconciling', pending=pending, completed=records,
                         dispatcher_pid=dispatcher.pid))
            require(time.monotonic()-started < 1800, 'Migration reconciliation exceeded 30 minutes')
            if pending:
                time.sleep(10)
        require(dispatcher.create_time() == pause['creation_time'] and
                dispatcher.cmdline() == pause['argv'] and dispatcher.status() == psutil.STATUS_STOPPED,
                'Dispatcher ownership changed before resume')
        put(RUN/'receipt_transport_acceptance.json', dict(records=records,
            source_sha256=sha(Path(__file__)), training_recipe_unchanged=True,
            local_sealed_receipts_unchanged=True, at_unix=time.time()))
        dispatcher.send_signal(signal.SIGCONT)
        publish(dict(stage='complete', records=records, dispatcher_resumed=True,
                     dispatcher_pid=dispatcher.pid))


if __name__ == '__main__':
    main()
