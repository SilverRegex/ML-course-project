"""Bind a successful native numerical fixture and all downstream execution code before treatment scoring."""
import datetime
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
FILES=('heads.py','score.py','supervise.py','check_fixture.py','lock_readouts.py','release/seal.json','release/protocol.md','native_fixture/parity.json')


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def check():
    receipt=json.loads((HERE/'readout_seal.json').read_bytes());assert receipt['files']=={name:sha(HERE/name) for name in FILES}
    return sha(HERE/'readout_seal.json')


if __name__=='__main__':
    fixture=json.loads((HERE/'native_fixture/parity.json').read_bytes());assert fixture['accepted'] and fixture['training_rows']==498849 and fixture['raw_rows']==62758
    assert not (HERE/'heads').exists() and not (HERE/'scored').exists()
    with (HERE/'readout_seal.json').open('x') as stream:json.dump(dict(time=datetime.datetime.now().astimezone().isoformat(),files={name:sha(HERE/name) for name in FILES}),stream,indent=2)
    for name in (*FILES,'readout_seal.json'):(HERE/name).chmod(0o444)
    print(check(),flush=True)
