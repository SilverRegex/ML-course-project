"""Standalone factory binding for the unmodified, checksum-bound Gaussian training loop."""
import fcntl
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
import train_leading as native
from model import ARMS,HistoryChampion

PROTO='270321a1a3e66893e70cfa623ae09be5c520f463c02e96ffffd747274f44cd0e'
base_hash=native.training_source_hashes;base_save=native.save_training_state


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def check(condition,message):
    if not condition:raise ValueError(message)


def inputs(trainer,**options):
    hashes=base_hash(trainer,**options)
    for name in ('model.py','protocol.md','train.py'):hashes[str((HERE/name).relative_to(ROOT))]=sha(HERE/name)
    return hashes


def factory(name,hidden_dim,clock):
    check(name=='champion' and hidden_dim==256 and clock in ARMS,'Wrong standalone job');return HistoryChampion(clock=clock,hidden_dim=hidden_dim)


def save(directory,**options):
    with (ROOT/'jobs/checkpoint.lock').open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
        return base_save(directory,**options)


if __name__=='__main__':
    manifest=json.loads((ROOT/'frozen.json').read_bytes());check(all(sha(ROOT/key)==value for key,value in manifest['files'].items()) and sha(HERE/'protocol.md')==PROTO,'Frozen sources changed')
    native.make_model=factory;native.training_source_hashes=inputs;native.save_training_state=save;native.main()
