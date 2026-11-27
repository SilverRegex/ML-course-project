#!/usr/bin/env python3
"""One-shot callback for the active frozen CPU producer. Invoke through after_merge.sh."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RELEASE = 'fb16361988e0af7ea97ee9762605780b62ce3df5'
BASE = ROOT / 'runtime/crossfit_full_cpu' / RELEASE
PRODUCER = BASE / 'source/research/crossfit_champion'
IDENTITIES = ['f74a40290646a4540692dbda6dd81d3f5f1b8d3802d3f482d31f73dba87ad2a8',
              '88451fe19d6bc680cd700e262ca79db15931de6f6c22bb7286dc43b4203ffcdc',
              'ce7f3e9783e9abebcaebedc7c002ccec2fe80df5a52ab7de8fb76f6998b57fd5']


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def check(condition,message):
    if not condition: raise ValueError(message)


def readiness():
    check(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU only')
    check(digest(PRODUCER/'crossfit.py')=='580a47519beacd33422fd5916b2b8b8abf663c343ec7a2b639816353e403589e','Frozen producer source changed')
    check(digest(PRODUCER/'folds.py')=='b9a5496aea36943e16371d5a812671968e69ad1dbb52dbe464a4db5e8109e4fa','Fold source changed')
    for i,expected in enumerate(IDENTITIES,1):
        path=BASE/f'fold_{i}'/'identity.json';check(digest(path)==expected,f'Changed original fold {i} identity')
        value=json.loads(path.read_text())
        for name,sha in value['source_sha256'].items():
            check(digest(BASE/'source'/name)==sha,f'Frozen training dependency changed: {name}')
    return json.loads((BASE/'status.json').read_text())


def main():
    p=argparse.ArgumentParser(description=__doc__);group=p.add_mutually_exclusive_group();group.add_argument('--check-readiness',action='store_true');group.add_argument('--verify-only',action='store_true');p.add_argument('--fold-runs',type=Path,nargs=3);args=p.parse_args();status=readiness()
    if args.check_readiness:
        print(json.dumps(dict(producer=RELEASE,stage=status['stage'],pinned_fold_identities=3,final_scoring_run=False)));return
    merged=BASE/'merged';receipt=merged/'receipt.json';teacher=merged/'teacher.parquet'
    check(receipt.is_file() and teacher.is_file(),'Producer has not published its complete merge')
    published=json.loads(receipt.read_text());hash_before=digest(receipt)
    if status.get('stage')=='complete':
        check(Path(status.get('receipt','')).resolve()==receipt and status['teacher_sha256']==published['teacher_sha256'],'Supervisor completion record differs')
    if not args.verify_only:
        # The consumer calls --verify-only before accepting this digest. A
        # self-hash alone cannot authorize a teacher supplied to the public CLI.
        subprocess.run([str(HERE/'run.sh'),'final','--teacher',str(teacher),'--receipt',str(receipt)],cwd=ROOT,check=True)
        return
    check(digest(teacher)==published['teacher_sha256'],'Merged teacher differs from its published receipt')
    # Invoke verification from the same checkout as the supervised fits. Use the shared
    # parent data explicitly: the frozen source checkout contains no copies of the cache.
    sys.path.insert(0,str(PRODUCER));import crossfit
    frozen=crossfit.frozen(); cache=ROOT/'data/cache/leading_reference'; raw_dir=ROOT/'data/raw/train'
    manifest,roster=crossfit.folds.inputs(cache); raw=crossfit.folds.raw_rows(roster,manifest,raw_dir,coordinates=True)
    import pandas as pd
    table=pd.read_parquet(teacher); records=published['fold_receipts'];check(len(records)==3,'Missing fold receipts')
    runs={}
    for directory in args.fold_runs or [BASE/f'fold_{n}' for n in (1,2,3)]:
        identity=directory/'identity.json'; n=json.loads(identity.read_text())['fold']
        check(type(n) is int and n in (1,2,3) and n not in runs and digest(identity)==IDENTITIES[n-1],'Source run is not a pinned production fold')
        runs[n]=directory
    for fold in frozen['folds']:
        n=fold['fold']; expected=raw[raw.game_id.isin(fold['held_out_games'])].reset_index(drop=True)
        part,rec=crossfit.expected_full(runs[n],fold,roster,expected)
        check([v for v in records if v['fold']==n]==[rec],'Embedded receipt differs from validated source')
        source=part.sort_values(crossfit.KEYS).reset_index(drop=True)
        supplied=table[table.fold==n].sort_values(crossfit.KEYS).reset_index(drop=True)
        check(source.equals(supplied),'Merged coordinates differ from original held-out fold')
    check(hash_before==digest(receipt) and digest(teacher)==published['teacher_sha256'],'Merged files changed during verification')
    print(json.dumps(dict(verified_merge_receipt_sha256=hash_before,teacher_sha256=published['teacher_sha256'],producer=RELEASE)))


if __name__=='__main__':main()
