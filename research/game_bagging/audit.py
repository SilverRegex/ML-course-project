"""Read-only audit of three complement-only fits and normalizers in the producer checkout."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'runtime/game_bagging'
COMMIT='fb16361988e0af7ea97ee9762605780b62ce3df5'
RUN=ROOT/'runtime/crossfit_full_cpu'/COMMIT
FROZEN=RUN/'source/research/crossfit_champion'
CACHE=ROOT/'data/cache/leading_reference'
RAW=ROOT/'data/raw/train'
PROTOCOL='1e3ea9636ece919c8797039877b6c127cd05e7f344c3ec385916c64917ed6157'
IDENTITIES=['f74a40290646a4540692dbda6dd81d3f5f1b8d3802d3f482d31f73dba87ad2a8',
            '88451fe19d6bc680cd700e262ca79db15931de6f6c22bb7286dc43b4203ffcdc',
            'ce7f3e9783e9abebcaebedc7c002ccec2fe80df5a52ab7de8fb76f6998b57fd5']
SOURCE={'crossfit.py':'580a47519beacd33422fd5916b2b8b8abf663c343ec7a2b639816353e403589e',
        'folds.py':'b9a5496aea36943e16371d5a812671968e69ad1dbb52dbe464a4db5e8109e4fa'}


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def read(path):return json.loads(Path(path).read_bytes())


def require(ok, message):
    if not ok:raise ValueError(message)


def setup():
    os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',
                      NUMEXPR_NUM_THREADS='1',ARROW_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    launch=read(RUN/'launch.json');require(launch['commit']==COMMIT and launch['cpu_only'],'Unexpected producer release')
    excluded=set()
    for job in launch['jobs'].values():
        cmd=job['command'];first,last=map(int,cmd[cmd.index('-c')+1].split('-'));excluded.update(range(first,last+1))
    available=sorted(os.sched_getaffinity(0)-excluded)
    require(available,'No allowed CPU outside producer affinity');os.sched_setaffinity(0,available[-2:])
    require(sha(HERE/'protocol.md')==PROTOCOL and all(sha(FROZEN/k)==v for k,v in SOURCE.items()),'Frozen protocol or producer changed')
    sys.path.insert(0,str(FROZEN));import crossfit as cf
    cf.torch.set_num_threads(2);cf.torch.set_num_interop_threads(1)
    import pyarrow as pa
    pa.set_cpu_count(1);pa.set_io_thread_count(1)
    return cf


def membership(cf,recompute):
    start=time.monotonic();manifest,train,data=cf.load_parent(CACHE)
    require(sha(CACHE/'split.json')=='c0c979e0572556c80ade0f72bff93551b122d3b1900e326a132ab0989d6ea48a','Temporal split changed')
    dev=cf.pd.DataFrame(read(CACHE/'split.json')['validation']);dg=set(map(int,dev.game_id))
    tg=set(map(int,train.game_id));require((len(train),len(tg),len(dev),len(dg))==(12544,240,1559,32) and
            set(train.week)==set(range(1,17)) and set(dev.week)=={17,18} and not tg&dg and
            not set(train.game_play_id)&set(dev.game_play_id),'Fold/development population overlaps')
    plan=cf.frozen();train_keys=cf.folds.raw_rows(train,manifest,RAW)
    require(cf.folds.key_hash(train_keys)==plan['cohort_forecast_keys_sha256'] and len(train_keys)==498849,'Wrong training frame universe')
    report=[];all_fit=Counter();all_held=Counter()
    for f in plan['folds']:
        n=f['fold'];d=RUN/f'fold_{n}';identity=read(d/'identity.json');fit,held=cf.membership(train,f,False)
        a=set(map(int,fit.game_id));b=set(map(int,held.game_id));all_fit.update(a);all_held.update(b)
        require(sha(d/'identity.json')==IDENTITIES[n-1] and all(sha(RUN/'source'/p)==v for p,v in identity['source_sha256'].items()) and
                identity['recipe']==cf.recipe(False) and set(identity['training_games'])==a and set(identity['held_out_games'])==b,
                'Unexpected fold run/source/recipe')
        require(len(a)==160 and len(b)==80 and a|b==tg and not a&b and not (a|b)&dg and
                cf.hash_json(cf.play_keys(fit))==identity['training_keys_sha256'] and cf.hash_json(cf.play_keys(held))==identity['held_out_keys_sha256'],
                'Fold game/roster hashes differ')
        contract=read(d/'normalization.json');expected=read(FROZEN/'normalization'/f'fold_{n}.json')
        require(contract==expected and contract['contract_sha256']==cf.NORMALIZATIONS[n]==identity['normalization_sha256'], 'Wrong fold normalization')
        rows=int(train_keys.game_id.isin(a).sum());sp=contract['split']
        require(sp['training_keys_sha256']==identity['training_keys_sha256'] and sp['validation_keys_sha256']==identity['held_out_keys_sha256'] and
                sp['training_weeks']==sp['validation_weeks']==list(range(1,17)) and sp['training_games']==160 and
                sp['training_plays']==len(fit) and sp['validation_plays']==len(held) and all(v==rows for v in contract['target_count'].values()),
                'Missing complement-only normalization provenance')
        # Expose only the exact allowed play objects, even to the borrowed trusted fitter.
        allowed={k:data[k] for k in fit.game_play_id};require(not set(allowed)&set(dev.game_play_id),'Development values in fit input')
        computed,_,_=cf.normalization(fit,held,allowed,manifest,None if recompute else d/'normalization.json')
        require(computed==contract,'Recomputed normalization differs from training contract')
        report.append(dict(fold=n,fit_games=len(a),held_games=len(b),fit_plays=len(fit),held_plays=len(held),fit_rows=rows,
                           fit_weeks=sp['training_weeks'],development_game_intersections=0,development_play_intersections=0,
                           fit_key_sha256=sp['training_keys_sha256'],identity_sha256=IDENTITIES[n-1],normalization_sha256=contract['contract_sha256'],
                           normalization_file_sha256=sha(d/'normalization.json'),optimizer_updates=120*(len(fit)//64),ema_updates=90*(len(fit)//64)))
        print(f'Fold {n}: {len(a)} fitting games, {len(fit)} plays, {rows} target rows; normalization verified',file=sys.stderr,flush=True)
    require(set(all_fit)==set(all_held)==tg and set(all_fit.values())=={2} and set(all_held.values())=={1},'Fold bags or held-out partition differ')
    return dict(producer=COMMIT,assignment_sha256=cf.ASSIGNMENT,protocol_sha256=PROTOCOL,full_normalization_recomputed=recompute,
                folds=report,train_games=240,development_games=32,development_plays=1559,development_weeks=[17,18],
                every_training_game_in_two_bags=True,pairwise_shared_training_games=80,cpus=sorted(os.sched_getaffinity(0)),
                seconds=time.monotonic()-start)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--recompute',action='store_true');args=a.parse_args()
    print(json.dumps(membership(setup(),args.recompute),indent=2,allow_nan=False))
