"""Verified all-week cohorts, game folds and fitting-only normalization."""
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import pickle
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RUN = ROOT/'runtime/final_ensemble'
CACHE = ROOT/'data/cache/leading_reference'
RAW = ROOT/'data/raw/train'
KEYS = ['game_id','play_id','nfl_id','frame_id']
CACHE_SHA = '755699f90f1b62e38429cbd6e354b739fcdd47ce311af89062318cfce372b5dd'
MANIFEST_SHA = 'cd12c663f1a9205544bf151e216eb9c0fd4829ac033c6c1fcf2d9ddb7e4c1d45'
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts'), str(ROOT)]
import fit_leading_normalization as norm
from nfl_reference_predict import SOURCE, _load_reference


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def put(path, value):
    path = Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent) as f:
        f.write(json.dumps(value,indent=2,sort_keys=True,allow_nan=False).encode()+b'\n')
        f.flush(); os.fsync(f.fileno())
        try:
            os.link(f.name,path)
        except FileExistsError:
            require(read(path)==value,f'Conflicting immutable artifact: {path}')


def play_keys(frame):
    require(set(['game_id','play_id','game_play_id','week'])<=set(frame),'Missing cohort fields')
    rows = sorted((int(g),int(p),str(k),int(w)) for g,p,k,w in
                  frame[['game_id','play_id','game_play_id','week']].itertuples(index=False,name=None))
    require(len({r[2] for r in rows})==len(rows) and all(k==f'{g}_{p}' and 1<=w<=18 for g,p,k,w in rows),'Bad cohort identities')
    return rows


def split_keys(view):
    fit, held = (play_keys(view[k]) for k in ('training','validation'))
    require(bool(fit) and {r[0] for r in fit}.isdisjoint(r[0] for r in held),'Empty fitting set or overlapping games')
    return fit,held


def load_parent():
    require(sha(CACHE/'manifest.json')==MANIFEST_SHA,'Changed parent manifest')
    manifest=read(CACHE/'manifest.json')
    with (CACHE/'data.pkl').open('rb') as f:
        require(hashlib.file_digest(f,'sha256').hexdigest()==CACHE_SHA,'Changed trusted pickle')
        f.seek(0); cache=pickle.load(f)
    roster=pd.concat([cache['training'],cache['validation']],ignore_index=True)
    roster=roster.astype({'game_id':'int64','play_id':'int64','week':'int64'})
    require(len(roster)==14103 and roster.game_id.nunique()==272 and set(roster.week)==set(range(1,19)), 'Expected full 18-week cohort')
    require(len(play_keys(roster))==len(roster) and cache['source_sha256']==manifest['source_sha256']
            and cache['source_configuration']==manifest['source_configuration'],'Parent cohort/source differs')
    return manifest,roster,cache


def key_hash(frame):
    return hashlib.sha256(frame.sort_values(KEYS)[KEYS].to_numpy(dtype='<i8').tobytes()).hexdigest()


def raw_week(kind,week,roster,manifest):
    require(kind in ('input','output') and 1<=int(week)<=18,'Unknown raw kind/week')
    path=RAW/f'{kind}_2023_w{int(week):02d}.csv'
    entry=next(r for r in manifest['dataset_files'] if r['path']==str(path.relative_to(ROOT)))
    allowed={f'{int(g)},{int(p)}'.encode() for g,p in roster[KEYS[:2]].itertuples(index=False,name=None)}
    stream=io.BytesIO(); h=hashlib.sha256()
    with path.open('rb') as f:
        header=f.readline(); require(header.startswith(b'game_id,play_id,'),'Unexpected raw keys')
        h.update(header);stream.write(header)
        for line in f:
            h.update(line); end=line.find(b',',line.find(b',')+1)
            if line[:end] in allowed:stream.write(line)
    require(h.hexdigest()==entry['sha256'],'Raw bytes changed')
    stream.seek(0)
    from nfl_reference_predict import HISTORY_COLUMNS
    cols=HISTORY_COLUMNS if kind=='input' else KEYS+['x','y']
    frame=pd.read_csv(stream,usecols=cols)
    require(not frame.duplicated(KEYS).any() and len(frame[KEYS[:2]].drop_duplicates())==len(roster),'Raw membership differs')
    return frame


def raw_labels(roster,manifest):
    return pd.concat([raw_week('output',w,r,manifest).assign(week=int(w)) for w,r in roster.groupby('week')],ignore_index=True).sort_values(KEYS,ignore_index=True)


def freeze_folds():
    manifest,roster,cache=load_parent();del cache
    raw=raw_labels(roster,manifest)
    require(len(raw)==561607,'All-week future row count differs')
    games=raw.groupby(['week','game_id']).size().rename('rows').reset_index()
    loads=[0,0,0]; groups=[[],[],[]];offset=0
    for week,group in games.groupby('week'):
        n=len(group); quota=[n//3+int((i-offset)%3<n%3) for i in range(3)]; offset=(offset+n)%3
        for r in sorted(group.itertuples(index=False),key=lambda r:(-r.rows,digest([20261128,int(r.game_id)]))):
            k=min((i for i in range(3) if quota[i]),key=lambda i:(loads[i],i))
            quota[k]-=1;loads[k]+=int(r.rows);groups[k].append(int(r.game_id))
    universe=sorted(map(int,roster.game_id.unique()));folds=[]
    for i,group in enumerate(groups,1):
        held=roster[roster.game_id.isin(group)]; fit=roster[~roster.game_id.isin(group)]
        keys=raw[raw.game_id.isin(group)]
        folds.append(dict(fold=i,fit_games=sorted(set(universe)-set(group)),held_games=sorted(group),
            fit_plays=len(fit),held_plays=len(held),held_rows=len(keys),held_keys_sha256=key_hash(keys),
            fit_keys_sha256=digest(play_keys(fit)),held_play_keys_sha256=digest(play_keys(held))))
    value=dict(schema='all18-game-folds-v1',cache_sha256=CACHE_SHA,plays=14103,games=272,rows=561607,
               population_sha256=digest(play_keys(roster)),folds=folds)
    put(HERE/'game_folds.json',value)
    return value


def load_view(fold=0,smoke=False):
    manifest,roster,cache=load_parent(); assignment=read(HERE/'game_folds.json')
    require(assignment['population_sha256']==digest(play_keys(roster)),'Changed population')
    require(fold in range(4),'Unknown fold')
    held_games=[] if fold==0 else assignment['folds'][fold-1]['held_games']
    fit=roster[~roster.game_id.isin(held_games)].reset_index(drop=True)
    held=roster[roster.game_id.isin(held_games)].reset_index(drop=True)
    if smoke:
        # Use genuine excluded games even when the production mode is full-data.
        if fold==0:
            held=roster[roster.game_id.isin(assignment['folds'][0]['held_games'])].head(4).reset_index(drop=True)
            fit=roster[~roster.game_id.isin(held.game_id)].reset_index(drop=True)
        fit=fit.head(128).reset_index(drop=True);held=held.head(4).reset_index(drop=True)
    data=cache['data']; del cache
    spec=importlib.util.spec_from_file_location('final_fitting_normalization',norm.__file__)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);module.split_keys=split_keys
    ref,cfg=_load_reference(SOURCE)
    name=f'fold_{fold}'+('_smoke' if smoke else '')
    path=RUN/'normalization'/f'{name}.json'
    view=dict(training=fit,validation=held,data={k:data[k] for k in fit.game_play_id},
              source_configuration=manifest['source_configuration'],source_sha256=manifest['source_sha256'])
    if path.exists():
        contract=module.load_contract(path,CACHE_SHA);module.verify_cache_binding(contract,view)
    else:
        print(f'Fitting normalization on {len(fit)} plays, {fit.game_id.nunique()} games',flush=True)
        contract=module.fit_contract(view,ref,cfg,CACHE_SHA,
              progress=lambda n,total:print(f'normalization {n}/{total}',flush=True))
        contract=module.seal(dict(contract,assignment_sha256=digest(assignment),fitter_sha256=sha(norm.__file__),
             membership_rule='all retained weeks 1-18 for final; strictly game-excluded fitting for folds'))
        put(path,contract)
    require(contract['assignment_sha256']==digest(assignment) and contract['fitter_sha256']==sha(norm.__file__),'Normalization provenance differs')
    return manifest,fit,held,data,contract,module.apply_normalization(ref,contract),cfg


def forecast_view(identity):
    """Read membership/normalization metadata without opening any future table/cache."""
    require(sha(CACHE/'manifest.json')==MANIFEST_SHA,'Changed parent manifest')
    manifest=read(CACHE/'manifest.json');split=read(CACHE/'split.json')
    roster=pd.concat([pd.DataFrame(split[k]) for k in ('training','validation')],ignore_index=True)
    roster=roster.astype({'game_id':'int64','play_id':'int64','week':'int64'})
    assignment=read(HERE/'game_folds.json')
    require(digest(play_keys(roster))==assignment['population_sha256'],'Changed all-week population')
    held=roster[roster.game_id.isin(identity['held_games'])].reset_index(drop=True)
    if identity['smoke']:held=held.head(4).reset_index(drop=True)
    require(digest(play_keys(held))==identity['held_play_keys_sha256'],'Raw forecast membership differs')
    require(set(identity['fit_games']).isdisjoint(identity['held_games']),'Held games used in fitting')
    return manifest,held


if __name__=='__main__':
    print(json.dumps(freeze_folds(),indent=2))
