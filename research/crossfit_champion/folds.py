"""Content-bound, row-balanced game folds of the original weeks 1–16 training split."""
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
CACHE = ROOT / 'data/cache/leading_reference'
RAW = ROOT / 'data/raw/train'
KEYS = ['game_id', 'play_id', 'nfl_id', 'frame_id']
COLUMNS = KEYS + ['week', 'fold', 'pred_x', 'pred_y']
CACHE_HASH = '755699f90f1b62e38429cbd6e354b739fcdd47ce311af89062318cfce372b5dd'
MANIFEST_HASH = 'cd12c663f1a9205544bf151e216eb9c0fd4829ac033c6c1fcf2d9ddb7e4c1d45'
TRAIN_KEYS = '9985321acc6f827dd6f5f2470b90d9aa2ae3a7c51b7b94fec58a4f2273dae581'
SEED = 20261128


def hash_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def file_hash(path):
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def play_keys(frame):
    keys = sorted((int(g), int(p), str(k), int(w)) for g,p,k,w in
                  frame[['game_id','play_id','game_play_id','week']].itertuples(index=False, name=None))
    if (not keys or any(k != f'{g}_{p}' or min(g,p,w) <= 0 or w > 16 for g,p,k,w in keys)
            or len({k for _,_,k,_ in keys}) != len(keys)):
        raise ValueError('Expected unique retained play identities from weeks 1 through 16')
    return keys


def split_keys(view):
    train, hold = (play_keys(view[k]) for k in ('training','validation'))
    if {k[0] for k in train} & {k[0] for k in hold}:
        raise ValueError('A game occurs in both fitting and held-out data')
    return train, hold


def inputs(cache_dir=CACHE):
    manifest = (cache_dir/'manifest.json').read_bytes()
    if hashlib.sha256(manifest).hexdigest() != MANIFEST_HASH:
        raise ValueError('Unexpected parent cache manifest')
    manifest = json.loads(manifest)
    train = pd.DataFrame(json.loads((cache_dir/'split.json').read_bytes())['training'])
    if hash_json(play_keys(train)) != TRAIN_KEYS or manifest['cache_sha256'] != CACHE_HASH:
        raise ValueError('Unexpected original training population')
    return manifest, train


def raw_rows(train, manifest, raw_dir, coordinates=False):
    """Select retained play IDs before returning keys, or original raw yard labels at scoring."""
    parts = []
    for week, plays in train.groupby('week', sort=True):
        if not 1 <= week <= 16:
            raise ValueError('Unexpected week')
        filename = f'output_2023_w{week:02}.csv'
        entry, = [r for r in manifest['dataset_files'] if r['path'] == 'data/raw/train/'+filename]
        data = (raw_dir/filename).read_bytes()
        if len(data) != entry['bytes'] or hashlib.sha256(data).hexdigest() != entry['sha256']:
            raise ValueError(f'Raw data checksum mismatch: {filename}')
        cols = KEYS + (['x','y'] if coordinates else [])
        frame = pd.read_csv(io.BytesIO(data), usecols=cols, dtype={k:'int64' for k in KEYS})
        selected = plays[KEYS[:2]].astype('int64')
        frame = frame.merge(selected, on=KEYS[:2], how='inner', validate='many_to_one')
        if len(frame[KEYS[:2]].drop_duplicates()) != len(selected):
            raise ValueError('Missing retained plays in raw weekly keys')
        parts.append(frame.assign(week=int(week)))
    frame = pd.concat(parts, ignore_index=True).sort_values(KEYS).reset_index(drop=True)
    if frame.duplicated(KEYS).any() or (frame[KEYS] <= 0).any().any():
        raise ValueError('Invalid or duplicate original forecast keys')
    return frame


def key_hash(frame):
    return hashlib.sha256(frame.sort_values(KEYS)[KEYS].to_numpy(dtype='<i8').tobytes(order='C')).hexdigest()


def assign(games):
    """Per-week quotas differ by at most one. Allocate largest games to lightest eligible fold."""
    load = [0,0,0]
    offset = 0
    groups = [[],[],[]]
    for week, group in games.groupby('week', sort=True):
        n = len(group)
        quota = [n//3 + int((i-offset)%3 < n%3) for i in range(3)]
        offset = (offset+n)%3
        ordered = sorted(group.itertuples(index=False), key=lambda r: (-r.rows, hash_json([SEED,int(r.game_id)])))
        for r in ordered:
            selected = min((i for i in range(3) if quota[i]), key=lambda i: (load[i],i))
            quota[selected] -= 1
            load[selected] += r.rows
            groups[selected].append(dict(game_id=int(r.game_id), week=int(week), rows=int(r.rows), plays=int(r.plays)))
    return [sorted(g, key=lambda r:r['game_id']) for g in groups]


def build_manifest(cache_dir=CACHE, raw_dir=RAW):
    manifest, train = inputs(cache_dir)
    keys = raw_rows(train, manifest, raw_dir)
    games = keys.groupby(['week','game_id']).agg(rows=('frame_id','size'), plays=('play_id','nunique')).reset_index()
    if (len(keys),len(train),len(games),games.game_id.nunique()) != (498849,12544,240,240):
        raise ValueError('Unexpected retained cohort')
    groups = assign(games)
    folds = []
    for i,group in enumerate(groups,1):
        held = [r['game_id'] for r in group]
        train_games = sorted(set(int(g) for g in games.game_id)-set(held))
        test_keys = keys.loc[keys.game_id.isin(held)]
        if len(held) != 80 or len(train_games) != 160:
            raise ValueError('Unexpected fold game counts')
        folds.append(dict(fold=i, held_out=group, held_out_games=held, training_games=train_games,
                          held_out_rows=len(test_keys), held_out_keys_sha256=key_hash(test_keys),
                          held_out_plays=sum(r['plays'] for r in group)))
    return dict(schema='champion-crossfit-v1', seed=SEED, cache_sha256=CACHE_HASH,
                parent_manifest_sha256=MANIFEST_HASH, cohort_play_keys_sha256=TRAIN_KEYS,
                cohort_forecast_keys_sha256=key_hash(keys), total_rows=len(keys), total_games=240,
                total_plays=len(train), folds=folds)


def verify_frame(frame, expected, fold):
    if list(frame) != COLUMNS or any(frame[k].dtype != np.dtype('int64') for k in KEYS+['fold','week']):
        raise ValueError('Unexpected prediction columns or key dtypes')
    if (not (frame.fold == fold).all() or frame.duplicated(KEYS).any() or
            not np.isfinite(frame[['pred_x','pred_y']].to_numpy(dtype=np.float64)).all() or
            not frame.sort_values(KEYS)[KEYS+['week']].reset_index(drop=True).equals(expected[KEYS+['week']])):
        raise ValueError('Fold predictions differ from the exact original keys or contain nonfinite values')
