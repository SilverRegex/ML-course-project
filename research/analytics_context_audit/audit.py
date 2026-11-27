"""Compare public Git file identities with accepted local Prediction training CSVs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNTIME = ROOT / 'runtime/analytics_context_audit'
TREE_SHA256 = '3910409ad5e6884e7f1ed90b4c8350c697d8fd52fcc2acf7c5a62a38db65e3be'
SPLIT_SHA256 = 'c0c979e0572556c80ade0f72bff93551b122d3b1900e326a132ab0989d6ea48a'
MANIFEST_SHA256 = 'cd12c663f1a9205544bf151e216eb9c0fd4829ac033c6c1fcf2d9ddb7e4c1d45'
WEEK = range(1,17)
PLAY = ['game_id','play_id']
PLAYER = PLAY + ['nfl_id']
KEY = PLAYER + ['frame_id']


def check(v, msg):
    if not v:
        raise ValueError(msg)


def read_checked(path, sha):
    data = path.read_bytes()
    check(hashlib.sha256(data).hexdigest() == sha, f'File changed: {path}')
    return json.loads(data)


def file_ids(p):
    n=p.stat().st_size
    git=hashlib.sha1(f'blob {n}\0'.encode()); raw=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):
            git.update(block);raw.update(block)
    return n,git.hexdigest(),raw.hexdigest()


def weeks(tree_path):
    inventory=read_checked(tree_path,TREE_SHA256)
    check(not inventory['truncated'] and inventory['sha']=='a08c29fdceeae973eee0c151f4014cc2e3cd066a','Public snapshot differs')
    tree={n['path']:n for n in inventory['tree'] if n['type']=='blob'}
    manifest=read_checked(ROOT/'data/cache/leading_reference/manifest.json',MANIFEST_SHA256)
    expected={x['path']:x for x in manifest['dataset_files']}
    split=read_checked(ROOT/'data/cache/leading_reference/split.json',SPLIT_SHA256)
    roster=pd.DataFrame(split['training']).astype({'game_id':'int64','play_id':'int64'})
    check(len(roster)==12544 and set(roster.week)==set(WEEK) and roster.game_id.nunique()==240 and
          not roster.duplicated(PLAY).any(), 'Unexpected retained training roster')
    files, counts, roles={}, [], []
    keys_hash=hashlib.sha256()
    schemas={}
    for w,group in roster.groupby('week',sort=True):
        paths={}
        for kind in ['input','output']:
            name=f'{kind}_2023_w{w:02}.csv'
            rel='data/raw/train/'+name
            paths[kind]=ROOT/rel
            ref=tree['data/train/'+name]
            n,blob,raw=file_ids(paths[kind])
            check(n==expected[rel]['bytes'] and raw==expected[rel]['sha256'], f'Local bytes differ from cache: {name}')
            check(n==ref['size'] and blob==ref['sha'], f'Public Git object not equal to local bytes: {name}')
            files[name]=dict(bytes=n,local_sha256=raw,public_and_local_git_blob_sha1=blob)
            header=paths[kind].open('rb').readline().decode().strip().split(',')
            if kind in schemas:
                check(schemas[kind]==header, 'Schema changed between retained weeks')
            schemas[kind]=header
        # Restrict row-level analysis to retained training plays before collecting statistics.
        src=pd.read_csv(paths['input'],usecols=PLAYER+['player_role','player_to_predict','num_frames_output'])
        tracks=src.drop_duplicates().merge(group[PLAY],on=PLAY,validate='many_to_one')
        check(not tracks.duplicated(PLAYER).any() and len(tracks[PLAY].drop_duplicates())==len(group), 'Changed track metadata')
        future=pd.read_csv(paths['output'],usecols=KEY+['x','y']).merge(group[PLAY],on=PLAY,validate='many_to_one')
        check(not future.duplicated(KEY).any() and np.isfinite(future[['x','y']]).all().all(), 'Invalid post-pass rows')
        sizes=future.groupby(PLAYER).frame_id.agg(['min','max','size']).reset_index()
        grid=tracks.merge(sizes,on=PLAYER,how='outer',validate='one_to_one',indicator=True)
        requested=grid.player_to_predict.eq(True)
        check(not grid['_merge'].eq('right_only').any() and np.array_equal(grid['_merge'].eq('both'),requested) and
              grid.loc[requested,'min'].eq(1).all() and grid.loc[requested,'max'].eq(grid.loc[requested,'num_frames_output']).all() and
              grid.loc[requested,'max'].eq(grid.loc[requested,'size']).all(), 'Post-pass keys differ from requested grid')
        grid['future_rows']=grid['size'].fillna(0).astype('int64')
        roles.append(grid.groupby(['player_role','player_to_predict'],as_index=False).agg(tracks=('nfl_id','size'),future_rows=('future_rows','sum')))
        counts.append(dict(week=int(w), games=group.game_id.nunique(),plays=len(group), requested_tracks=int(requested.sum()),
                           unrequested_tracks=int((~requested).sum()), requested_future_rows=len(future), unrequested_future_rows=0))
        keys_hash.update(future[KEY].sort_values(KEY).to_numpy(dtype='<i8').tobytes(order='C'))
    by_role=pd.concat(roles).groupby(['player_role','player_to_predict'],as_index=False).sum()
    totals=pd.DataFrame(counts).drop(columns='week').sum().to_dict()
    return dict(public_tree_sha256=TREE_SHA256, split_sha256=SPLIT_SHA256, cache_manifest_sha256=MANIFEST_SHA256,
                schema=schemas, verified_file_count=len(files), files=files, by_week=counts, by_role=by_role.to_dict('records'),
                totals=totals, retained_future_keys_sha256=keys_hash.hexdigest(),
                key_hash_recipe='Per week ascending, then numeric game_id, play_id, nfl_id, frame_id; contiguous C-order little-endian int64',
                public_supplementary_file={k:tree['data/supplementary_data.csv'][k] for k in ('path','size','sha')})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tree',type=Path,default=RUNTIME/'participant_week_tree.json')
    args=p.parse_args()
    print(json.dumps(weeks(args.tree),indent=2,allow_nan=False))
