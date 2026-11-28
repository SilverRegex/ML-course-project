"""Recompute raw-coordinate scores and paired game intervals from sealed predictions."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
KEY = ['game_id', 'play_id', 'nfl_id', 'frame_id']


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def verify(directory):
    result = read(directory/'fixed_final/result.json'); pieces = []; labels = []; groups = []
    for week in (17, 18):
        for part in (0, 1):
            shard = directory/f'w{week}_{part}'; receipt = read(shard/'seal.json')
            if receipt not in result['seals'] or digest(shard/'points.parquet') != receipt['points']:
                raise ValueError('Unbound prediction shard')
            pieces.append(pd.read_parquet(shard/'points.parquet'))
        for kind, columns in [('output', KEY+['x','y']), ('input', KEY[:3]+['player_to_predict','player_role'])]:
            name = f'data/raw/train/{kind}_2023_w{week}.csv'; path = ROOT/name
            if digest(path) != result['raw'][name]: raise ValueError('Wrong raw coordinates or roster')
            raw = pd.read_csv(path, usecols=columns, float_precision='round_trip')
            if kind == 'output': labels.append(raw.assign(week=week))
            else: groups.append(raw.loc[raw.player_to_predict, KEY[:3]+['player_role']].drop_duplicates())
    f = pd.concat(pieces).set_index(KEY, verify_integrity=True).sort_index()
    y = pd.concat(labels).merge(pd.concat(groups), on=KEY[:3], how='left', validate='many_to_one').set_index(KEY,verify_integrity=True).sort_index()
    if not f.index.equals(y.index) or not np.array_equal(f.week,y.week) or y.player_role.isna().any() or len(y)!=62758: raise ValueError('Inconsistent coverage')
    truth=y[['x','y']].to_numpy(); xy=lambda name:f[[name+'_x',name+'_y']].to_numpy()
    points={name:xy(name) for name in ('native','constant','precision')}
    points.update({'pair_'+name:(xy('integrated')+v)/2 for name,v in list(points.items())});err={k:np.square(v-truth).sum(axis=1) for k,v in points.items()}
    gs_path=directory/'fixed_final/games.csv'; gs=pd.read_csv(gs_path); assert digest(gs_path)==result['games']
    masks=dict(all=np.ones(len(f),bool),week17=y.week==17,week18=y.week==18,receivers=y.player_role=='Targeted Receiver',late_defenders=(y.player_role=='Defensive Coverage')&(y.index.get_level_values('frame_id')>10));stats=[];totals=[];intervals=0
    for scope,mask in masks.items():
        sg=result['scopes'][scope];games,idx,n=np.unique(f.index.get_level_values('game_id')[mask],return_inverse=True,return_counts=True);record=gs[gs.scope==scope].set_index('game').loc[games]
        if n.sum()!=sg['rows'] or not np.array_equal(n,record.rows): raise ValueError('Wrong game coverage')
        sums={k:np.bincount(idx,weights=e[mask]) for k,e in err.items()};draws=np.random.default_rng(0).choice(len(games),(2000,len(games)));den=2*n[draws].sum(1);boot={k:np.sqrt(s[draws].sum(1)/den) for k,s in sums.items()}
        for name,s in sums.items():stats.append(abs(np.sqrt(s.sum()/(2*n.sum()))-sg['rmse'][name]));totals.append(abs(record[name]-s).max())
        for pair,ci in sg['pairs'].items():
            a,b=pair.split('_vs_');stats.extend(abs(np.quantile(boot[b]-boot[a],[.025,.975])-[ci['ci95_low_yards'],ci['ci95_high_yards']]));stats.append(abs(sg['rmse'][b]-sg['rmse'][a]-ci['improvement_yards']));intervals+=1
            if int((sums[a]<sums[b]).sum())!=ci['wins']:raise ValueError('Game wins disagree')
    if max(stats)>=1e-11 or max(totals)>=1e-8 or intervals!=20:raise ValueError('Score receipt disagrees')
    return dict(result_sha256=digest(directory/'fixed_final/result.json'),rows=len(f),games=f.index.get_level_values('game_id').nunique(),plays=len(f.index.droplevel(['nfl_id','frame_id']).unique()),paired_intervals=intervals,max_rmse_or_interval_delta_yards=float(max(stats)),max_game_sse_delta_yards2=float(max(totals)))

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('directory',type=Path);print(json.dumps(verify(ap.parse_args().directory),indent=2))
