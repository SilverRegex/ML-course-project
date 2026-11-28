"""Independently reconstruct the registered candidate means and bootstrap game errors."""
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


def check(ok, message):
    if not ok:
        raise ValueError(message)


def verify(folder):
    study = folder.name
    if study not in ('landmark_dropout', 'temporal_error_sharing'):
        raise ValueError('Unknown registered campaign')
    report = json.loads((folder/'fixed_final/result.json').read_bytes())
    pieces = []
    for week in (17, 18):
        def weekly(kind, cols):
            path = ROOT/f'data/raw/train/{kind}_2023_w{week}.csv'
            check(digest(path) == report['raw'][str(path.relative_to(ROOT))], 'Changed source data')
            return pd.read_csv(path, usecols=cols, float_precision='round_trip')
        actual = weekly('output', KEY + ['x', 'y'])
        obs = weekly('input', KEY[:3] + ['player_role', 'player_to_predict'])
        roles = obs.loc[obs.player_to_predict, KEY[:3] + ['player_role']].drop_duplicates()
        pieces.append(actual.merge(roles, on=KEY[:3], how='left', validate='many_to_one').assign(week=week))
    y = pd.concat(pieces).set_index(KEY, verify_integrity=True).sort_index()
    check(len(y) == 62758 and not y.isna().any().any() and y.index.droplevel(KEY[2:]).nunique() == 1559, 'Missing targets')
    def read_points(path, expected, name):
        check(digest(path) == expected, 'Forecast checksum changed: '+str(path))
        f = pd.read_parquet(path).set_index(KEY, verify_integrity=True).sort_index()
        check(f.index.equals(y.index) and np.array_equal(f.week, y.week), 'Different forecast keys')
        return f[[name+'_x', name+'_y']].to_numpy()
    old = ROOT/'runtime/objective_transport/forecasts.parquet'
    old_sha = 'a295a3b87514472cefb42855a58a21281d817b34a15865930f0cc1bf23731f60'
    integrated = read_points(old, old_sha, 'integrated')
    gaussian = read_points(old, old_sha, 'gaussian')
    seeds = [read_points(folder/f'seed_{i}/points.parquet', b['report']['prediction_sha256'], 'pred')
             for i,b in enumerate(report['bindings'])]
    mean = np.mean(seeds, axis=0, dtype=np.float64)
    blend = (mean+integrated)/2 if study=='landmark_dropout' else (seeds[0]+seeds[1]+gaussian)/3
    expected = dict(seed_0=seeds[0], seed_1=seeds[1], pair=mean, registered_blend=blend, operating=(gaussian+integrated)/2)
    t = y[['x','y']].to_numpy(); frame = y.index.get_level_values('frame_id'); ids = y.index.get_level_values('game_id')
    e = pd.DataFrame({n:((p-t)**2).sum(1) for n,p in expected.items()}); gfile=folder/'fixed_final/games.csv'
    check(digest(gfile)==report['games'], 'Changed published game totals'); archive = pd.read_csv(gfile,float_precision='round_trip')
    max_delta = 0.; intervals = 0
    for scope, mask in {'all':np.ones(len(y),bool),'week17':y.week==17,'week18':y.week==18,
                        'late_defenders':(frame>10)&y.player_role.eq('Defensive Coverage')}.items():
        m=np.asarray(mask);g=e.loc[m].assign(rows=1).groupby(ids[m]).sum(); summary=report['scores'][scope]
        check(len(g)==(16 if scope.startswith('week') else 32) and g.rows.sum()==summary['rows'], 'Wrong population')
        np.testing.assert_allclose(g,archive.loc[archive.scope==scope].set_index('game_id').loc[g.index,g.columns],rtol=1e-12,atol=1e-9)
        scores=np.sqrt(g[list(expected)].sum()/(2*g.rows.sum()))
        max_delta=max(max_delta,*(abs(scores[n]-summary['rmse'][n]) for n in expected))
        draws=np.random.default_rng(0).choice(len(g),(2000,len(g)),replace=True); denominator=2*g.rows.to_numpy()[draws].sum(1)
        rmse=lambda n:np.sqrt(g[n].to_numpy()[draws].sum(1)/denominator)
        for n,pair in summary['versus_operating'].items():
            ci=np.percentile(rmse('operating')-rmse(n),[2.5,97.5]);max_delta=max(max_delta,abs(ci[0]-pair['ci95_low_yards']),abs(ci[1]-pair['ci95_high_yards']))
            check(int((g[n]<g.operating).sum())==pair['wins'],'Different game win count');intervals+=1
    check(max_delta<1e-11,'Independent score differs')
    return dict(campaign=study,rows=len(y),games=ids.nunique(),plays=y.index.droplevel(KEY[2:]).nunique(),intervals=intervals,
                max_score_delta_yards=float(max_delta),result_sha256=digest(folder/'fixed_final/result.json'))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('folder',type=Path)
    print(json.dumps(verify(parser.parse_args().folder),indent=2))
