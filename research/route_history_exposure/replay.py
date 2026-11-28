"""Recompute stratum contrasts from the two independent raw-play serving artifacts."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
KEY = ['game_id', 'play_id', 'nfl_id', 'frame_id']


def replay():
    registered = json.loads((HERE/'fixed/result.json').read_bytes())
    tables = []
    hashes = {}
    for study, digest in [('landmark_control_replay','1bed1258139bd64de151a8f3d1e4c24da2aafc94940462d3cc2ed3d06c74f4c0'),
                          ('route_clock_serving','67786c5bb18a5e7b3c3413ce263e45e5c71d94e96d12d812b02a67997e601502')]:
        path = ROOT/'research'/study/'raw/points.parquet'
        with path.open('rb') as stream:
            if hashlib.file_digest(stream,'sha256').hexdigest()!=digest:
                raise ValueError('Changed single-play forecast: '+study)
        hashes[study] = digest
        tables.append(pd.read_parquet(path).set_index(KEY,verify_integrity=True).sort_index())
    observations, outcomes = [], []
    for week in [17,18]:
        observations.append(pd.read_csv(ROOT/f'data/raw/train/input_2023_w{week}.csv',usecols=KEY[:2]+['frame_id']).drop_duplicates())
        outcomes.append(pd.read_csv(ROOT/f'data/raw/train/output_2023_w{week}.csv',usecols=KEY+['x','y'],float_precision='round_trip'))
    lengths=pd.concat(observations).groupby(KEY[:2]).size().rename('history')
    y=pd.concat(outcomes).join(lengths,on=KEY[:2],validate='many_to_one').set_index(KEY,verify_integrity=True).sort_index()
    if not all(t.index.equals(y.index) for t in tables) or y.history.isna().any():
        raise ValueError('Raw key mismatch')
    truth=y[['x','y']].to_numpy(); gids=y.index.get_level_values('game_id').to_numpy(); games=np.unique(gids)
    select=np.random.default_rng(0).choice(games,size=(2000,len(games)),replace=True)
    mult=np.array([(select==g).sum(axis=1) for g in games]).T
    errors=[]; draws={}; points={}
    cols={'served':('candidate','candidate'),'gaussian_seed0':('seed0','seed0'),
          'gaussian_seed1':('seed1','seed1'),'gaussian_average':('gaussian_pair','seed_mean')}
    for scope,mask in {'all':np.ones(len(y),bool),'short':y.history<=20,'long':y.history>20}.items():
        target=registered['scores'][scope]; history=lengths if scope=='all' else lengths[(lengths<=20) if scope=='short' else (lengths>20)]
        time_support=[]
        for length in history:
            # Last output of seven 3-tap valid convolutions: union of input slots [5,19].
            n=min(length,20); locations=np.linspace(max(0,length-39),length-1,n)[-15:]
            time_support.append(np.floor(locations[0]+1e-10)<length-20)
        if (len(history),int(sum(time_support)),int(np.sum(mask)))!=(target['plays'],target['plays_with_receptive_input_before_last_20'],target['rows']):
            raise ValueError('History support disagrees')
        draws[scope]={};points[scope]={}
        for name,(a,b) in cols.items():
            sq=[]
            for frame,col in zip(tables,[a,b],strict=True):
                prediction=frame[[col+'_x',col+'_y']].to_numpy()
                sq.append(((prediction-truth)**2).sum(axis=1))
            game=pd.DataFrame({'game':gids[mask],'count':2,'old':sq[0][mask],'new':sq[1][mask]}).groupby('game').sum().reindex(games,fill_value=0)
            def score(v):
                return np.sqrt(v[...,1]/v[...,0])-np.sqrt(v[...,2]/v[...,0])
            sample=score(mult@game.to_numpy());point=score(game.to_numpy().sum(0));ci=np.quantile(sample,[.025,.975]);r=target['models'][name]
            errors.extend([abs(point-r['gain']), *abs(ci-r['ci95'])]);draws[scope][name]=sample;points[scope][name]=point
    for name, contrast in registered['long_minus_short_gain'].items():
        ci=np.quantile(draws['long'][name]-draws['short'][name],[.025,.975])
        errors.extend([abs(points['long'][name]-points['short'][name]-contrast['gain_difference']),*abs(ci-contrast['ci95'])])
    error=float(max(errors))
    if not error<1e-7: raise ValueError(f'Export/raw replay discrepancy: {error}')
    return dict(raw_single_play_forecasts=hashes,rows=len(y),games=len(games),paired_intervals=16,
                raw_clock_support_matches=True,max_gain_or_interval_discrepancy_yards=error)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('receipt',type=Path); args=parser.parse_args()
    result=replay()
    with args.receipt.open('x') as f: json.dump(result,f,indent=2); f.write('\n')
    print(result)
