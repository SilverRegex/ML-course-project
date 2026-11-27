"""Verify saved raw scores and paired intervals without importing the fit or scorer."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
KEYS=['game_id','play_id','nfl_id','frame_id']


def verify(run):
    r=json.loads((run/'evaluation/result.json').read_bytes());p=run/'release/forecasts.parquet'
    assert hashlib.sha256(p.read_bytes()).hexdigest()==r['release_receipt']['forecasts_sha256']
    f=pd.read_parquet(p).sort_values(KEYS,ignore_index=True)
    raw=pd.concat([pd.read_csv(ROOT/f'data/raw/train/output_2023_w{w}.csv',usecols=KEYS+['x','y'],float_precision='round_trip') for w in (17,18)]).sort_values(KEYS,ignore_index=True)
    assert raw[KEYS].equals(f[KEYS]) and len(raw)==62758 and not raw.duplicated(KEYS).any()
    g=pd.read_csv(run/'evaluation/games.csv');counts=raw.groupby('game_id').size();np.testing.assert_array_equal(counts.index,g.game_id);np.testing.assert_array_equal(counts,g.rows)
    draw=np.random.default_rng(0).choice(len(g),size=(2000,len(g)));den=2*counts.to_numpy()[draw].sum(1);boot={}
    for name,val in r['scores']['all']['rmse_yards'].items():
        errors=(f[[name+'_x',name+'_y']].to_numpy()-raw[['x','y']].to_numpy())**2
        np.testing.assert_allclose(np.sqrt(errors.mean()),val,atol=1e-15,rtol=0)
        totals=pd.Series(errors.sum(1)).groupby(raw.game_id).sum().to_numpy();np.testing.assert_allclose(totals,g[name+'_sse'],rtol=1e-15);boot[name]=np.sqrt(totals[draw].sum(1)/den)
    for name,v in r['paired_game_gains'].items():
        candidate,ref=name.split('_vs_');np.testing.assert_allclose(np.percentile(boot[ref]-boot[candidate],[2.5,97.5]),[v['ci95_low_yards'],v['ci95_high_yards']],atol=1e-15,rtol=0)
    print(json.dumps(dict(rows=len(raw),games=len(g),scores_verified=len(boot),paired_intervals_verified=len(r['paired_game_gains']),forecasts_sha256=r['release_receipt']['forecasts_sha256'])))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',type=Path,default=ROOT/'runtime/bregman_decoder');verify(parser.parse_args().run)
