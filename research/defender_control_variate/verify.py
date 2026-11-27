"""Independently score the saved coordinates, pairing games through every bootstrap draw."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from train import CONTROL, ROOT, RUNTIME, require, sha


def verify(directory):
    r = json.loads((directory/'result.json').read_bytes())
    f = pd.read_parquet(directory/'forecasts.parquet')
    keys = ['game_id','play_id','nfl_id','frame_id']
    paths = [ROOT/f'data/raw/train/output_2023_w{w}.csv' for w in [17,18]]
    raw = pd.concat([pd.read_csv(p,usecols=keys+['x','y'],float_precision='round_trip') for p in paths]).sort_values(keys,ignore_index=True)
    require(f[keys].equals(raw[keys]) and len(raw)==62758 and raw.game_id.nunique()==32,'Raw request mismatch')
    means = {'adjusted':f[['adjusted_x','adjusted_y']].to_numpy()}
    for n,p in [('champion',ROOT/'runtime/discovery_slices/champion_temporal_huber/evaluation/final_predictions.parquet'),
                ('control',CONTROL/'predictions.parquet')]:
        ref = pd.read_parquet(p).sort_values(keys,ignore_index=True)
        require(raw[keys].equals(ref[keys]),'Comparator request keys differ')
        means[n] = ref[['pred_x','pred_y']].to_numpy()
    if not r['control_forecasts_reused']:
        means['control'] = f[['control_x','control_y']].to_numpy()
    totals = pd.read_csv(directory/'games.csv')
    grouped = raw.groupby('game_id').size()
    np.testing.assert_array_equal(grouped.index,totals.game_id)
    np.testing.assert_array_equal(grouped,totals.rows)
    sel = np.random.default_rng(0).choice(len(totals),size=(2000,len(totals)))
    den = 2*totals.rows.to_numpy()[sel].sum(1)
    sampled = {}
    for n,xy in means.items():
        err = (xy-raw[['x','y']].to_numpy())**2
        np.testing.assert_allclose(np.sqrt(err.mean()),r['scores']['all']['rmse_yards'][n],rtol=1e-15)
        sse = pd.Series(err.sum(1)).groupby(raw.game_id).sum().to_numpy()
        np.testing.assert_allclose(sse,totals[n+'_sse'],rtol=1e-15)
        sampled[n] = np.sqrt(sse[sel].sum(1)/den)
    for k,info in r['paired_game_gains'].items():
        candidate,ref = k.split('_vs_')
        ci = np.quantile(sampled[ref]-sampled[candidate],[.025,.975])
        np.testing.assert_allclose(ci,[info['ci95_low_yards'],info['ci95_high_yards']],atol=1e-15,rtol=0)
    print(json.dumps(dict(rows=len(raw),games=len(grouped),raw_scores_reproduced=len(means),paired_intervals_reproduced=len(r['paired_game_gains']),
                          forecast_sha256=sha(directory/'forecasts.parquet'))))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evaluation',type=Path,default=RUNTIME/'evaluation')
    verify(p.parse_args().evaluation)
