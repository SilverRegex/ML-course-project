"""Recompute the three paired intervals from saved field coordinates and weekly raw labels."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
KEYS = ['game_id', 'play_id', 'nfl_id', 'frame_id']


def verify(directory):
    result = json.loads((directory / 'result.json').read_bytes())
    path = directory / 'forecasts.parquet'
    if hashlib.sha256(path.read_bytes()).hexdigest() != result['forecast_sha256']:
        raise ValueError('Forecast checksum differs from the result')
    forecast = pd.read_parquet(path).sort_values(KEYS, ignore_index=True)
    raw = pd.concat([pd.read_csv(ROOT / f'data/raw/train/output_2023_w{w}.csv', usecols=KEYS+['x','y'],
                                 float_precision='round_trip') for w in (17,18)]).sort_values(KEYS, ignore_index=True)
    native = pd.read_parquet(ROOT / 'runtime/discovery_slices/champion_temporal_huber/evaluation/final_predictions.parquet').sort_values(KEYS, ignore_index=True)
    if len(raw) != 62758 or raw.duplicated(KEYS).any() or not all(raw[KEYS].equals(f[KEYS]) for f in (forecast,native)):
        raise ValueError('Raw development keys differ')
    truth = raw[['x','y']].to_numpy()
    game = pd.read_csv(directory / 'games.csv')
    counts = raw.groupby('game_id').size()
    np.testing.assert_array_equal(counts.index, game.game_id)
    np.testing.assert_array_equal(counts, game.rows)
    draws = np.random.default_rng(0).choice(len(game),(2000,len(game)))
    denominator = 2 * counts.to_numpy()[draws].sum(1)
    boot = {}
    predictions = {'champion': native[['pred_x','pred_y']].to_numpy(),
                   **{a: forecast[[a+'_x',a+'_y']].to_numpy() for a in ('labels_only','release_teacher')}}
    for arm, xy in predictions.items():
        sq = (xy - truth)**2
        np.testing.assert_allclose(np.sqrt(sq.mean()),result['scores']['all']['rmse_yards'][arm],rtol=1e-15)
        totals = pd.Series(sq.sum(1)).groupby(raw.game_id).sum().to_numpy()
        np.testing.assert_allclose(totals, game[arm+'_sse'],rtol=1e-15)
        boot[arm] = np.sqrt(totals[draws].sum(1) / denominator)
    for key,r in result['paired_game_gains'].items():
        candidate,other = key.split('_vs_')
        ci = np.percentile(boot[other]-boot[candidate],[2.5,97.5])
        np.testing.assert_allclose(ci,[r['ci95_low_yards'],r['ci95_high_yards']],atol=1e-15,rtol=0)
    print(json.dumps(dict(raw_rows=len(raw),games=len(game),verified_paired_intervals=len(result['paired_game_gains']),
                          forecast_sha256=result['forecast_sha256'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation',type=Path,default=ROOT/'runtime/origin_distillation/evaluation')
    verify(parser.parse_args().evaluation)
