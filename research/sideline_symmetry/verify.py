"""Independently reconstruct pooled errors and paired intervals from weekly CSV labels."""
from hashlib import file_digest
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FILES = ROOT / 'runtime/sideline_symmetry/fixed'
KEY = ['game_id', 'play_id', 'nfl_id', 'frame_id']


def run():
    result = json.loads((FILES/'result.json').read_bytes())
    with (FILES/'forecasts.parquet').open('rb') as f:
        assert file_digest(f, 'sha256').hexdigest() == result['forecast_seal']['sha256']
    preds = pd.read_parquet(FILES/'forecasts.parquet').set_index(KEY, verify_integrity=True)
    raw = pd.concat([pd.read_csv(ROOT/f'data/raw/train/output_2023_w{w}.csv') for w in (17,18)]).set_index(KEY,verify_integrity=True)
    assert raw.index.sort_values().equals(preds.index.sort_values()) and len(preds)==62758
    truth = raw.loc[preds.index, ['x','y']].to_numpy()
    agg = pd.DataFrame(index=preds.index); agg['denom'] = 2
    for model in ('champion', 'corridor'):
        x = preds[[model+'_native_x',model+'_native_y']].to_numpy()
        z = preds[[model+'_reflected_x',model+'_reflected_y']].to_numpy()
        for view, coords in [('native',x),('reflected',z),('mean',(x+z)*.5)]:
            name = model+'_'+view; err = ((coords-truth)**2).sum(1); agg[name] = err
            flags = {'all':np.ones(len(err),bool), 'week17':preds.week==17, 'week18':preds.week==18,
                     'late_defender':(preds.player_role=='Defensive Coverage') & (preds.index.get_level_values('frame_id')>=11)}
            for group, mask in flags.items():
                score = math.sqrt(math.fsum(err[mask])/(2*sum(mask)))
                assert abs(result['scores'][name][group]-score)<1e-12
    by_game = agg.groupby(level='game_id').sum()
    assert len(by_game)==32
    rng = np.random.default_rng(0); indexed = rng.choice(by_game.index, size=(2000,32), replace=True)
    totals = by_game.loc[indexed.ravel()].to_numpy().reshape(2000,32,-1).sum(axis=1)
    for contrast, reported in result['paired'].items():
        candidate, ref = contrast.split('_vs_'); col = by_game.columns.get_loc
        gains = np.sqrt(totals[:,col(ref)]/totals[:,col('denom')])-np.sqrt(totals[:,col(candidate)]/totals[:,col('denom')])
        np.testing.assert_allclose(np.percentile(gains,[2.5,97.5]),reported['ci95'],atol=1e-12,rtol=0)
        assert reported['wins'] == (by_game[ref]>by_game[candidate]).sum()
    print('Verified 62,758 raw keys, 24 slice scores and four paired whole-game intervals.')


if __name__=='__main__': run()
