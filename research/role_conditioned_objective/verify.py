"""Recompute point scores and game intervals directly from raw CSVs and sealed predictions."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT/'runtime/role_conditioned_objective'
KEY = ['game_id', 'play_id', 'nfl_id', 'frame_id']


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    r = json.loads((HERE/'result.json').read_bytes())
    path = OUT/'release/predictions.parquet'
    seal = r['sealed_predictions']
    assert digest(path) == seal['predictions_sha256'] and digest(OUT/'fit.json') == seal['fit_sha256']
    assert digest(HERE/'protocol.md') == r['protocol_sha256'] and digest(HERE/'games.csv') == r['games_sha256']
    for name, arm in r['fit']['fits'].items():
        assert digest(OUT/(name+'.pt')) == arm['final_ema_sha256'] and arm['updates'] == 588
        assert all(e['rows'] == e['defender_rows'] + e['receiver_rows'] == 498849 for e in arm['history'])
    raw = pd.concat([pd.read_csv(ROOT/f'data/raw/train/output_2023_w{w}.csv', usecols=KEY+['x','y'], float_precision='round_trip') for w in (17,18)]).sort_values(KEY,ignore_index=True)
    f = pd.read_parquet(path).sort_values(KEY,ignore_index=True)
    assert len(f)==62758 and f[KEY].equals(raw[KEY]) and not f.duplicated(KEY).any()
    d = f.player_role.eq('Defensive Coverage').to_numpy(); late = f.frame_id.gt(10).to_numpy()
    masks = dict(all=np.ones(len(f),bool), defender=d, receiver=~d, late=late, early=~late,
                 late_defender=d&late, late_receiver=(~d)&late, early_defender=d&~late, early_receiver=(~d)&~late)
    maximum = 0.; intervals = 0
    for name, mask in masks.items():
        row = r['scores'][name]; assert mask.sum() == row['rows']
        g, ix = np.unique(f.game_id[mask],return_inverse=True); nums = 2*np.bincount(ix)
        draws = np.random.default_rng(0).integers(len(g),size=(2000,len(g)))
        boot = {}
        for arm, expected in row['rmse_yards'].items():
            err = f.loc[mask,[arm+'_x',arm+'_y']].to_numpy()-raw.loc[mask,['x','y']].to_numpy()
            maximum = max(maximum, abs(float(np.sqrt((err**2).mean()))-expected))
            sse = np.bincount(ix,weights=np.sum(err**2,axis=1)); boot[arm] = np.sqrt(sse[draws].sum(1)/nums[draws].sum(1))
        for k, pair in row['paired'].items():
            a,b=k.split('_over_'); limits=np.quantile(boot[b]-boot[a],[.025,.975]); intervals+=1
            np.testing.assert_allclose(limits,[pair['ci95_low_yards'],pair['ci95_high_yards']],rtol=0,atol=1e-12)
    assert maximum < 1e-12
    owned = sum(p.stat().st_size for folder in (HERE,OUT) for p in folder.rglob('*') if p.is_file() and p!=HERE/'verification.json');assert owned+4096<130_000_000
    record = dict(raw_rows=len(f),games=f.game_id.nunique(),verified_scores=len(masks)*len(boot),verified_intervals=intervals,
                  max_score_difference_yards=maximum,result_sha256=digest(HERE/'result.json'),owned_bytes_excluding_verification=owned)
    (HERE/'verification.json').write_text(json.dumps(record,indent=2)+'\n'); print(json.dumps(record))


if __name__=='__main__': main()
