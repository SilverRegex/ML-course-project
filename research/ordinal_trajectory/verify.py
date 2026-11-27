"""Independent readback of the two saved ordinal laws on original weekly output keys."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from ordinal import HERE, ROOT, OUT, save_json, sha

KEYS = ['game_id', 'play_id', 'nfl_id', 'frame_id']


def main():
    result = json.loads((HERE/'result.json').read_text())
    for name, digest in result['source_sha256'].items():
        assert sha(ROOT/name) == digest, name
    for filename, field in [('predictions.parquet', 'predictions_sha256'), ('probabilities.npz', 'probabilities_sha256')]:
        assert sha(OUT/filename) == result[field]
    forecasts = pd.read_parquet(OUT/'predictions.parquet')
    assert forecasts[KEYS].equals(forecasts.sort_values(KEYS).reset_index(drop=True)[KEYS])
    chunks = []
    for week in [17, 18]:
        path = ROOT/f'data/raw/train/output_2023_w{week}.csv'
        assert sha(path) == result['dev_raw_output_sha256'][path.name]
        chunks.append(pd.read_csv(path, usecols=KEYS+['x','y']).assign(week=week))
    table = forecasts.merge(pd.concat(chunks), on=KEYS+['week'], how='outer', validate='one_to_one', indicator=True).sort_values(KEYS)
    assert len(table) == 62758 and table['_merge'].eq('both').all()
    truth = table[['x', 'y']].to_numpy()
    base = table[['champion_x', 'champion_y']].to_numpy()
    sign = table.canonical_sign.to_numpy()[:,None]
    residual = (truth-base)*sign
    ids = table.game_id.to_numpy()
    game, idx = np.unique(ids, return_inverse=True)
    draws = np.random.default_rng(0).integers(0,len(game),size=(2000,len(game)))
    counts = np.bincount(idx)
    sufficient = {}
    probability_scores = {}
    max_difference = {}
    with np.load(OUT/'probabilities.npz') as z:
        for name in ('champion','brier','mse'):
            xy = table[[f'{name}_x',f'{name}_y']].to_numpy()
            if name != 'champion':
                rec=json.loads((HERE/f'{name}_fit.json').read_text()); assert sha(OUT/f'{name}.pt')==rec['states_sha256']
                g=rec['grid']; atoms=np.asarray(g['atoms'],dtype='float32').astype('float64'); cuts=np.asarray(g['cuts'],dtype='float32')
                p=z[name].astype('float64'); assert p.shape==(62758,2,34) and np.isfinite(p).all()
                mass = -np.diff(np.concatenate([np.ones_like(p[:,:,:1]),p,np.zeros_like(p[:,:,:1])],axis=-1),axis=-1)
                assert np.min(mass)>=0. and np.max(np.abs(mass.sum(-1)-1))<1e-12
                max_difference[name]=float(np.max(np.abs(base+(mass@atoms)*sign-xy))); assert max_difference[name]<4e-6
                event=residual[:,:,None]>cuts
                # Independent CRPS identity E|X-y|-0.5 E|X-X'| on the encoded observable y.
                a=np.array(g['atoms']); obs=a[event.sum(-1)]; first=np.sum(mass*np.abs(a-obs[:,:,None]),axis=-1)
                half_pair=np.sum(p*(1-p)*np.diff(a),axis=-1)
                row_loss=((first-half_pair)/(a[-1]-a[0])).mean(1)
                np.testing.assert_allclose(row_loss.mean(),result['dev_normalized_ranked_probability_score'][name],rtol=0,atol=1e-12)
                probability_scores[name]=np.bincount(idx,weights=row_loss)
            sq=((xy-truth)**2).sum(1); sufficient[name]=np.bincount(idx,weights=sq)
            np.testing.assert_allclose(np.sqrt(sq.mean()/2),result['scores_yards']['all'][name],atol=1e-13,rtol=0)
    for key,record in result['paired_game_intervals'].items():
        a,b=key.split('_vs_'); aggregate=lambda n: np.sqrt(sufficient[n][draws].sum(1)/(2*counts[draws].sum(1)))
        np.testing.assert_allclose(np.quantile(aggregate(b)-aggregate(a),[.025,.975]),[record['ci95_low_yards'],record['ci95_high_yards']],rtol=0,atol=1e-12)
    delta=probability_scores['mse']-probability_scores['brier']
    save_json(HERE/'verification.json',dict(keys=len(table),games=len(game),game_intervals_replayed=3,
        max_bin_mass_forecast_difference_yards=max_difference,ranked_score_identity_verified=True,
        descriptive_probability_score_gain=float(delta.sum()/counts.sum()),
        descriptive_probability_score_gain_ci95=np.quantile(delta[draws].sum(1)/counts[draws].sum(1),[.025,.975]).tolist(),
        verifier_sha256=sha(Path(__file__)),result_sha256=sha(HERE/'result.json')))
    print((HERE/'verification.json').read_text())


if __name__=='__main__':main()
