"""Independently verify complete raw-key, per-game and paired-interval replay."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / 'runtime/phase_corridor'
KEY = ['game_id','play_id','nfl_id','frame_id']


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    r = json.loads((HERE/'result.json').read_text())
    for name, h in r['source_sha256'].items():
        assert digest(ROOT/name)==h, name
    for arm in ['moving','static']:
        assert digest(OUT/f'{arm}.pt')==r['training'][arm]['state_sha256']
    assert digest(HERE/'games.csv')==r['games_sha256'] and digest(OUT/'predictions.parquet')==r['predictions_sha256']
    raw = pd.concat([pd.read_csv(ROOT/f'data/raw/train/output_2023_w{w}.csv',usecols=KEY+['x','y']).assign(raw_week=w)
                     for w in [17,18]], ignore_index=True)
    forecast = pd.read_parquet(OUT/'predictions.parquet')
    f = raw.merge(forecast,on=KEY,how='outer',validate='one_to_one',indicator=True)
    assert len(f)==62758 and f._merge.eq('both').all() and f.raw_week.equals(f.week)
    standalone = pd.read_parquet(ROOT/'runtime/flight_corridor/predictions.parquet',columns=KEY+['moving_x','moving_y','champion_x','champion_y'])
    f = f.drop(columns='_merge').merge(standalone,on=KEY,how='outer',validate='one_to_one',indicator=True)
    assert f._merge.eq('both').all()
    sums = pd.DataFrame(dict(game_id=f.game_id,week=f.week,rows=1))
    for name in r['scores']['all']['rmse_yards']:
        prefix = {'fixed_huber':'champion','standalone_moving':'moving'}.get(name,name)
        sums[name] = ((f[prefix+'_x']-f.x)**2+(f[prefix+'_y']-f.y)**2)
    games = sums.groupby(['game_id','week']).sum().sort_index()
    stored = pd.read_csv(HERE/'games.csv').set_index(['game_id','week']).sort_index()
    assert games.index.equals(stored.index)
    np.testing.assert_allclose(games,stored[games.columns],atol=1e-11,rtol=1e-13)
    for split in ['all','week17','week18']:
        s = r['scores'][split]
        g = games if split=='all' else games.xs(int(split[-2:]),level='week')
        n = g.rows.to_numpy()
        assert n.sum()==s['rows'] and len(n)==s['games']
        draws = np.random.default_rng(0).integers(0,len(n),(2000,len(n)))
        def rms(name, resample=False):
            a = g[name].to_numpy()
            if resample:
                return np.sqrt(a[draws].sum(1)/(2*n[draws].sum(1)))
            return np.sqrt(a.sum()/(2*n.sum()))
        for name,rmse in s['rmse_yards'].items():
            np.testing.assert_allclose(rms(name),rmse,rtol=0,atol=1e-14)
        for pair,p in s['paired'].items():
            a,b = pair.split('_vs_')
            draws_gain = rms(b,True)-rms(a,True)
            np.testing.assert_allclose(np.quantile(draws_gain,[.025,.975]),[p['ci95_low_yards'],p['ci95_high_yards']],atol=1e-14,rtol=0)
            np.testing.assert_allclose(rms(b)-rms(a),p['improvement_yards'],atol=1e-14,rtol=0)
            assert (g[a]<g[b]).sum()==p['wins'] and (g[a]==g[b]).sum()==p['ties']
    limit = 120_000_000
    prior = sum(p.stat().st_size for folder in [HERE,OUT] for p in folder.rglob('*') if p.is_file() and p!=HERE/'verification.json')
    info = dict(raw_rows=len(f),whole_games=len(games),verified_scores=15,verified_paired_intervals=18,
                verified_per_game_sse=160,retained_bytes_excluding_this_receipt=prior,limit_bytes=limit,
                run_result_sha256=digest(HERE/'result.json'),verify_sha256=digest(Path(__file__)))
    receipt=json.dumps(info,indent=2)+'\n'
    assert prior+len(receipt.encode()) < limit
    (HERE/'verification.json').write_text(receipt)
    print(receipt,end='')


if __name__=='__main__':
    main()
