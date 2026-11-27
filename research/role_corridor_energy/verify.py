"""Independently remeasure the marginal forecast energies, raw RMSEs and intervals."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist

ROOT=Path(__file__).resolve().parents[2]
KEYS=['game_id','play_id','nfl_id','frame_id']
NAMES=('native','mean_mse','player_energy')


def check(run):
    release=run/'release';evaluation=run/'evaluation';r=json.loads((evaluation/'result.json').read_bytes());f=pd.read_parquet(release/'means.parquet')
    assert hashlib.sha256((release/'means.parquet').read_bytes()).hexdigest()==r['seal']['hashes']['means.parquet']
    raw=pd.concat([pd.read_csv(ROOT/f'data/raw/train/output_2023_w{w}.csv',usecols=KEYS+['x','y'],float_precision='round_trip') for w in (17,18)]).sort_values(KEYS,ignore_index=True)
    assert raw[KEYS].equals(f[KEYS]) and len(raw)==62758
    y=raw[['x','y']].to_numpy();sums=pd.read_csv(evaluation/'point_games.csv');d=f.player_role.eq('Defensive Coverage');late=f.frame_id.gt(10);long=f.horizon.ge(15)
    subsets=dict(all=np.ones(len(f),bool),week17=f.week==17,week18=f.week==18,defenders=d,receivers=~d,late_defenders=d&late,long_request_defenders=d&long,late_long_request_defenders=d&late&long)
    for label,m in subsets.items():
        g=sums[sums.subset==label];draws=np.random.default_rng(0).choice(len(g),size=(2000,len(g)));boots={}
        for n in NAMES:
            sq=(f[[n+'_x',n+'_y']].to_numpy()[m]-y[m])**2;ss=pd.Series(sq.sum(1)).groupby(f.game_id[m].to_numpy()).sum().to_numpy()
            np.testing.assert_allclose(ss,g[n+'_sse'],rtol=1e-15);np.testing.assert_allclose(np.sqrt(sq.mean()),r['scores'][label]['rmse_yards'][n],atol=1e-15,rtol=0)
            boots[n]=np.sqrt(ss[draws].sum(1)/(2*g.rows.to_numpy()[draws].sum(1)))
        for name,v in r['paired_point_gains'][label].items():
            a,b=name.split('_vs_');np.testing.assert_allclose(np.percentile(boots[b]-boots[a],[2.5,97.5]),[v['ci95_low_yards'],v['ci95_high_yards']],atol=1e-15,rtol=0)
    probs=pd.read_parquet(release/'probabilities.parquet').set_index(KEYS[:2]);native=f[['native_x','native_y']].to_numpy();true=y-native
    with np.load(release/'offsets.npz') as src: offsets={a:src[a].astype(float) for a in NAMES[1:]}
    energy_rows=[];keys=f.groupby(KEYS[:3],sort=False).indices
    for (game,play,_),ix in keys.items():
        h=len(ix);row=dict(game_id=game,rows=h,native=float(np.linalg.norm(true[ix])/np.sqrt(2*h))*h)
        for arm in NAMES[1:]:
            weights=probs.loc[(game,play),[f'{arm}_{k}' for k in range(4)]].to_numpy();paths=offsets[arm][ix].transpose(1,0,2).reshape(4,-1)
            upper=np.triu_indices(4,1);pair=weights[upper[0]]*weights[upper[1]]
            row[arm]=h*(weights@np.linalg.norm(paths-true[ix].ravel(),axis=1)-pair@pdist(paths))/np.sqrt(2*h)
        energy_rows.append(row)
    g=pd.DataFrame(energy_rows).groupby('game_id').sum();reported=pd.read_csv(evaluation/'energy_games.csv').set_index('game_id');g=g[reported.columns]
    np.testing.assert_allclose(g,reported,rtol=1e-13);sel=np.random.default_rng(0).choice(len(g),(2000,len(g)));den=g.rows.to_numpy()[sel].sum(1)
    for key,v in r['paired_energy_gains'].items():
        a,b=key.split('_vs_');vec=(g[b]-g[a]).to_numpy();np.testing.assert_allclose(np.percentile(vec[sel].sum(1)/den,[2.5,97.5]),v['ci95_yards'],atol=1e-15,rtol=0)
    print(json.dumps(dict(raw_keys=len(raw),games=len(g),tracks=len(keys),subsets=len(subsets),paired_point_intervals=sum(map(len,r['paired_point_gains'].values())),
                          paired_marginal_energy_intervals=len(r['paired_energy_gains']),forecasts_sha256=r['seal']['hashes']['means.parquet'])))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,default=ROOT/'runtime/role_corridor_energy');check(p.parse_args().run)
