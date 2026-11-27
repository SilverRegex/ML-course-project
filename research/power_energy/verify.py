"""Independent track-level verification using Euclidean distances between flattened paths."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist

from run_fold import HERE, KEY, OLD, RUN, folds, require, sha


def verify(results):
    report=json.loads((results/'result.json').read_bytes());manifest,train=folds.inputs()
    raw=folds.raw_rows(train,manifest,folds.RAW,coordinates=True).set_index(KEY,verify_integrity=True)
    energy=[];points=[];ntracks=0;max_diff=0.;comparisons=0
    for k in (1,2,3):
        folder=RUN/f'fold_{k}/release';f=pd.read_parquet(folder/'points.parquet');old=pd.read_parquet(OLD/f'fold_{k}/release/predictions.parquet')
        require(f[KEY].equals(old[KEY]),'Unmatched control keys');y=raw.loc[pd.MultiIndex.from_frame(f[KEY]),['x','y']].to_numpy()
        base=f[['native_x','native_y']].to_numpy();rows=f[['game_id','fold','player_role','frame_id']].copy();rows['rows']=1
        names=('native','mean_mse','player_energy','power')
        for n in names:
            forecasts=f if n=='power' else old
            rows[n]=np.square(forecasts[[n+'_x',n+'_y']].to_numpy()-y).sum(axis=1)
        defender=rows.player_role.eq('Defensive Coverage')
        for label,mask in dict(all=np.ones(len(f),bool),defenders=defender,receivers=~defender,late_defenders=defender & rows.frame_id.gt(10)).items():
            points.append(rows.loc[mask,['game_id','rows',*names]].groupby('game_id').sum().reset_index().assign(subset=label,fold=k))
        with np.load(folder/'law.npz') as z: atoms=z['offsets'].astype(float);weights={(int(a),int(b)):w for a,b,*w in z['scene']}
        upper=np.triu_indices(4,1);part=[]
        for (game,play,_),idx in f.groupby(KEY[:3],sort=False).indices.items():
            h=len(idx);w=np.array(weights[game,play]);v=atoms[idx].transpose(1,0,2).reshape(4,2*h);truth=(y[idx]-base[idx]).ravel()
            sc=(w@np.linalg.norm(v-truth,axis=1) - (w[upper[0]]*w[upper[1]])@pdist(v))/np.sqrt(2*h)
            part.append((game,h,h*sc));ntracks+=1
        energy.append(pd.DataFrame(part,columns=['game_id','rows','power']).groupby('game_id').sum().reset_index().assign(fold=k))
    points=pd.concat(points);e=pd.concat(energy)
    ref=pd.read_csv(OLD/'energy_games.csv',float_precision='round_trip');e=e.merge(ref,on=['game_id','rows','fold'],validate='one_to_one');require(len(e)==240 and ntracks==40981,'Wrong energy population')
    def compare(g,expected,point):
        nonlocal max_diff,comparisons
        g=g.sort_values('game_id');size=len(g);counts=g.rows.to_numpy();rng=np.random.default_rng(0)
        mult=np.array([np.bincount(a,minlength=size) for a in rng.integers(size,size=(2000,size))]);boot={}
        for n in names:
            vals=g[n].to_numpy();single=vals.sum()/counts.sum();draws=(mult@vals)/(mult@counts)
            if point: single=np.sqrt(single/2);draws=np.sqrt(draws/2)
            max_diff=max(max_diff,abs(single-expected['yards'][n]));boot[n]=draws
        for n in names[:-1]:
            v=expected['pairs']['power_vs_'+n];delta=np.percentile(boot[n]-boot['power'],[2.5,97.5]);max_diff=max(max_diff,float(np.max(np.abs(delta-v['ci95_yards']))));comparisons+=1
            require(v['games_improved']==int((g[n]>g.power).sum()),'Game wins changed')
    for scope,g in points.groupby('subset'): compare(g,report['point'][scope],True)
    compare(e,report['common_marginal_energy'],False)
    for k in (1,2,3):
        compare(points[points.fold.eq(k)&points.subset.eq('all')],report['folds'][str(k)]['point'],True);compare(e[e.fold.eq(k)],report['folds'][str(k)]['energy'],False)
    require(max_diff<1e-12 and comparisons==33,'Score or interval mismatch')
    return dict(tracks=ntracks,rows=int(e.rows.sum()),games=len(e),paired_intervals=comparisons,maximum_discrepancy_yards=max_diff,result_sha256=sha(results/'result.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('results',type=Path);p.add_argument('receipt',type=Path);args=p.parse_args()
    r=verify(args.results)
    with args.receipt.open('x') as stream:stream.write(json.dumps(r,indent=2,allow_nan=False)+'\n')
    print(r)
