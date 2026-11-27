"""Check the sealed means, marginal and joint energy scores, coupling, and game intervals."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist

ROOT=Path(__file__).resolve().parents[2]
KEYS=['game_id','play_id','nfl_id','frame_id']
ARMS=('mean_mse','player_energy','joint_energy')


def energy(samples,weights,outcome):
    paths=samples.reshape(len(weights),-1)
    fit=np.dot(weights,np.linalg.norm(paths-outcome.ravel(),axis=1))
    cross=np.triu_indices(len(weights),1)
    separation=np.dot(weights[cross[0]]*weights[cross[1]],pdist(paths))
    return (fit-separation)/np.sqrt(paths.shape[1])


def recoupled_energy(paths,prob,target):
    # Form the actual support points in the enlarged joint law and measure their distances directly.
    players=paths.shape[1];shift=np.arange(players)/players
    cdf=np.r_[0.,np.cumsum(prob)[:-1]]
    bounds=np.unique(np.r_[0.,1.,np.remainder(cdf[:,None]-shift,1.).ravel()]);mass=np.diff(bounds)
    mid=(bounds[1:]+bounds[:-1])/2;indices=np.sum(np.remainder(mid[:,None]+shift,1.)[:,:,None]>=cdf[1:],axis=-1)
    joint=paths[indices,np.arange(players)]
    for p in range(players):np.testing.assert_allclose(np.bincount(indices[:,p],mass,minlength=4),prob,rtol=0,atol=1e-13)
    return energy(joint,mass,target)


def run(directory):
    release=directory/'release';evaluation=directory/'evaluation';r=json.loads((evaluation/'result.json').read_bytes())
    means=pd.read_parquet(release/'forecasts.parquet');probabilities=pd.read_parquet(release/'probabilities.parquet').set_index(KEYS[:2]);scenes=pd.read_parquet(evaluation/'scene_metrics.parquet').set_index(KEYS[:2])
    truth=pd.concat([pd.read_csv(ROOT/f'data/raw/train/output_2023_w{w}.csv',usecols=KEYS+['x','y'],float_precision='round_trip') for w in (17,18)]).sort_values(KEYS,ignore_index=True)
    assert len(means)==62758 and means[KEYS].equals(truth[KEYS]);actual=truth[['x','y']].to_numpy();native=means[['native_x','native_y']].to_numpy()
    games=pd.read_csv(evaluation/'games.csv');counts=truth.groupby('game_id').size();np.testing.assert_array_equal(counts.index,games.game_id);np.testing.assert_array_equal(counts,games.rows)
    sel=np.random.default_rng(0).choice(len(games),size=(2000,len(games)));boots={}
    for name in ('native',)+ARMS:
        sq=(means[[name+'_x',name+'_y']].to_numpy()-actual)**2
        np.testing.assert_allclose(np.sqrt(sq.mean()),r['scores']['all']['rmse_yards'][name],rtol=1e-15)
        sums=pd.Series(sq.sum(1)).groupby(truth.game_id).sum().to_numpy();np.testing.assert_allclose(sums,games[name+'_sse'],rtol=1e-15)
        boots[name]=np.sqrt(sums[sel].sum(1)/(2*counts.to_numpy()[sel].sum(1)))
    for name,iv in r['paired_point_gains'].items():
        a,b=name.split('_vs_');np.testing.assert_allclose(np.percentile(boots[b]-boots[a],[2.5,97.5]),[iv['ci95_low_yards'],iv['ci95_high_yards']],rtol=0,atol=1e-15)
    maximum=0.;minimum_separation={a:np.inf for a in ARMS};n=0
    with np.load(release/'offsets.npz') as file:offsets={a:file[a].astype(float) for a in ARMS}
    ep=means.groupby(KEYS[:2],sort=True).indices
    for key,ix in ep.items():
        h=int(means.frame_id.to_numpy()[ix].max());p=len(ix)//h;target=actual[ix].reshape(p,h,2);metrics=scenes.loc[key]
        for arm in ARMS:
            weights=probabilities.loc[key,[f'{arm}_{k}' for k in range(4)]].to_numpy();paths=(native[ix,None]+offsets[arm][ix]).reshape(p,h,4,2).transpose(2,0,1,3)
            point=np.tensordot(weights,paths,axes=(0,0)).reshape(-1,2);np.testing.assert_allclose(point,means.loc[ix,[arm+'_x',arm+'_y']],rtol=0,atol=1e-12)
            joint=energy(paths,weights,target);player=np.mean([energy(paths[:,j],weights,target[j]) for j in range(p)])
            mixed=recoupled_energy(paths,weights,target) if p>1 else joint
            distance=pdist(paths.reshape(4,-1))/np.sqrt(2*h*p);minimum_separation[arm]=min(minimum_separation[arm],float(distance.min()))
            maximum=max(maximum,abs(joint-metrics[arm+'_joint']),abs(player-metrics[arm+'_player']),abs(mixed-metrics[arm+'_recoupled']));n+=1
    assert maximum<1e-12 and min(minimum_separation.values())>0
    print(json.dumps(dict(raw_rows=len(truth),games=len(games),scene_arm_checks=n,paired_point_intervals=6,
          max_abs_energy_disagreement_yards=maximum,minimum_pairwise_scene_distance_yards=minimum_separation)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,default=ROOT/'runtime/joint_energy_decoder');run(p.parse_args().run)
