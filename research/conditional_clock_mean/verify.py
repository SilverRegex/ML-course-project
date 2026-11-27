"""Independently reconstruct held-game clock averages from weights, raw labels and linear interpolation."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
KEY = ['game_id', 'play_id', 'nfl_id', 'frame_id']
ARMS = ('conditional', 'hard', 'unconditional', 'shuffled', 'oracle')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify(run):
    report = json.loads((run/'result.json').read_bytes())
    upstream = json.loads((ROOT/'research/route_timing/training_result.json').read_bytes())
    source = ROOT/'runtime/route_timing/training_rows.parquet'
    assert sha(source) == upstream['rows_sha256'] and sha(run/'training_weights.npz') == report['training_weights_sha256']
    assert sha(run/'training_games.csv') == report['training_games_sha256']
    data = pd.read_parquet(source).sort_values(KEY, ignore_index=True)
    roster = pd.DataFrame(json.loads((ROOT/'data/cache/leading_reference/split.json').read_bytes())['training'])
    parts = []
    for week, plays in roster.groupby('week'):
        path = ROOT/f'data/raw/train/output_2023_w{int(week):02d}.csv'
        parts.append(pd.read_csv(path, usecols=KEY+['x','y']).merge(plays[KEY[:2]].astype('int64'), on=KEY[:2], validate='many_to_one'))
    raw = pd.concat(parts).sort_values(KEY, ignore_index=True)
    np.testing.assert_array_equal(raw[KEY].to_numpy(np.int64), data[KEY].to_numpy(np.int64))
    y = raw[['x','y']].to_numpy(); np.testing.assert_array_equal(y, data[['x','y']])
    base = data[['identity_x','identity_y']].to_numpy(); pred = {a:base.copy() for a in ARMS}
    grid = np.array(upstream['grid_pairs']); membership = {g:f['fold'] for f in upstream['folders'] for g in f['held_games']}
    groups = data.groupby(KEY[:3], sort=False).indices
    with np.load(run/'training_weights.npz') as store:
        keys = store['keys']; choices = {a:store[a] for a in ARMS}
        assert len(keys) == len(set(map(tuple,keys))) == report['tracks']
        np.testing.assert_array_equal(store['held_fold'], [membership[int(k)] for k in keys[:,0]])
        for w in choices.values():
            assert (w>=0).all(); np.testing.assert_allclose(w.sum(1),1,rtol=0,atol=1e-12)
        # Independently interpolate on the polyline using np.interp, not the training code.
        for i, key in enumerate(keys):
            ids=groups[tuple(key)]; h=len(ids); path=base[ids]; frames=np.arange(1,h+1); s=frames[10:]-10; q=(h-10)/2
            new=frames[None,10:]+np.clip(grid[:,0,None]*np.minimum(s,q)+grid[:,1,None]*np.maximum(s-q,0),-3,3)
            pos=np.stack([np.interp(new,frames,path[:,j]) for j in (0,1)],axis=-1)
            start=max(10,h-3); tangent=(path[-1]-path[start-1])/(h-start); tangent/=max(1.,np.linalg.norm(tangent))
            pos+=np.maximum(new-h,0)[...,None]*tangent
            for a in ARMS: pred[a][ids[10:]]=np.einsum('k,ktd->td',choices[a][i],pos)
    pred['identity']=base; gid=data.game_id.to_numpy(); late=data.defender.to_numpy()&(data.frame_id.to_numpy()>10); end=data.frame_id.to_numpy()==data.horizon.to_numpy()
    assert len(raw)==498849 and int((~late).sum())==report['training_fallback_rows']
    for xy in pred.values():np.testing.assert_array_equal(xy[~late],base[~late])
    differences=[]; interval_count=0
    for label, mask in {'all':np.ones(len(y),bool),'endpoints':end,'late_defenders':late,'late_defender_endpoints':late&end}.items():
        orig=report['training_scores'][label]; games,gi=np.unique(gid[mask],return_inverse=True); idx=np.random.default_rng(0).choice(len(games),size=(2000,len(games))); n=2*np.bincount(gi); denom=n[idx].sum(1); sums={}; boot={}
        for a,xy in pred.items():
            e=np.square(xy[mask]-y[mask]).sum(1); sums[a]=np.bincount(gi,weights=e); boot[a]=np.sqrt(sums[a][idx].sum(1)/denom)
            differences.append(abs(np.sqrt(sums[a].sum()/n.sum())-orig['rmse'][a]))
        for a,comp in orig['conditional_vs'].items():
            ci=np.percentile(boot[a]-boot['conditional'],[2.5,97.5]);differences.extend(np.abs(ci-comp['ci']));interval_count+=1
            assert int((sums[a]>sums['conditional']).sum())==comp['wins']
    assert max(differences)<1e-12 and not report['training_gate'] and not report['development_scored']
    assert not list(run.glob('development*'))
    return dict(rows=len(raw),training_games=len(membership),eligible_tracks=len(keys),unchanged_rows=int((~late).sum()),
                scores_verified=4*len(pred),intervals_verified=interval_count,maximum_abs_metric_error_yards=float(max(differences)),
                result_sha256=sha(run/'result.json'),verifier_sha256=sha(Path(__file__)),development_evaluated=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('run',type=Path);args=parser.parse_args()
    print(json.dumps(verify(args.run),indent=2,allow_nan=False))
