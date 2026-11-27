"""Fit a common-error correction or an individual-member correction on the same design."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from research.member_reliability.experiment import paired_inputs, PREVIOUS
from research.tail_expectation.study import INPUTS, KEYS, sha, check, dump

PROTOCOL = '24ff780340f72c80d9939cdfb9f687b6d3c3f01ac4a21474f47bb9789318558f'
OBJECTIVES = ('individual', 'joint')
SCOPES = ('all', 'week17', 'week18', 'receivers', 'late_defenders')


def read(path):
    return json.loads(path.read_bytes())


def basis(horizon):
    f = np.arange(1, horizon + 1, dtype=float)
    u = f / horizon
    return (f / 10)[:, None] * np.stack((np.ones_like(u), 2*u-1, 6*u*u-6*u+1), axis=-1)


def track_design(x, diff, sign, h, starts):
    # At release the two *predicted* trajectories are available for the whole horizon.
    at = np.minimum(np.array([1, 5, 10, 15, 25])[None, :], h[:, None])
    at = np.column_stack((at, h)) - 1 + starts[:, None]
    disagreement = (sign[:, None, None] * diff[at]).reshape(len(h), 12)
    return np.column_stack((x, disagreement))


def normal_equations(x, h, starts, keep, outcomes):
    """Exact frame-wise sufficient statistics without materializing a 498k-by-915 matrix."""
    p = x.shape[1]
    gram = np.zeros((3, p, 3, p))
    cross = np.zeros((3, p, outcomes.shape[-1]))
    for length in np.unique(h[keep]):
        idx = np.flatnonzero(keep & (h == length))
        xs, phi = x[idx], basis(length)
        ys = outcomes[starts[idx, None] + np.arange(length)]
        gram += np.einsum('ab,ij->aibj', phi.T @ phi, xs.T @ xs)
        for j in range(3):
            cross[j] += xs.T @ (ys * phi[None, :, j, None]).sum(axis=1)
    return gram.reshape(3*p, 3*p), cross.reshape(3*p, -1)


def load(split):
    ids, track, starts, h, i, g, _, _, shards = paired_inputs(ROOT/'runtime/member_reliability', split)
    path = ROOT/'runtime/late_defender_specialist'/f'{split}.npz'
    check(sha(path) == INPUTS[split], 'Integrated feature checksum changed')
    with np.load(path, allow_pickle=False) as cache:
        x, sign, defender, keys = (cache[k] for k in ('x', 'sign', 'defender', 'keys'))
    check(np.array_equal(keys, ids.iloc[starts][KEYS[:3]].to_numpy()) and np.isin(sign, [-1, 1]).all(), 'Unexpected signs or track identities')
    design = track_design(x, g-i, sign, h, starts)
    check(design.shape == (len(h), 304) and np.isfinite(design).all(), 'Invalid release design')
    return ids, track, starts, h, i, g, design, sign, defender, shards


def preprocessing(x, keep):
    return x[keep].mean(0), np.maximum(x[keep].std(0), .001)


def design(x, mean, scale):
    return np.column_stack(((x-mean)/scale, np.ones(len(x))))


def fit(root):
    from research.member_reliability.experiment import folds
    ids, tr, st, h, i, g, x, sign, defender, shards = load('training')
    manifest, games = folds.inputs()
    truth = folds.raw_rows(games, manifest, folds.RAW, coordinates=True).set_index(KEYS, verify_integrity=True)
    idx = pd.MultiIndex.from_frame(ids)
    check(idx.is_unique and len(truth) == len(idx) == 498849 and idx.isin(truth.index).all(), 'Training truth coverage')
    y = truth.loc[idx, ['x', 'y']].to_numpy()
    outcomes = sign[tr, None] * np.column_stack((y-g, (y-i)+(y-g)))
    states = {}; record = {}
    for name, keep in [('receiver', ~defender), ('defender', defender)]:
        mu, sd = preprocessing(x, keep); xs = design(x, mu, sd)
        gram, cross = normal_equations(xs, h, st, keep, outcomes)
        penalty = .1 * gram.diagonal().mean()
        check(np.isfinite(penalty) and penalty > 0, 'Invalid penalty')
        gram.flat[::len(gram)+1] += penalty
        coefs = cho_solve(cho_factor(gram, lower=True), cross)
        check(np.allclose(gram @ coefs, cross, rtol=1e-9, atol=1e-7), 'Ridge solve did not converge')
        states[name+'_coef'] = coefs.reshape(3, xs.shape[1], 4)
        states[name+'_mean'], states[name+'_scale'] = mu, sd
        record[name] = dict(tracks=int(keep.sum()), frames=int(h[keep].sum()), penalty=penalty)
    root.mkdir(parents=True, exist_ok=False)
    np.savez(root/'state.npz', **states)
    dump(root/'fit.json', dict(protocol=PROTOCOL, script=sha(Path(__file__)), state=sha(root/'state.npz'),
         shards=shards, training_features=INPUTS['training'], games=ids.game_id.nunique(), plays=ids[KEYS[:2]].drop_duplicates().shape[0], roles=record))


def apply(state, name, x, horizon):
    xs = design(x, state[name+'_mean'], state[name+'_scale'])
    coef = np.einsum('ni,bio->nbo', xs, state[name+'_coef'])
    return basis(horizon) @ coef


def predict(root):
    rec = read(root/'fit.json'); check(rec['state']==sha(root/'state.npz') and rec['script']==sha(Path(__file__)) and rec['protocol']==PROTOCOL, 'Changed study')
    ids, tr, st, h, i, g, x, sign, defender, shards = load('validation')
    mid = (i+g)/2; c = np.full((len(tr), 4), np.nan)
    with np.load(root/'state.npz', allow_pickle=False) as state:
        for name, keep in [('receiver', ~defender), ('defender', defender)]:
            for length in np.unique(h[keep]):
                ix = np.flatnonzero(keep & (h == length)); rows = st[ix, None] + np.arange(length)
                c[rows] = sign[ix, None, None] * apply(state, name, x[ix], length)
    check(np.isfinite(c).all(), 'Missing predictions')
    f = ids.copy(); f[['base_x','base_y']] = mid
    for j, arm in enumerate(OBJECTIVES):
        f[[arm+'_x',arm+'_y']] = mid + c[:, 2*j:2*j+2]/2
    f = f.sort_values(KEYS, ignore_index=True); p = root/'points.parquet'; check(not p.exists(), 'Cannot overwrite seal'); f.to_parquet(p,index=False)
    dump(root/'seal.json',dict(protocol=PROTOCOL, fit=sha(root/'fit.json'), forecasts=sha(p), shards=shards, features=INPUTS['validation']))


def score(root, dest):
    sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'research/role_priority')]
    from analyze_leading import paired_game_bootstrap, pooled_rmse, squared_errors
    from diagnostics_routing import SNAPSHOT, SNAPSHOT_HASH, checked_bytes, read_truth
    seal=read(root/'seal.json'); path=root/'points.parquet'; old=ROOT/'runtime/objective_transport/forecasts.parquet'
    check(seal['forecasts']==sha(path) and seal['protocol']==PROTOCOL and seal['fit']==sha(root/'fit.json') and sha(old)==PREVIOUS,'Changed sealed inputs')
    f=pd.read_parquet(path); old=pd.read_parquet(old,columns=KEYS+['direct_mean_x','direct_mean_y']); truth, hashes=read_truth(json.loads(checked_bytes(SNAPSHOT,SNAPSHOT_HASH)))
    check(f[KEYS].equals(old[KEYS]) and f[KEYS].equals(truth[KEYS]) and len(f)==62758 and f.game_id.nunique()==32 and f[KEYS[:2]].drop_duplicates().shape[0]==1559 and not f.duplicated(KEYS).any(),'Wrong development population')
    y=truth[['x','y']].to_numpy(); err={k:squared_errors(f[[k+'_x',k+'_y']].to_numpy()-y) for k in ('base',*OBJECTIVES)}
    delta=np.abs(f[['base_x','base_y']].to_numpy()-old[['direct_mean_x','direct_mean_y']].to_numpy()).max()
    check(delta<=.0002 and abs(pooled_rmse(err['base'])-.4706903013433474)<=2e-6,'Unmodified system does not reproduce')
    masks=(np.ones(len(f),bool),truth.week==17,truth.week==18,truth.player_role=='Targeted Receiver',(truth.player_role=='Defensive Coverage')&(f.frame_id>10)); stats={}; tables=[]
    for name,m in zip(SCOPES,masks,strict=True):
        games=f.game_id[m]; gs=pd.DataFrame(dict(game_id=games.to_numpy(), rows=1, **{a:v[m] for a,v in err.items()})).groupby('game_id').sum()
        comparisons={a:dict(**paired_game_bootstrap(err['joint'][m],err[a][m],games,2000,0),games_won=int((gs['joint']<gs[a]).sum())) for a in ('base','individual')}
        tables.append(gs.reset_index().assign(scope=name));stats[name]=dict(rows=int(m.sum()),rmse={a:pooled_rmse(v[m]) for a,v in err.items()},joint_gains=comparisons)
    dest.mkdir(parents=True,exist_ok=False);pd.concat(tables).to_csv(dest/'games.csv',index=False,float_format='%.17g'); main=stats['all']
    r=dict(protocol=PROTOCOL,source=sha(Path(__file__)),fit=read(root/'fit.json'),seal=seal,raw=hashes,baseline_coordinate_delta=delta,scopes=stats,target_reached=main['rmse']['joint']<=.45,
           promote=main['joint_gains']['base']['improvement_yards']>=.005 and main['joint_gains']['individual']['ci95_low_yards']>0,game_sums=sha(dest/'games.csv'))
    dump(dest/'result.json',r);print(json.dumps(main,indent=2),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__); cli.add_argument('action',choices=['fit','predict','score']);cli.add_argument('run',type=Path);cli.add_argument('--dest',type=Path);a=cli.parse_args()
    check(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and sha(HERE/'protocol.md')==PROTOCOL, 'Require CPU and frozen protocol')
    if a.action=='score': score(a.run,a.dest)
    elif a.action=='fit': fit(a.run)
    else: predict(a.run)
