"""Nested whole-game fits for the frozen player-tendency endpoint audit."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
from itertools import combinations, product
import json
import multiprocessing as mp
import os
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import OneHotEncoder

from prepare import FOLDS_HASH, HERE, KEY, OLDER, PROTOCOL, require, sha, write_json
from screen import CONFIG

ROLES = ('defender','receiver')
ENDPOINTS = (15,20)
ARMS = ('recent','position','size','player')
COMPARISONS = (('position','player'),('recent','position'),('position','size'),('size','player'),('recent','player'))
FOLDS = range(5)
DATA = {}


def booster(task):
    role, e, arm, omitted = task
    d = DATA[role,e]
    test = np.isin(d['fold'], omitted)
    train = ~test
    require(set(d['game'][train]).isdisjoint(d['game'][test]), 'Game overlap in booster')
    xtr, xte = d['recent'][train], d['recent'][test]
    if arm != 'recent':
        enc = OneHotEncoder(sparse_output=False, handle_unknown='ignore').fit(d['categories'][train])
        xtr = np.column_stack((xtr, enc.transform(d['categories'][train])))
        xte = np.column_stack((xte, enc.transform(d['categories'][test])))
        if arm=='size':
            xtr = np.column_stack((xtr,d['size'][train]))
            xte = np.column_stack((xte,d['size'][test]))
    pred = np.zeros((test.sum(),2))
    start = time.process_time()
    for axis in (0,1):
        model = HistGradientBoostingRegressor(**CONFIG).fit(xtr,d['y'][train,axis])
        pred[:,axis] = model.predict(xte)
        require(model.n_iter_ == CONFIG['max_iter'], 'Unexpected boosting budget')
    require(np.isfinite(pred).all(), 'Nonfinite booster result')
    return task, np.flatnonzero(test), pred, time.process_time()-start


def ridge_level(groups, train_index, test_index, design, residual, penalty):
    """Fit each group on training indices; an absent group contributes exact zero."""
    tr_groups, te_groups = groups[train_index], groups[test_index]
    xtr, xte = design[train_index], design[test_index]
    tr, te = np.zeros_like(residual), np.zeros((len(xte),2))
    weights = np.eye(xtr.shape[1])*penalty
    for group in np.unique(tr_groups):
        source, target = tr_groups==group, te_groups==group
        x = xtr[source]
        coef = np.linalg.solve(x.T@x + weights, x.T@residual[source])
        tr[source], te[target] = x@coef, xte[target]@coef
    return tr, te


def corrected(d, preds, role, e, arm, outer):
    train, test = np.flatnonzero(d['fold']!=outer), np.flatnonzero(d['fold']==outer)
    require(set(d['game'][train]).isdisjoint(d['game'][test]), 'Outer-game leakage')
    oof = np.full_like(d['y'], np.nan)
    for inner in FOLDS:
        if inner == outer:
            continue
        omitted = tuple(sorted((inner,outer)))
        ix, pred = preds[role,e,arm,omitted]
        use = d['fold'][ix]==inner
        oof[ix[use]] = pred[use]
    require(np.isfinite(oof[train]).all() and np.isnan(oof[test]).all(), 'Nested residual coverage mismatch')
    residual = d['y'][train]-oof[train]
    ix, raw = preds[role,e,arm,(outer,)]
    require(np.array_equal(ix,test), 'Outer prediction ordering')
    base = raw.copy()
    for group, penalty in (('role',32),('family',32),('position',24)):
        tr, te = ridge_level(d[group],train,test,d['design'],residual,penalty)
        residual -= tr
        base += te
    if arm == 'position':
        return test, base
    _, id_delta = ridge_level(d['id'],train,test,d['design'],residual,16)
    ids, counts = np.unique(d['id'][train],return_counts=True)
    seen = pd.Series(d['id'][test]).map(dict(zip(ids,counts))).fillna(0).to_numpy(np.int64)
    require(np.all(id_delta[seen==0]==0), 'Unseen ID correction must be zero')
    return test, base, base+id_delta, seen


def read_data():
    receipt = json.loads((HERE/'table.json').read_bytes())
    require(receipt['protocol_sha256']==sha(HERE/'protocol.md')==PROTOCOL and receipt['game_folds_sha256']==FOLDS_HASH
            and sha(HERE/'tracks.parquet')==receipt['table_sha256'], 'Wrong inputs')
    tracks = pd.read_parquet(HERE/'tracks.parquet')
    for role, e in product(ROLES,ENDPOINTS):
        t = tracks[tracks.role.eq(role)&tracks.num_frames_output.ge(e)].reset_index(drop=True)
        signs = t[['sign_x','sign_y']].to_numpy()
        v = t[['velocity_x','velocity_y']].to_numpy()
        anchor = t[['release_x','release_y']].to_numpy()+e/10*v
        y = t[[f'truth_{e}_x',f'truth_{e}_y']].to_numpy()
        b = t[['ball_gap_x','ball_gap_y']].to_numpy()
        lens = np.linalg.norm(b,axis=1,keepdims=True)
        design = np.column_stack((np.ones(len(t)),np.clip(v*signs/10,-1,1),np.divide(b,lens,out=np.zeros_like(b),where=lens!=0)))
        require(np.isfinite(y).all() and np.isfinite(design).all(), 'Nonfinite endpoint or correction design')
        DATA[role,e] = dict(frame=t, game=t.game_id.to_numpy(), fold=t.fold.to_numpy(), recent=t[receipt['recent_columns']].to_numpy(float),
                            categories=t[['position','family']].to_numpy(), size=t[['height_inches','player_weight']].to_numpy(float),
                            design=design, role=t.role.to_numpy(), position=t.position.to_numpy(), family=t.family.to_numpy(),
                            id=t.nfl_id.to_numpy(), y=(y-anchor)*signs, truth=y, anchor=anchor, signs=signs)
    return receipt


def assemble(preds):
    frames = []
    cached = pd.read_parquet(OLDER/'oof_predictions.parquet')
    for (role,e), d in DATA.items():
        t = d['frame'][KEY+['week','fold','role','position','family','height_inches','player_weight','num_frames_output']].copy()
        t['endpoint'] = e
        for axis,k in enumerate('xy'):
            t['truth_'+k], t['inertia_'+k] = d['truth'][:,axis], d['anchor'][:,axis]
        t['id_train_rows'] = -1
        for arm in ARMS:
            t[[arm+'_x',arm+'_y']] = np.nan
        if role=='defender':
            aligned = t[KEY+['fold','endpoint','truth_x','truth_y']].merge(cached,on=KEY+['fold','endpoint','truth_x','truth_y'],validate='one_to_one',how='left')
            require(aligned[KEY].equals(t[KEY]) and aligned[['recent_x','recent_y']].notna().all().all(), 'Cached defender forecasts differ')
            t[['recent_x','recent_y']] = aligned[['recent_x','recent_y']]
        for f in FOLDS:
            if role=='receiver':
                ix, base = preds[role,e,'recent',(f,)]
                t.loc[ix,['recent_x','recent_y']] = d['anchor'][ix] + d['signs'][ix]*base
            ix, pos = corrected(d,preds,role,e,'position',f)
            ix2, sized, player, seen = corrected(d,preds,role,e,'size',f)
            require(np.array_equal(ix,ix2), 'Treatment misalignment')
            for name,values in (('position',pos),('size',sized),('player',player)):
                t.loc[ix,[name+'_x', name+'_y']] = d['anchor'][ix] + d['signs'][ix]*values
            t.loc[ix,'id_train_rows'] = seen
        require(t.id_train_rows.ge(0).all() and t[[a+'_'+k for a in ARMS for k in 'xy']].notna().all().all(),'Incomplete predictions')
        frames.append(t)
    return pd.concat(frames,ignore_index=True).sort_values(KEY+['endpoint']).reset_index(drop=True)


def summarize(frame):
    actual = frame[['truth_x','truth_y']].to_numpy()
    ss = {a: np.square(frame[[a+'_x',a+'_y']].to_numpy()-actual).sum(axis=1) for a in ('inertia',)+ARMS}
    g = pd.DataFrame({'game_id':frame.game_id,'fold':frame.fold,'rows':1,**ss}).groupby(['game_id','fold']).sum().reset_index()
    rmse = {n:float(np.sqrt(v.mean()/2)) for n,v in ss.items()}
    idx = np.random.default_rng(427).integers(0,len(g),size=(3000,len(g)))
    denom = 2*g.rows.values[idx].sum(1)
    boot = {n:np.sqrt(g[n].values[idx].sum(1)/denom) for n in ss}
    pairs = {}
    for ref,arm in COMPARISONS:
        diff = g[ref]-g[arm]
        pairs[ref+'_minus_'+arm] = dict(gain_yards=rmse[ref]-rmse[arm], gain_ci95=np.quantile(boot[ref]-boot[arm],[.025,.975]).tolist(),
                coordinate_mse_reduction_yards2=float((ss[ref]-ss[arm]).mean()/2), games_won=int((diff>0).sum()), games_tied=int((diff==0).sum()),
                games_lost=int((diff<0).sum()), fold_gains={str(f):float(np.sqrt(h[ref].sum()/(2*h.rows.sum()))-np.sqrt(h[arm].sum()/(2*h.rows.sum()))) for f,h in g.groupby('fold')})
    return dict(rows=len(frame),tracks=len(frame[KEY].drop_duplicates()),plays=len(frame[KEY[:2]].drop_duplicates()),games=len(g),
                players=int(frame.nfl_id.nunique()),rmse_yards=rmse,comparisons=pairs)


def main():
    require(os.getenv('CUDA_VISIBLE_DEVICES')=='' and os.getenv('OMP_NUM_THREADS')=='1', 'CPU only with one OpenMP thread per worker')
    start = time.monotonic()
    receipt = read_data()
    omitted = [(i,) for i in FOLDS]+list(combinations(FOLDS,2))
    tasks = list(product(ROLES,ENDPOINTS,('position','size'),omitted))+list(product(('receiver',),ENDPOINTS,('recent',),[(i,) for i in FOLDS]))
    predictions, cpu_seconds = {}, 0.
    with ProcessPoolExecutor(20,mp_context=mp.get_context('fork')) as pool:
        pending = [pool.submit(booster,task) for task in tasks]
        for n, future in enumerate(as_completed(pending),1):
            task, ix, pred, elapsed = future.result()
            predictions[task] = ix, pred
            cpu_seconds += elapsed
            if n%10==0:
                print(f'Completed {n}/{len(tasks)} paired-axis fit tasks in {time.monotonic()-start:.1f}s',flush=True)
    forecast = assemble(predictions)
    require(not forecast.duplicated(KEY+['endpoint']).any(),'Duplicate endpoint')
    forecast.to_parquet(HERE/'oof_predictions.parquet',index=False)
    subsets = {'all':summarize(forecast)}
    for (role,e), g in forecast.groupby(['role','endpoint']):
        subsets[f'{role}_{e}'] = summarize(g)
    bands = pd.cut(forecast.id_train_rows,[-1,0,7,np.inf],labels=['unseen','seen_1_7','seen_8_plus'])
    for band,g in forecast.groupby(bands,observed=True):
        subsets[str(band)] = summarize(g)
    p = subsets['all']['comparisons']['position_minus_player']
    print(json.dumps(p),flush=True)
    result = dict(protocol_sha256=PROTOCOL, table_sha256=receipt['table_sha256'], fold_sha256=FOLDS_HASH, estimator=CONFIG, penalties=[32,32,24,16],
                  bootstraps=3000, bootstrap_seed=427, subsets=subsets, booster_fits=2*len(tasks), cpu_processes=20, threads_per_fit=1,
                  training_and_scoring_seconds=time.monotonic()-start, summed_booster_cpu_seconds=cpu_seconds, target_rmse=.45,
                  reference_development_rmse=.47903334227097266, reference_development_gap=.47903334227097266-.45,
                  reference_required_coordinate_mse_reduction=.47903334227097266**2-.45**2, training_player_frames=498849,
                  eligible_endpoint_row_share=len(forecast)/498849, pooled_endpoint_mse_gain_times_row_share=p['coordinate_mse_reduction_yards2']*len(forecast)/498849,
                  script_sha256=sha(HERE/'audit.py'), prediction_sha256=sha(HERE/'oof_predictions.parquet'),
                  software={k:version(k) for k in ('numpy','pandas','scikit-learn','pyarrow')})
    write_json(HERE/'result.json',result)


if __name__=='__main__':
    main()
