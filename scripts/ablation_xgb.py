"""Feature-group ablations for Baseline 2 (the mid-term version of Sec. 4 ablations)."""
import sys, json, time, os; sys.path.insert(0, 'src')
import numpy as np, pandas as pd, xgboost as xgb
import nfl_eval as ne, nfl_xgb as nx

PARAMS = dict(max_depth=8, eta=0.08, subsample=0.8, colsample_bytree=0.8,
              min_child_weight=32, objective='reg:squarederror',
              tree_method='hist', nthread=60, max_bin=128)
NROUND, ESR = 1400, 60

VARIANTS = {
    'full':        dict(hist=True,  nbr=True,  land=True,  time=True),
    'no_history':  dict(hist=False, nbr=True,  land=True,  time=True),
    'no_neighbour':dict(hist=True,  nbr=False, land=True,  time=True),
    'history_last_frame': dict(hist=False, nbr=True, land=True, time=True, last_frame=True),
    'no_history_no_neighbour': dict(hist=False, nbr=False, land=True, time=True),
    'no_landing_geometry': dict(hist=True, nbr=True, land=False, time=True),
}


def columns_for(v, all_cols):
    drop = set()
    if v.get('last_frame'):
        # Retain every summary from the shortest window, including its motion.
        drop.update(c for c in nx.HIST if not c.endswith('_5'))
    elif not v['hist']:
        drop.update(nx.HIST)
    if not v['nbr']:
        drop.update(nx.NBR)
    if not v['land']:
        # reach_at_H uses speed and horizon only, so it belongs to kinematics.
        drop.update(nx.LAND)
    return [c for c in all_cols if c not in drop]


def run(name, v):
    tr = pd.read_parquet('data/cache/targets_train.parquet')
    va = pd.read_parquet('data/cache/targets_val.parquet')
    Xtr, cats = nx.design_matrix(tr)
    Xva, _ = nx.design_matrix(va, cats=cats)
    keep = columns_for(v, list(Xtr.columns))
    Xtr, Xva = Xtr[keep], Xva[keep]
    dtr = xgb.DMatrix(Xtr, feature_names=keep)
    dva = xgb.DMatrix(Xva, feature_names=keep)
    va_ = va.reset_index(drop=True)
    out = va_.copy()
    iters = {}
    for axis in ('x', 'y'):
        dtr.set_label((tr[axis] - tr['cv_' + axis]).to_numpy(np.float32))
        dva.set_label((va_[axis] - va_['cv_' + axis]).to_numpy(np.float32))
        bst = xgb.train(PARAMS, dtr, num_boost_round=NROUND, evals=[(dva, 'val')],
                        early_stopping_rounds=ESR, verbose_eval=False)
        iters[axis] = int(bst.best_iteration)
        r = nx.predict_residual(bst, Xva)
        out['p' + axis] = out['cv_' + axis].to_numpy(np.float32) + r
    res = {'variant': name, 'n_features': len(keep), 'best_iter': iters,
           'rmse': ne.rmse(out.px, out.py, out.x, out.y),
           'rmse_cv': ne.rmse(out.cv_x, out.cv_y, out.x, out.y)}
    res['by_role'] = {r: ne.rmse(g.px, g.py, g.x, g.y) for r, g in out.groupby('player_role')}
    print(json.dumps(res), flush=True)
    return res


if __name__ == '__main__':
    names = sys.argv[1:] or list(VARIANTS)
    os.makedirs('out', exist_ok=True)
    res = []
    for n in names:
        t0 = time.time(); r = run(n, VARIANTS[n]); r['secs'] = round(time.time() - t0)
        res.append(r)
        json.dump(res, open('out/ablation_xgb.json', 'w'), indent=1)
    print('\n== summary ==')
    for r in sorted(res, key=lambda z: z['rmse']):
        print(f"{r['variant']:26s} feats={r['n_features']:4d}  RMSE={r['rmse']:.4f}")
