"""Cross-fit four fixed auxiliary targets on training games alone; writes a new report."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from training_table import ROOT, KEY, tables

TASKS = ('turn', 'brake', 'receiver_gap', 'ball_gap')
BASIC = ['horizon', 'speed']
MOTION = BASIC + ['speed_change', 'past_forward_speed', 'past_curve', 'rx_speed', 'rx_forward_speed', 'rx_ball_distance']
GEOMETRY = [k+'_'+v for k in ('receiver','ball') for v in ('distance','radial','along','inertial_distance')]
CONFIG = dict(max_iter=48, max_leaf_nodes=12, learning_rate=.08, l2_regularization=2., max_bins=63,
              min_samples_leaf=50, early_stopping=False, random_state=31)


def design(table, name):
    tab = table.loc[table[name].notna()].reset_index(drop=True)
    y = tab[name].to_numpy(); frame = None
    if name in ('turn','brake'):
        end = np.where(y>0, y, tab.horizon-1).astype(int)
        idx = np.repeat(np.arange(len(tab)), end)
        frame = np.arange(len(idx))-np.repeat(np.cumsum(end)-end,end)+1
        response = (frame==y[idx]).astype(int); basic = BASIC + ['frame']
    else:
        idx = np.arange(len(tab)); response = y
        basic = BASIC + [name.split('_')[0]+'_'+k for k in ('distance','radial','inertial_distance')]
    features = tab[MOTION+GEOMETRY].iloc[idx].reset_index(drop=True)
    if frame is not None: features['frame'] = frame
    return (features[basic].to_numpy(),features.to_numpy(),response,tab.game_id.to_numpy()[idx],len(tab))


def fit_pair(data, mapping, name, fold):
    base,full,y,g,_ = data
    mask = np.isin(g,mapping[fold]); losses = {}
    for key,X in [('base',base),('full',full)]:
        if name in ('turn','brake'):
            model = HistGradientBoostingClassifier(**CONFIG).fit(X[~mask],y[~mask]); prob = model.predict_proba(X[mask])[:,1]
            prob = np.clip(prob,1e-12,1-1e-12)
            losses[key] = -np.where(y[mask]==1,np.log(prob),np.log1p(-prob))
        else:
            model = HistGradientBoostingRegressor(**CONFIG).fit(X[~mask],y[~mask]);losses[key] = (y[mask]-model.predict(X[mask]))**2
    if name not in ('turn','brake'): losses['inertia'] = y[mask]**2
    games = pd.DataFrame(losses).assign(game=g[mask],n=1).groupby('game',as_index=False).sum()
    if set(games.game) != set(mapping[fold]) or not np.isfinite(games.to_numpy()).all():
        raise ValueError('Incomplete fold or nonfinite loss')
    return games.assign(fold=fold)


def compare(games, other):
    base = games[other].sum()/games.n.sum(); full = games.full.sum()/games.n.sum()
    gain = (games[other]-games.full).to_numpy(); n=games.n.to_numpy()
    draw = np.random.default_rng(427).integers(0,len(games),size=(3000,len(games)))
    interval = np.quantile(gain[draw].sum(1)/n[draw].sum(1),[.025,.975])
    fold_gains = [float((v[other].sum()-v.full.sum())/v.n.sum()) for _,v in games.groupby('fold')]
    return {'baseline_loss':float(base),'enriched_loss':float(full),'fractional_gain':float(1-full/base),
            'game_bootstrap_gain_interval':interval.tolist(),'fold_gains':fold_gains,
            'passes':bool(min(fold_gains)>0 and interval[0]>0)}


def screen():
    table,games,split_sha = tables()
    folds = [v.tolist() for v in np.array_split(np.random.default_rng(20261127).permutation(sorted(games)),5)]
    if set(table.game_id)!=set(games) or len(set(sum(folds,[])))!=len(games): raise ValueError('Fold game coverage changed')
    data = {n:design(table,n) for n in TASKS}; pieces = {n:[] for n in TASKS}
    with ThreadPoolExecutor(max_workers=6) as pool:
        runs={pool.submit(fit_pair,data[n],folds,n,f):(n,f) for n in TASKS for f in range(5)}
        for job in as_completed(runs):
            n,f=runs[job];pieces[n].append(job.result());print(f'complete {n} fold {f}',file=sys.stderr,flush=True)
    res = {}
    for n in TASKS:
        s=pd.concat(pieces[n]).sort_values('game');a=compare(s,'base');distance=n.endswith('_gap')
        other=compare(s,'inertia') if distance else None
        res[n]={'eligible_tracks':data[n][-1],'scored_rows':int(s.n.sum()),'events':None if distance else int(data[n][2].sum()),
                'games':len(s),'loss':'squared yards' if distance else 'negative log likelihood per at-risk frame',
                'vs_basic':a,'vs_inertia':other,'qualifies':bool(a['passes'] and (not distance or other['passes']))}
    picks=[]
    for family in [('turn','brake'),('receiver_gap','ball_gap')]:
        ok=[n for n in family if res[n]['qualifies']]
        if ok:
            top=max(res[n]['vs_basic']['fractional_gain'] for n in ok)
            picks.append(next(n for n in ok if top-res[n]['vs_basic']['fractional_gain']<=.01))
    label=table[list(TASKS)].copy()
    for n in TASKS[:2]:label[n]=label[n].gt(0).where(label[n].notna())
    assoc={}
    for i,n in enumerate(TASKS):
        for m in TASKS[i+1:]:
            p=label[[n,m]].dropna().astype(float);assoc[n+' vs '+m]={'tracks':len(p),'spearman':float(p.corr(method='spearman').iloc[0,1])}
    return {'gate_commit':'2cc5eb5','training_split_sha256':split_sha,'folds':folds,'retained_training_plays':12544,
            'defender_tracks_beyond_one_second':len(table),'hist_gradient_boosting':CONFIG,'dependencies':{p:version(p) for p in ['numpy','pandas','scikit-learn','scipy']},
            'script_sha256':{n:hashlib.sha256((Path(__file__).parent/n).read_bytes()).hexdigest() for n in ['screen.py','training_table.py']},
            'results':res,'training_target_associations':assoc,'singles_for_trajectory_test':picks}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True,type=Path);args=parser.parse_args()
    if args.output.exists() or os.environ.get('OMP_NUM_THREADS')!='1' or os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise ValueError('Use a new output path, OMP_NUM_THREADS=1 and CUDA_VISIBLE_DEVICES empty')
    report=screen()
    with args.output.open('x') as f: json.dump(report,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({'results':report['results'],'shortlist':report['singles_for_trajectory_test']},indent=2))
