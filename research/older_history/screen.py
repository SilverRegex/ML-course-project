"""Run fixed matched endpoint regressions in previously assigned training-game folds."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
from itertools import product
import json
import multiprocessing as mp
import os
import platform
from pathlib import Path
import resource
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from build_table import HERE, KEY, features, tables
import hashlib

CONFIG=dict(loss='squared_error', max_iter=180, learning_rate=.065, max_leaf_nodes=23,
            min_samples_leaf=30,l2_regularization=3.,max_bins=127,random_state=31,early_stopping=False)
FROZEN='076fcc653967c64596d032a49dc72344d2e7d7d3bd16f1ba0ad6e2e89d3190ef'
INPUT=None


def checksum(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def build():
    start=time.monotonic()
    meta,base,old,coverage,hashes=tables()
    for df,file in [(meta,'endpoints'),(base,'recent_features'),(old,'older_features')]:
        df.to_parquet(HERE/(file+'.parquet'),index=False)
    (HERE/'table_receipt.json').write_text(json.dumps(dict(coverage=coverage,verified_files=hashes,table_seconds=time.monotonic()-start),indent=2)+'\n')


def check_boundaries():
    # An older-frame perturbation cannot change any recent input or the anchor.
    rng=np.random.default_rng(771); d=rng.normal(size=(3,40,2));r=rng.normal(size=d.shape)
    b=rng.normal(size=(3,2)); motion=rng.normal(size=(3,2,4)); h=np.full(3,20); sign=np.array([1,-1,1]);d[0,:20]=np.nan;r[0,:20]=np.nan
    base,old,a,v=features(d,r,b,h,sign,motion)
    d2=d.copy();r2=r.copy();d2[:,:-20]+=7;r2[:,:-20]-=3
    base2,old2,a2,v2=features(d2,r2,b,h,sign,motion)
    pd.testing.assert_frame_equal(base,base2);np.testing.assert_array_equal(v,v2);np.testing.assert_array_equal(a,a2)
    if old.equals(old2) or not old.iloc[0].isna().all():raise ValueError('Older-only features did not respect frame boundary')
    np.testing.assert_array_equal(v,(d[:,-1]-d[:,-4])/.3)


def fit(task):
    endpoint,fold,axis,arm=task; meta,matrices=INPUT
    selected=meta.num_frames_output.to_numpy()>=endpoint
    train=selected & meta.fold.ne(fold).to_numpy(); test=selected & ~train
    if set(meta.loc[train,'game_id']).intersection(meta.loc[test,'game_id']):raise ValueError('Train/score game overlap')
    x=matrices[arm]; anchor=meta['release_'+axis].to_numpy()+endpoint/10*meta['velocity_'+axis].to_numpy()
    sign=meta['sign_'+axis].to_numpy(); y=(meta[f'truth_{endpoint}_{axis}'].to_numpy()-anchor)*sign
    if not np.isfinite(y[selected]).all():raise ValueError('Nonfinite eligible target')
    start=time.monotonic();cpu=time.process_time()
    model=HistGradientBoostingRegressor(**CONFIG).fit(x[train],y[train]); pred=anchor[test]+sign[test]*model.predict(x[test]);
    if not np.isfinite(pred).all() or model.n_iter_!=CONFIG['max_iter']:raise ValueError('Invalid fit')
    return task, np.flatnonzero(test), pred, dict(endpoint=endpoint,fold=fold,axis=axis,arm=arm,train_rows=int(train.sum()),score_rows=int(test.sum()),
                seconds=time.monotonic()-start,cpu_seconds=time.process_time()-cpu,worker_max_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


def metrics(frame):
    ss={m:sum((frame[m+'_'+a]-frame['truth_'+a])**2 for a in 'xy') for m in ('inertia','recent','older')}
    groups=pd.DataFrame(dict(game=frame.game_id,fold=frame.fold,n=1,**ss)).groupby(['game','fold'],as_index=False).sum()
    def gain(g):return float(np.sqrt(g.recent.sum()/(2*g.n.sum()))-np.sqrt(g.older.sum()/(2*g.n.sum())))
    idx=np.random.default_rng(427).integers(0,len(groups),size=(3000,len(groups)))
    denom=2*groups.n.to_numpy()[idx].sum(1)
    bs=np.sqrt(groups.recent.to_numpy()[idx].sum(1)/denom)-np.sqrt(groups.older.to_numpy()[idx].sum(1)/denom)
    diff=groups.recent-groups.older
    out=dict(rows=len(frame), games=len(groups), plays=len(frame[KEY[:2]].drop_duplicates()),tracks=len(frame[KEY].drop_duplicates()),
             rmse_yards={m:float(np.sqrt(v.mean()/2)) for m,v in ss.items()},gain_yards=gain(groups),
             gain_ci95=np.quantile(bs,[.025,.975]).tolist(),games_won=int((diff>0).sum()),games_tied=int((diff==0).sum()),games_lost=int((diff<0).sum()),
             folds=[dict(fold=int(k),rows=int(g.n.sum()),games=len(g),gain_yards=gain(g)) for k,g in groups.groupby('fold')])
    return out


def main(do_build):
    global INPUT
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or os.environ.get('OMP_NUM_THREADS')!='1':raise ValueError('Use CPU with one OMP thread per fit')
    if checksum(HERE/'protocol.md')!=FROZEN:raise ValueError('Predeclared protocol checksum differs')
    check_boundaries()
    if do_build:build()
    meta,base,old=[pd.read_parquet(HERE/(f+'.parquet')) for f in ('endpoints','recent_features','older_features')]
    if base.observations.tolist()!=meta.observations.tolist() or not old[meta.observations.le(20)].isna().all().all():raise ValueError('Features and availability disagree')
    # Remove only globally exact column identities explicitly implied by the feature constructions
    # through computation in the booster itself; leave both schemas intact here.
    INPUT=meta,{'recent':base.to_numpy(np.float64),'older':pd.concat([base,old],axis=1).to_numpy(np.float64)}
    output={}; costs=[]; tasks=list(product((15,20),range(5),'xy',('recent','older')))
    start=time.monotonic()
    with ProcessPoolExecutor(12,mp_context=mp.get_context('fork')) as pool:
        running={pool.submit(fit,t):t for t in tasks}
        for n,future in enumerate(as_completed(running),1):
            task,indices,pred,cost=future.result();output[task]=(indices,pred);costs.append(cost)
            print(f'Finished {n}/{len(tasks)}: {task}, {cost["seconds"]:.2f}s',flush=True)
    forecasts=[]
    for e in (15,20):
        tab=meta[meta.num_frames_output.ge(e)][KEY+['fold','week','observations','num_frames_output']].copy();tab['endpoint']=e
        for axis in 'xy':
            tab['truth_'+axis]=meta[f'truth_{e}_{axis}'];tab['inertia_'+axis]=meta['release_'+axis]+e/10*meta['velocity_'+axis]
            for arm in ('recent','older'):
                for fold in range(5):
                    ix,p=output[e,fold,axis,arm]
                    tab.loc[ix,arm+'_'+axis]=p
                if tab[arm+'_'+axis].isna().any():raise ValueError('Missing fold predictions')
            no_old=tab.observations.le(20);tab.loc[no_old,'older_'+axis]=tab.loc[no_old,'recent_'+axis]
        forecasts.append(tab)
    forecast=pd.concat(forecasts,ignore_index=True).sort_values(KEY+['endpoint']); forecast.to_parquet(HERE/'oof_predictions.parquet',index=False)
    subsets={}
    for name,table in [('covered',forecast[forecast.observations.gt(20)]),('all',forecast)]:
        subsets[name]={'pooled':metrics(table),**{str(k):metrics(g) for k,g in table.groupby('endpoint')}}
    primary=subsets['covered']['pooled']; passes=primary['gain_ci95'][0]>0 and all(subsets['covered'][str(k)]['gain_yards']>0 for k in (15,20)) and sum(g['gain_yards']>0 for g in primary['folds'])>=4
    receipts=json.loads((HERE/'table_receipt.json').read_text()); elapsed=time.monotonic()-start
    result=dict(gate_passed=bool(passes),subsets=subsets,eligible_by_week=receipts['coverage'],recent_features=list(base),additional_older_features=list(old),
                fits=sorted(costs,key=lambda m:(m['endpoint'],m['fold'],m['axis'],m['arm'])),
                estimator=CONFIG,dependencies={p:version(p) for p in ('numpy','pandas','scikit-learn','pyarrow','scipy')},python=platform.python_version(),
                coverage=dict(total_plays=12544,total_requested_defenders=sum(r['requested_defenders'] for r in receipts['coverage']),
                              eligible_15=len(meta),eligible_20=int(meta.num_frames_output.ge(20).sum())),
                costs=dict(table_seconds=receipts['table_seconds'],fit_and_score_wall_seconds=elapsed,total_fit_cpu_seconds=sum(c['cpu_seconds'] for c in costs),
                           peak_individual_worker_mib=max(c['worker_max_rss_mib'] for c in costs),processes=12,threads_per_process=1),
                hashes={p:checksum(HERE/p) for p in ('build_table.py','screen.py','protocol.md','endpoints.parquet','recent_features.parquet','older_features.parquet','table_receipt.json','oof_predictions.parquet')})
    (HERE/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(gate_passed=bool(passes),covered=primary,costs=result['costs']),indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--rebuild',action='store_true',help='Rebuild the tables from pinned raw CSVs before fitting')
    main(p.parse_args().rebuild)
