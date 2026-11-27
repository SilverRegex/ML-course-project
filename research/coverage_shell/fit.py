"""Fit three paired arms using the exact archived endpoint estimator and folds."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from importlib.metadata import version
import io
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import pandas as pd

from coverage import HERE, ROOT, RUN, OLDER, FROZEN, KEY, checked, digest, parent_hashes, write_json

sys.path.insert(0,str(OLDER))
import screen as older

FOLD_PATH=ROOT/'research/proxy_targets/training_game_screen.json'
FOLD_HASH='98241cec96b2682331b1e08642dd6774e43dc30ef57987145dd2dc1afa6d4eb0'
ARMS=('recent','formation','assignment')


def score(rows, baseline, candidate):
    # The established scorer calls the two compared columns recent and older.
    view=rows[KEY+['fold','truth_x','truth_y','inertia_x','inertia_y']].copy()
    for arm,alias in [(baseline,'recent'),(candidate,'older')]:
        for axis in 'xy': view[alias+'_'+axis]=rows[arm+'_'+axis]
    out=older.metrics(view)
    out['rmse_yards']={arm:out['rmse_yards'][name] for name,arm in [('inertia','inertia'),('recent',baseline),('older',candidate)]}
    return out


def run():
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or os.environ.get('OMP_NUM_THREADS')!='1': raise ValueError('Run in the documented CPU environment')
    start=time.monotonic(); hashes=parent_hashes()
    for name in ('build_table.py','screen.py'): checked(OLDER/name,hashes[name])
    header=json.loads((HERE/'features.json').read_text())
    if header['protocol_sha256']!=FROZEN or header['source_sha256']!=digest(HERE/'coverage.py'): raise ValueError('Feature source or protocol changed')
    scene=pd.read_parquet(io.BytesIO(checked(RUN/'scene.parquet',header['scene_sha256'])))
    def parent_table(name):
        return pd.read_parquet(io.BytesIO(checked(OLDER/name,hashes[name])))
    meta=parent_table('endpoints.parquet'); base=parent_table('recent_features.parquet')
    if (not scene[KEY+['week','observations']].equals(meta[KEY+['week','observations']]) or
            not np.array_equal(base.observations,meta.observations) or base.shape!=(len(meta),195)):
        raise ValueError('Feature row or column mismatch')
    folds=json.loads(checked(FOLD_PATH,FOLD_HASH))['folds']; games=sum(folds,[])
    if (len(set(games))!=240 or len(games)!=240 or [len(f) for f in folds]!=[48]*5
            or set(meta.week)!=set(range(1,17)) or any(set(meta.loc[meta.fold.eq(i),'game_id'])!=set(f) for i,f in enumerate(folds))):
        raise ValueError('Unexpected training cohort or fold membership')
    matrices={'recent':base.to_numpy(np.float64)}
    for arm,extra in [('formation',header['formation_features']),('assignment',header['formation_features']+header['assignment_features'])]:
        matrices[arm]=np.column_stack((matrices['recent'],scene[extra].to_numpy(np.float64)))
    older.INPUT=meta,matrices
    tabs={}
    for e in (15,20):
        tab=meta.loc[meta.num_frames_output.ge(e),KEY+['fold','week','num_frames_output','observations']].copy()
        tab['endpoint']=e
        for axis in 'xy':
            tab['truth_'+axis]=meta[f'truth_{e}_{axis}'];tab['inertia_'+axis]=meta['release_'+axis]+(e/10)*meta['velocity_'+axis]
        tabs[e]=tab
    tasks=list(product((15,20),range(5),'xy',ARMS))
    cpu=0.
    with ProcessPoolExecutor(12,mp_context=mp.get_context('fork')) as pool:
        jobs=[pool.submit(older.fit,task) for task in tasks]
        for n,job in enumerate(as_completed(jobs),1):
            (e,fold,axis,arm),index,pred,cost=job.result(); cpu+=cost['cpu_seconds']
            if not np.array_equal(index,tabs[e].index[tabs[e].fold.eq(fold)]):raise ValueError('Invalid held-out indices')
            tabs[e].loc[index,arm+'_'+axis]=pred
            if n%5==0: print(f'Finished {n}/{len(jobs)} held-out fits',flush=True)
    rows=pd.concat(tabs.values(),ignore_index=True).sort_values(KEY+['endpoint']).reset_index(drop=True)
    if rows.isna().any().any() or rows.duplicated(KEY+['endpoint']).any(): raise ValueError('Incomplete forecast table')
    archived=parent_table('oof_predictions.parquet').sort_values(KEY+['endpoint']).reset_index(drop=True)
    parity_columns=KEY+['endpoint','week','fold','truth_x','truth_y','inertia_x','inertia_y','recent_x','recent_y']
    pd.testing.assert_frame_equal(rows[parity_columns],archived[parity_columns],check_exact=True)
    rows.to_parquet(RUN/'oof.parquet',index=False)
    stats={}
    for baseline,candidate in [('recent','formation'),('recent','assignment'),('formation','assignment')]:
        stats[candidate+'_vs_'+baseline]={str(key):score(group,baseline,candidate) for key,group in [('pooled',rows),*rows.groupby('endpoint')]}
    total=stats['assignment_vs_recent']['pooled']; motion=stats['assignment_vs_formation']
    go=total['gain_yards']>=.030 and total['gain_ci95'][0]>0 and motion['pooled']['gain_yards']>=.015 and motion['pooled']['gain_ci95'][0]>0 and all(motion[str(k)]['gain_yards']>0 for k in (15,20)) and sum(r['gain_yards']>0 for r in motion['pooled']['folds'])>=4
    result=dict(protocol_sha256=FROZEN,control_coordinates_exact=True,comparisons=stats,motivates_new_model=bool(go),
                estimator=older.CONFIG,feature_counts={k:v.shape[1] for k,v in matrices.items()},
                fits=len(tasks),workers=12,math_threads_per_worker=1,fit_and_score_seconds=time.monotonic()-start,total_fit_cpu_seconds=cpu,
                dependencies={k:version(k) for k in ('scikit-learn','numpy','scipy','pyarrow','pandas')},
                parent_sha256={k:hashes[k] for k in ('endpoints.parquet','recent_features.parquet','oof_predictions.parquet','screen.py','build_table.py')},
                fold_manifest_sha256=FOLD_HASH,forecast_sha256=digest(RUN/'oof.parquet'),fit_source_sha256=digest(HERE/'fit.py'),
                features_receipt_sha256=digest(HERE/'features.json'))
    write_json(HERE/'result.json',result)
    for pair,subs in stats.items(): print(pair,subs['pooled']['gain_yards'],subs['pooled']['gain_ci95'],flush=True)
    print('Motivates new model:',go,flush=True)


if __name__=='__main__': run()
