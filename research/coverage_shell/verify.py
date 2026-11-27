"""Replay player-frame labels, all fold scores and intervals, and check scene invariants."""
import io
import json
import numpy as np
import pandas as pd

from coverage import HERE, ROOT, RUN, KEY, MANIFEST, checked, digest, scene_features, window_assignments, write_json


def scene_checks():
    rng=np.random.default_rng(310); t=30
    d=np.cumsum(rng.normal(size=(4,t,2))*.2,axis=1)
    r=np.cumsum(rng.normal(size=(3,t,2))*.3,axis=1)
    d[0]=r[1]+[.6,.7]; d[1]=r[0]+[1.,0.];d[2:]+=25.; target=1
    sign=np.ones((len(d),2)); a,b=scene_features(d,r,target,sign)
    stats,_,who=window_assignments(d,r,target)
    assert who[0]==1 and np.isclose(stats['target_velocity_correlation'][0],1.)
    assert len(np.unique(who[who>=0]))==(who>=0).sum()
    # Player permutation leaves physical assignments and every focal feature unchanged.
    di=[2,3,0,1]; ri=[2,0,1]
    a2,b2=scene_features(d[di],r[ri],ri.index(target),sign[di]); inv=np.argsort(di)
    for original,transformed in [(a,a2),(b,b2)]:
        np.testing.assert_allclose(original.to_numpy(float),transformed.to_numpy(float)[inv],atol=1e-12)
    # Reflection, translation and the corresponding axis signs preserve all inputs.
    flip=np.array([-1.,-1.]); a2,b2=scene_features(d*flip+[30,20],r*flip+[30,20],target,sign*flip)
    for original,transformed in [(a,a2),(b,b2)]:
        np.testing.assert_allclose(original.to_numpy(float),transformed.to_numpy(float),atol=1e-12)
    changed=r.copy(); changed[2,:10]+=7
    a2,b2=scene_features(d,changed,target,sign)
    pd.testing.assert_frame_equal(a,a2);pd.testing.assert_frame_equal(b.filter(regex='^assignment_late_'),b2.filter(regex='^assignment_late_'))
    assert not b.filter(regex='^assignment_early_').equals(b2.filter(regex='^assignment_early_'))
    slow_d=np.zeros((2,6,2)); slow_r=np.ones((1,6,2))*100
    flat,_,flat_who=window_assignments(slow_d,slow_r,0)
    assert np.array_equal(flat_who,[-1,-1]) and np.isfinite(flat['target_velocity_correlation']).all()


def verify():
    scene_checks()
    result=json.loads((HERE/'result.json').read_bytes()); pred=pd.read_parquet(io.BytesIO(checked(RUN/'oof.parquet',result['forecast_sha256'])))
    source=json.loads(checked(ROOT/'data/cache/leading_reference/manifest.json',MANIFEST)); hashes={v['path']:v['sha256'] for v in source['dataset_files']}
    idcols=KEY+['endpoint']; gathered=[]; paths={}
    for week,group in pred.groupby('week'):
        if not 1<=week<=16:raise ValueError('Unexpected scoring week')
        name=f'data/raw/train/output_2023_w{week:02d}.csv';paths[name]=hashes[name]
        data=pd.read_csv(io.BytesIO(checked(ROOT/name,hashes[name])),float_precision='round_trip')
        actual=group.merge(data.rename(columns={'frame_id':'endpoint'}),on=idcols,how='left',validate='one_to_one')
        for axis in 'xy':np.testing.assert_array_equal(actual[axis],actual['truth_'+axis])
        gathered.append(actual)
    rows=pd.concat(gathered,ignore_index=True)
    discrepancy=0.
    def compare(a,b):
        nonlocal discrepancy
        discrepancy=max(discrepancy,float(np.max(np.abs(np.array(a)-np.array(b)))))
    for key,detail in result['comparisons'].items():
        candidate,baseline=key.split('_vs_')
        for e,evidence in detail.items():
            tab=rows.copy() if e=='pooled' else rows[rows.endpoint.eq(int(e))].copy()
            for arm in [baseline,candidate,'inertia']:
                tab[arm]=((tab[arm+'_x']-tab.x)**2+(tab[arm+'_y']-tab.y)**2)/2
                compare(np.sqrt(tab[arm].mean()), evidence['rmse_yards'][arm])
            games=tab.groupby('game_id'); gains=games[baseline].mean()-games[candidate].mean()
            assert (gains>0).sum()==evidence['games_won']
            for fold,g in tab.groupby('fold'):
                compare(np.sqrt(g[baseline].mean())-np.sqrt(g[candidate].mean()),evidence['folds'][int(fold)]['gain_yards'])
            # Resample multiplicities applied to game totals, independent of the original scorer.
            n=games.size().to_numpy(); sums=games[[baseline,candidate]].sum().to_numpy(); rng=np.random.default_rng(427)
            sampled=np.array([np.bincount(rng.integers(0,len(n),len(n)),minlength=len(n)) for _ in range(3000)])
            rmse=np.sqrt((sampled@sums)/(sampled@n)[:,None]);interval=np.percentile(rmse[:,0]-rmse[:,1],[2.5,97.5]); compare(interval,evidence['gain_ci95'])
    if discrepancy>1e-12:raise ValueError(f'Score mismatch {discrepancy}')
    write_json(HERE/'verification.json',dict(raw_label_sha256=paths,rows=len(rows),folds=rows.fold.nunique(),games=rows.game_id.nunique(),
        raw_labels_equal=True,all_three_comparisons_replayed=True,maximum_score_or_interval_difference_yards=discrepancy,
        scene_checks=['perfect co-motion','exclusive runner capacity','player permutation','field reflection and translation',
                      'early non-target runner perturbation with unchanged late history and release formation','stationary defenders and area assignment'],
        verify_sha256=digest(HERE/'verify.py'),result_sha256=digest(HERE/'result.json')))
    print('Independent raw-label and score replay passed.',len(rows),'endpoint rows; maximum numerical difference',discrepancy)


if __name__=='__main__': verify()
