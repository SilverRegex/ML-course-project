"""Independent training-key, probability, case-mix and clustered-error checks."""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from inputs import ASSET, CLASSES, FOLD_SHA, HERE, KEY, OUT, PBP, PLAY, ROOT, SPLIT_SHA, checked, sha


def verify(directory):
    report=json.loads((directory/'result.json').read_bytes())
    for name,digest in report['files_sha256'].items(): checked(directory/name,digest)
    for name,digest in report['code_sha256'].items(): checked(HERE/name,digest)
    plays=pd.read_parquet(directory/'oof_outcomes.parquet');rows=pd.read_parquet(directory/'oof_coordinates.parquet')
    roster=pd.DataFrame(json.loads(checked(ROOT/'data/cache/leading_reference/split.json',SPLIT_SHA).read_bytes())['training']).astype({'game_id':int,'play_id':int}).sort_values(PLAY,ignore_index=True)
    assert plays[PLAY+['week']].equals(roster[PLAY+['week']]) and plays.groupby('game_id').fold.nunique().eq(1).all()
    folds=json.loads(checked(ROOT/'research/proxy_targets/training_game_screen.json',FOLD_SHA).read_bytes())['folds']
    for k,gs in enumerate(folds): assert set(plays[plays.fold.eq(k)].game_id)==set(gs)
    # Read only the retained games from the licensed asset. Verify the measured one-hot case.
    meta=pd.read_parquet(checked(PBP,ASSET),columns=['old_game_id','play_id','complete_pass','incomplete_pass','interception'],
                         filters=[('season','=',2023),('season_type','=','REG'),('week','<=',16),('old_game_id','in',plays.game_id.astype(str).unique().tolist())])
    meta=meta.rename(columns={'old_game_id':'game_id'}).astype({'game_id':int,'play_id':int})
    flags=plays[PLAY].merge(meta,on=PLAY,how='left',validate='one_to_one')[['complete_pass','incomplete_pass','interception']].to_numpy()
    np.testing.assert_array_equal(flags,np.eye(3)[plays.outcome]);code=flags.argmax(1)
    raw=[]
    for w,g in roster.groupby('week'):
        part=pd.read_csv(ROOT/f'data/raw/train/output_2023_w{w:02d}.csv',usecols=KEY+['x','y'],float_precision='round_trip')
        raw.append(part.merge(g[PLAY],on=PLAY,validate='many_to_one'))
    truth=pd.concat(raw).sort_values(KEY,ignore_index=True);assert len(truth)==498849 and not truth.duplicated(KEY).any()
    assert truth[KEY].equals(rows[KEY]);np.testing.assert_array_equal(truth[['x','y']],rows[['x','y']])
    y=truth[['x','y']].to_numpy();d=rows.defender.to_numpy();t=rows.frame_id.to_numpy();late=d&(t>10)
    keys=pd.MultiIndex.from_frame(plays[PLAY]);ix=keys.get_indexer(pd.MultiIndex.from_frame(rows[PLAY]));assert np.all(ix>=0)
    np.testing.assert_array_equal(plays.fold.to_numpy()[ix],rows.fold)
    h=rows.groupby(PLAY,sort=False).frame_id.max().reindex(keys).to_numpy();hbin=np.digitize(h,[11,16])
    for k in range(5):
        valid=plays.fold.eq(k).to_numpy();prior=np.bincount(code[~valid],minlength=3)/sum(~valid)
        np.testing.assert_allclose(prior[None,:]-plays.loc[valid,['prior_'+c for c in CLASSES]].to_numpy(),0,rtol=0,atol=1e-15)
        for b in range(3):
            m=valid&(hbin==b);np.testing.assert_array_equal(np.sort(code[m]),np.sort(plays.shuffled_outcome.to_numpy()[m]))
    class_losses={}
    for arm,ref in [('estimated','heldout'),('prior','prior')]:
        p=plays[[arm+'_'+c for c in CLASSES]].to_numpy();np.testing.assert_allclose(p.sum(1),1,atol=1e-12)
        ce=-np.log(p[np.arange(len(p)),code]);brier=((p-flags)**2).sum(1);acc=(p.argmax(1)==code).astype(float)
        rec=report['probability_metrics'][ref]
        for j,c in enumerate(CLASSES):np.testing.assert_allclose(roc_auc_score(code==j,p[:,j]),rec['auc'][c],rtol=0,atol=1e-14)
        np.testing.assert_allclose([ce.mean(),brier.mean(),acc.mean()],[rec['log_loss'],rec['brier'],rec['accuracy']],rtol=0,atol=1e-14)
        class_losses[arm]=[ce,brier,acc]
    classifier_ci={};class_games=plays.groupby('game_id').size();di=np.random.default_rng(427).choice(len(class_games),size=(3000,len(class_games)));den=class_games.to_numpy()[di].sum(1)
    for j,name in enumerate(['log_loss','brier','accuracy']):
        direction=-1 if name=='accuracy' else 1
        diff=(class_losses['prior'][j]-class_losses['estimated'][j])*direction
        game=pd.Series(diff).groupby(plays.game_id).sum().to_numpy()
        classifier_ci[name]=dict(release_improvement=float(diff.mean()),ci95=np.quantile(game[di].sum(1)/den,[.025,.975]).tolist())
    tables=pd.read_csv(directory/'game_sums.csv');class_rmse={};checks=0
    for proposal in ['champion','tracking_cv']:
        errors={a:np.square(rows[[proposal+'_'+a+'_x',proposal+'_'+a+'_y']].to_numpy()-y).sum(1) for a in ('native','pooled','release','oracle','shuffled')}
        for a in errors: np.testing.assert_array_equal(errors[a][~d],errors['native'][~d])
        if proposal=='champion':
            for j,c in enumerate(CLASSES):
                sel=late&(code[ix]==j)
                class_rmse[c]=dict(late_rows=int(sel.sum()),native=float(np.sqrt(errors['native'][sel].mean()/2)),pooled=float(np.sqrt(errors['pooled'][sel].mean()/2)),
                                   release=float(np.sqrt(errors['release'][sel].mean()/2)),oracle=float(np.sqrt(errors['oracle'][sel].mean()/2)))
        for pop,mask in [('late_defenders',late),('first_second_defenders',d&(t<=10)),('frame21plus_defenders',d&(t>=21)),('all_defenders',d),('all_rows',np.ones(len(d),bool))]:
            result=report['models'][proposal][pop];games=rows.game_id[mask].to_numpy();ids,inverse=np.unique(games,return_inverse=True);counts=np.bincount(inverse)
            g=tables[(tables.proposal==proposal)&(tables.population==pop)].sort_values('game_id');np.testing.assert_array_equal(g.game_id,ids);np.testing.assert_array_equal(g.rows,counts)
            sel=np.random.default_rng(427).choice(len(g),size=(3000,len(g)));den=2*counts[sel].sum(1);sample={}
            for arm,e in errors.items():
                sums=np.bincount(inverse,weights=e[mask]);np.testing.assert_allclose(sums,g[arm],rtol=2e-14,atol=1e-13)
                np.testing.assert_allclose(np.sqrt(e[mask].mean()/2),result['rmse_yards'][arm],atol=2e-14,rtol=0);sample[arm]=sums[sel].sum(1)/den
            for pair,val in result['paired'].items():
                a,b=pair.split('_vs_');m=np.quantile(sample[b]-sample[a],[.025,.975]);r=np.quantile(np.sqrt(sample[b])-np.sqrt(sample[a]),[.025,.975]);np.testing.assert_allclose(m,val['mse_ci95'],atol=5e-14,rtol=0);np.testing.assert_allclose(r,val['rmse_ci95'],atol=5e-14,rtol=0);checks+=1
    return dict(raw_keys=len(rows),games=plays.game_id.nunique(),unique_play_labels=len(plays),all_receiver_predictions_common=True,
                original_train_coordinates_exact=True,independently_verified_paired_mse_and_rmse_intervals=checks,
                late_champion_rmse_by_actual_outcome=class_rmse,classification_paired_game_improvements=classifier_ci,result_sha256=sha(directory/'result.json'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',type=type(OUT),default=OUT/'screen');print(json.dumps(verify(parser.parse_args().run),indent=2,allow_nan=False))
