"""Score complete original-coordinate predictions only after the two heads have been frozen."""
import json
import numpy as np
import pandas as pd

from extract import HERE,ROOT,RUN,FROZEN,ORIGINAL,CPU_ARCHIVE,PAST,original,pinned,sha,write_json
from serving import KEY


def score():
    prior=original(); old=json.loads((ORIGINAL/'result.json').read_bytes()); receipt=json.loads((HERE/'fit_receipt.json').read_bytes())
    if receipt['protocol_sha256']!=FROZEN: raise ValueError('Wrong protocol')
    pinned(RUN/'forecasts.parquet',receipt['forecasts_sha256']);pinned(PAST,old['predictions_sha256']);pinned(CPU_ARCHIVE,prior.PRED)
    pred=pd.read_parquet(RUN/'forecasts.parquet');arch=pd.read_parquet(PAST).sort_values(KEY).reset_index(drop=True)
    independent=pd.read_parquet(CPU_ARCHIVE).sort_values(KEY).reset_index(drop=True); independent[KEY]=independent[KEY].astype('int64');independent=independent.sort_values(KEY).reset_index(drop=True)
    cache=ROOT/'data/cache/leading_reference';s=json.loads((cache/'split.json').read_bytes());m=json.loads((cache/'manifest.json').read_bytes())
    raw,hashes=prior.read_raw(ROOT/'data/raw/train',pd.DataFrame(s['validation']).astype({'game_id':'int64','play_id':'int64'}),m['dataset_files'],False)
    for other in (raw,arch,independent):
        if len(pred)!=62758 or pred.game_id.nunique()!=32 or pred.duplicated(KEY).any() or not pred[KEY].equals(other[KEY]): raise ValueError('Original key universe differs')
    truth=raw[['x','y']].to_numpy();np.testing.assert_array_equal(truth,arch[['x','y']]);mask=pred.defender.to_numpy();step=pred.frame_id.to_numpy()
    scores={};errors={}
    for arm in ('champion','ordinary','formation'):
        xy=pred[[arm+'_x',arm+'_y']].to_numpy();errors[arm]=prior.squared_errors(xy-truth)
        np.testing.assert_array_equal(xy[~mask],pred.loc[~mask,['champion_x','champion_y']].to_numpy())
    parity={}
    for new,previous in [('champion','base'),('ordinary','without_request_set')]:
        delta=pred[[new+'_x',new+'_y']].to_numpy()-arch[[previous+'_x',previous+'_y']].to_numpy()
        parity[new]=dict(differing_coordinates=int(np.count_nonzero(delta)),maximum_absolute_difference_yards=float(np.abs(delta).max()))
    cpu_diff=float(np.abs(pred[['champion_x','champion_y']].to_numpy()-independent[['pred_x','pred_y']].to_numpy()).max())
    if cpu_diff>2e-4: raise ValueError('Official final archive differs beyond established CPU replay tolerance')
    selections={'all':np.ones_like(mask),'defenders':mask,'receivers':~mask}
    for name,window in [('frames_1_5',step<=5),('frames_6_10',(step>=6)&(step<=10)),('frames_11_plus',step>10)]:
        selections['all_'+name]=window;selections['defender_'+name]=mask & window
    for week in (17,18):selections['week_'+str(week)]=raw.week.eq(week).to_numpy()
    game_table=pd.DataFrame(errors).assign(game_id=pred.game_id,week=raw.week,rows=1).groupby(['game_id','week']).sum()
    game_table.to_csv(HERE/'games.csv',float_format='%.17g')
    for name,selected in selections.items():
        games=pred.game_id.to_numpy()[selected]; entry=dict(rows=int(selected.sum()),rmse_yards={k:prior.pooled_rmse(e[selected]) for k,e in errors.items()},pairs={})
        for a,b in [('formation','ordinary'),('formation','champion'),('ordinary','champion')]:
            first,second=errors[a][selected],errors[b][selected];cl=prior.paired_game_bootstrap(first,second,games,resamples=2000,seed=0)
            delta=pd.Series(second-first).groupby(games).sum();cl.update(games_won=int((delta>0).sum()),games_lost=int((delta<0).sum()),games_tied=int((delta==0).sum()))
            entry['pairs'][a+'_vs_'+b]=cl
        scores[name]=entry
    for new,old_arm in [('champion','champion'),('ordinary','without_request_set')]:
        parity[new]['pooled_rmse_difference_yards']=scores['all']['rmse_yards'][new]-old['scores'][old_arm]['pooled']
    primary=scores['all']['pairs'];passes=primary['formation_vs_champion']['improvement_yards']>=.005 and primary['formation_vs_ordinary']['improvement_yards']>0
    result=dict(protocol_sha256=FROZEN,scores=scores,practical_gate_passed=bool(passes),formation_increment_positive_lower_bound=bool(primary['formation_vs_ordinary']['ci95_low_yards']>0),
               replay_vs_request_context=parity,maximum_champion_difference_vs_final_archive_yards=cpu_diff,
               source_sha256=dict(forecasts=receipt['forecasts_sha256'],prior_archive=old['predictions_sha256'],champion_archive=prior.PRED,raw_targets=hashes,
                                  scoring_code=sha(HERE/'score.py'),prior_game_scorer=sha(ROOT/'scripts/analyze_leading.py'),fit_receipt=sha(HERE/'fit_receipt.json'),game_sums=sha(HERE/'games.csv')))
    write_json(HERE/'result.json',result); print(json.dumps(dict(primary=scores['all'],parity=parity,gate=passes),indent=2),flush=True)


if __name__=='__main__':score()
