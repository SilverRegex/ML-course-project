"""Score the frozen predictions on independently read original requests and state outcomes."""
import io
import json
import sys
import numpy as np
import pandas as pd
from data import HERE,ROOT,RUN,KEY,check,sha,write,trajectories,state_targets
sys.path.insert(0,str(ROOT/'scripts'))
from analyze_leading import paired_game_bootstrap,pooled_rmse,squared_errors


def uncertainty(e1,e0,game,root):
    good=np.isfinite(e1)&np.isfinite(e0); a=e1[good];b=e0[good];g=game[good]; s=pd.DataFrame({'a':a,'b':b,'n':1,'g':g}).groupby('g').sum()
    ix=np.random.default_rng(0).integers(0,len(s),size=(2000,len(s)));n=s.n.to_numpy()[ix].sum(1);first=s.a.to_numpy()[ix].sum(1)/n;second=s.b.to_numpy()[ix].sum(1)/n
    gain=(np.sqrt(second)-np.sqrt(first)) if root else second-first
    return dict(improvement=float((np.sqrt(b.mean())-np.sqrt(a.mean())) if root else b.mean()-a.mean()),ci95=np.quantile(gain,[.025,.975]).tolist(),games=len(s))


def score():
    fits=json.loads((HERE/'fits.json').read_bytes());p=RUN/'predictions.parquet';check(p,fits['forecasts_sha256']);pred=pd.read_parquet(p)
    source=ROOT/'data/cache/leading_reference/manifest.json';check(source,'cd12c663f1a9205544bf151e216eb9c0fd4829ac033c6c1fcf2d9ddb7e4c1d45');files={r['path']:r['sha256'] for r in json.loads(source.read_bytes())['dataset_files']};raw=[];sources={}
    for w in (17,18):
        f=f'data/raw/train/output_2023_w{w:02d}.csv';path=ROOT/f;check(path,files[f]);sources[f]=files[f];raw.append(pd.read_csv(path,usecols=KEY+['x','y'],float_precision='round_trip').assign(week=w))
    raw=pd.concat(raw,ignore_index=True);n=len(raw)
    for table in (raw,pred):
        if len(table)!=62758 or table.duplicated(KEY).any() or table.game_id.nunique()!=32:raise ValueError('Unexpected prediction or label universe')
    # Matching the entire sorted key set first prevents silent subset scoring.
    pd.testing.assert_frame_equal(pred[KEY].sort_values(KEY).reset_index(drop=True),raw[KEY].sort_values(KEY).reset_index(drop=True));tab=pred.merge(raw,on=KEY,sort=False,validate='one_to_one');truth=tab[['x','y']].to_numpy();arms=('champion','positions','motion','full');errors={a:squared_errors(tab[[a+'_x',a+'_y']].to_numpy()-truth) for a in arms}
    mask=tab.defender.to_numpy();step=tab.frame_id.to_numpy();week=tab.week.to_numpy();games=tab.game_id.to_numpy();pairs=[('full','positions'),('full','motion'),('motion','positions')]+[(a,'champion') for a in arms[1:]]
    pre={'all':np.ones(n,dtype=bool),'defenders':mask,'late_defenders':mask&(step>10),'receivers':~mask,'frames_1_4':step<=4,'frames_5_plus':step>=5,'week17':week==17,'week18':week==18};scores={}
    for name,sl in pre.items():
        stats={}
        for a,b in pairs:
            val=paired_game_bootstrap(errors[a][sl],errors[b][sl],games[sl],2000,0);delta=pd.Series(errors[b][sl]-errors[a][sl]).groupby(games[sl]).sum();val['games_won']=int((delta>0).sum());stats[a+'_vs_'+b]=val
        scores[name]=dict(rows=int(sl.sum()),rmse_yards={a:pooled_rmse(e[sl]) for a,e in errors.items()},pairs=stats)
    meta=trajectories('validation');assert np.array_equal(meta['keys'][:,:4],pred[KEY]);y=state_targets(meta,truth);statefile=RUN/'states.parquet';check(statefile,fits['states_sha256']);st=pd.read_parquet(statefile);pd.testing.assert_frame_equal(st[KEY[:3]],pred.iloc[meta['starts']][KEY[:3]].reset_index(drop=True));gamest=st.game_id.to_numpy();state_scores={}
    for j,name in enumerate(('acc','turn','reliability')):
        good=np.isfinite(y[:,j]);loss={'training_constant':(fits['arms']['full']['train_state_means'][j]-y[:,j])**2}
        for arm in arms[1:]:loss[arm]=(st[arm+'_'+name].to_numpy()-y[:,j])**2
        state_scores[name]=dict(valid_tracks=int(good.sum()),scores={a:float(np.sqrt(v[good].mean()) if j!=2 else v[good].mean()) for a,v in loss.items()},
           paired_improvements={a+'_vs_'+b:uncertainty(loss[a],loss[b],gamest,j!=2) for a,b in [('full','positions'),('full','motion'),('motion','positions')]})
    sums=pd.DataFrame(errors).assign(game_id=games,rows=1).groupby('game_id').sum();sums.to_csv(HERE/'games.csv',float_format='%.17g')
    all_scores=scores['all']['pairs'];result=dict(rows=n,games=32,plays=tab[KEY[:2]].drop_duplicates().shape[0],state_scores=state_scores,scores=scores,
        practical_gate=bool(all_scores['full_vs_positions']['ci95_low_yards']>0 and all_scores['full_vs_champion']['improvement_yards']>=.005),
        scalar_acceleration_positive_lower_bound=bool(all_scores['full_vs_motion']['ci95_low_yards']>0),raw_targets_sha256=sources,fit_receipt_sha256=sha(HERE/'fits.json'),
        scoring_source_sha256=sha(HERE/'score.py'),game_sums_sha256=sha(HERE/'games.csv'))
    write(HERE/'result.json',result);print(json.dumps({'rmse':scores['all']['rmse_yards'],'paired':{k:all_scores[k] for k in ('full_vs_positions','full_vs_motion','full_vs_champion')},'late':scores['late_defenders']['rmse_yards'],'state':{k:v['scores'] for k,v in state_scores.items()}},indent=2))


if __name__=='__main__':score()
