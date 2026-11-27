"""Independently verify training-pair geometry and rescore sealed forecasts from raw CSVs."""
import hashlib
import json
import os
from pathlib import Path

allowed=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,allowed[-8:-4] if len(allowed)>=8 else allowed[:4])
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'runtime/vicinal_trajectories'
PLAY=['game_id','play_id'];TRACK=PLAY+['nfl_id'];KEY=TRACK+['frame_id']


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def require(ok,msg):
    if not ok:raise ValueError(msg)


def pair_audit(frame,fit):
    manifest=json.loads((ROOT/'runtime/origin_innovation/extraction/manifest.json').read_bytes())
    split=ROOT/'data/cache/leading_reference/split.json'
    require(sha(split)=='c0c979e0572556c80ade0f72bff93551b122d3b1900e326a132ab0989d6ea48a','Roster hash mismatch')
    roster=pd.DataFrame(json.loads(split.read_bytes())['training']).astype({'game_id':int,'play_id':int})
    tracks=[]
    for w,g in roster.groupby('week'):
        name=f'input_2023_w{w:02d}.csv';path=ROOT/'data/raw/train'/name
        require(sha(path)==manifest['raw_sha256'][name],'Raw training input differs')
        f=pd.read_csv(path,usecols=KEY+['player_to_predict','player_role','play_direction','num_frames_output','ball_land_x','ball_land_y','x','y'])
        f=f.merge(g[PLAY],on=PLAY,validate='many_to_one').sort_values(KEY)
        require(not f.duplicated(KEY).any(),'Duplicate source history row')
        # The frozen source stores direction-unified tracking and the supplied landing point as float32.
        left=f.play_direction.eq('left').to_numpy()[:,None];field=np.array([120.,53.3])
        for cols in (['x','y'],['ball_land_x','ball_land_y']):
            raw=f[cols].to_numpy();f[cols]=np.where(left,field-raw,raw).astype(np.float32).astype(float)
        last=f.groupby(TRACK,sort=False).tail(1).copy();first=f.groupby(TRACK).frame_id.transform('min')
        prev=f[f.frame_id.eq(np.maximum(first,f.groupby(TRACK).frame_id.transform('max')-3))]
        q=last[last.player_role.eq('Passer')][PLAY+['x','y']].rename(columns={'x':'qx','y':'qy'})
        t=last[last.player_to_predict].merge(prev[KEY+['x','y']],on=TRACK,validate='one_to_one',suffixes=('','_prev')).merge(q,on=PLAY,validate='many_to_one')
        for c in 'xy':
            t['v'+c]=(t[c]-t[c+'_prev'])/(.1*(t.frame_id-t.frame_id_prev))
            t['flight_'+c]=t['ball_land_'+c]-t['q'+c];t['gap_'+c]=t['ball_land_'+c]-t[c]
        t['side']=np.where(t.flight_y>1,1,np.where(t.flight_y< -1,-1,0));t['week']=w;tracks.append(t)
    t=pd.concat(tracks).set_index(TRACK,verify_integrity=True);seen=[];sides={}
    for side in ['anchor','donor']:
        key=pd.MultiIndex.from_arrays([frame[side+'_'+c] for c in TRACK],names=TRACK)
        rows=t.loc[key];seen.extend(key.tolist());sides[side]=rows
        for a,b in [('side','side'),('week','week'),('player_role','player_role'),('horizon','num_frames_output')]:
            np.testing.assert_array_equal(frame[side+'_'+a],rows[b])
    require(len(t)==40981 and len(seen)==len(set(seen))==2*fit['pair_count'] and len(t)-len(seen)==fit['fallback_tracks'] and
            frame.anchor_game_id.ne(frame.donor_game_id).all(),'Repeated donor, wrong fallback or same-game pair')
    for col in ['side','horizon','player_role']:np.testing.assert_array_equal(frame['anchor_'+col],frame['donor_'+col])
    for col,cols,cap in [('velocity_gap',['vx','vy'],2.5),('flight_gap',['flight_x','flight_y'],8.),('landing_gap',['gap_x','gap_y'],6.)]:
        actual=np.linalg.norm(sides['anchor'][cols].to_numpy()-sides['donor'][cols].to_numpy(),axis=1)
        np.testing.assert_allclose(actual,frame[col],atol=1e-9,rtol=0);require((actual<=cap).all(),'Physical matching threshold failed')
    return len(t)


def main():
    path=OUT/'evaluation/result.json';result=json.loads(path.read_bytes());fit=result['fit'];pairs=OUT/'fit/pairs.parquet'
    require(sha(pairs)==fit['pair_sha256'],'Donor manifest changed');p=pd.read_parquet(pairs);tracks=pair_audit(p,fit)
    for arm in ['native','interpolated']:
        item=fit['fits'][arm];require(item['state_sha256']==sha(OUT/'fit'/(arm+'.pt')) and all(v['both_view_rows']==997698 for v in item['per_pass']),
                                     'State or training exposure mismatch')
    path_pred=OUT/'evaluation/forecasts.parquet';require(sha(path_pred)==result['forecasts_sha256'],'Forecast seal changed')
    f=pd.read_parquet(path_pred).sort_values(KEY).reset_index(drop=True);parts=[]
    for w in (17,18):
        name=f'data/raw/train/output_2023_w{w}.csv';require(sha(ROOT/name)==result['raw_sha256'][name],'Dev CSV hash mismatch')
        parts.append(pd.read_csv(ROOT/name,usecols=KEY+['x','y']).assign(week=w))
    truth=pd.concat(parts).sort_values(KEY).reset_index(drop=True);require(not truth.duplicated(KEY).any() and len(f)==62758 and
        truth[KEY+['week']].equals(f[KEY+['week']]) and not set(f.game_id)&(set(p.anchor_game_id)|set(p.donor_game_id)), 'Wrong forecast keys, overlap with donors or wrong week')
    errors={arm:np.square(f[[arm+'_x',arm+'_y']].to_numpy()-truth[['x','y']].to_numpy()).mean(1) for arm in ('native','interpolated','champion')}
    games=pd.DataFrame(dict(game=f.game_id,n=1,**errors)).groupby('game').sum();idx=np.random.default_rng(0).choice(len(games),size=(2000,len(games)),replace=True)
    den=games.n.to_numpy()[idx].sum(1);diffs=[]
    for a,e in errors.items():diffs.append(abs(np.sqrt(e.mean())-result['full_scores_yards']['all'][a]))
    for name,v in result['paired_gains'].items():
        a,b=name.split('_vs_');diff=np.sqrt(games[b].to_numpy()[idx].sum(1)/den)-np.sqrt(games[a].to_numpy()[idx].sum(1)/den)
        diffs.extend(abs(np.quantile(diff,[.025,.975])-[v['ci95_low_yards'],v['ci95_high_yards']]))
        diffs.append(abs(np.sqrt(errors[b].mean())-np.sqrt(errors[a].mean())-v['improvement_yards']))
        require((games[a]<games[b]).sum()==v['wins'] and (games[a]==games[b]).sum()==v['ties'],'Game-win count differs')
    require(max(diffs)<1e-12,'Independent RMSE/CI mismatch')
    print(json.dumps(dict(verified_train_tracks=tracks,verified_cross_game_pairs=len(p),no_development_donors=True,
                          role_horizon_pass_side_and_motion_thresholds_verified=True,raw_dev_rows=len(f),raw_dev_games=len(games),
                          max_rmse_gain_or_ci_difference_yards=max(diffs),result_sha256=sha(path),verifier_sha256=sha(Path(__file__))),indent=2))


if __name__=='__main__':main()
