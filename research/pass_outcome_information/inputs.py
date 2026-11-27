"""Training-only raw release features and separate nflverse outcome labels."""
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT/'runtime/pass_outcome_information'
ORIGINS = ROOT/'runtime/origin_innovation/extraction'
PBP = OUT/'play_by_play_2023.parquet'
ASSET = 'ab6f14df1fc22df403a57a9dabe6a58b464d0bb5969152e3a3758782f9f56a8d'
PROTOCOL = '95b09e17f1382fb75c360b19b965a69d43eb07b6e14228f6f6467aa4129f0247'
FOLD_SHA = '98241cec96b2682331b1e08642dd6774e43dc30ef57987145dd2dc1afa6d4eb0'
ORIGIN_SHA = '827e5006dcfe18f3bbcf87be9d5400348dc351722a22762c1d5dee22f40364ef'
SPLIT_SHA = 'c0c979e0572556c80ade0f72bff93551b122d3b1900e326a132ab0989d6ea48a'
PLAY = ['game_id','play_id']; TRACK = PLAY+['nfl_id']; KEY = TRACK+['frame_id']
CLASSES = ['completion','incompletion','interception']


def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def require(ok,text):
    if not ok: raise ValueError(text)


def checked(p,s):
    require(sha(p)==s,f'Unexpected checksum: {p}');return p


def write_json(p,x):
    with p.open('x') as f:f.write(json.dumps(x,indent=2,allow_nan=False)+'\n')


def roster():
    checked(HERE/'protocol.md',PROTOCOL)
    split=json.loads(checked(ROOT/'data/cache/leading_reference/split.json',SPLIT_SHA).read_bytes())
    tr=pd.DataFrame(split['training']).astype({'game_id':'int64','play_id':'int64'}).sort_values(PLAY,ignore_index=True)
    groups=json.loads(checked(ROOT/'research/proxy_targets/training_game_screen.json',FOLD_SHA).read_bytes())['folds']
    lookup={g:i for i,gs in enumerate(groups) for g in gs};tr['fold']=tr.game_id.map(lookup)
    require(len(tr)==12544 and not tr.duplicated(PLAY).any() and set(tr.week)==set(range(1,17)) and set(tr.game_id)==set(lookup) and [len(gs) for gs in groups]==[48]*5,'Training fold mismatch')
    return tr,json.loads(checked(ORIGINS/'manifest.json',ORIGIN_SHA).read_bytes())


def outcomes(plays):
    require(set(plays.week)==set(range(1,17)), 'Use training games only')
    fields=['complete_pass','incomplete_pass','interception']; filters=[('season','=',2023),('season_type','=','REG'),('week','<=',16),('old_game_id','in',plays.game_id.astype(str).unique().tolist())]
    pb=pd.read_parquet(checked(PBP,ASSET),columns=['old_game_id','game_id','play_id','week','season','season_type','pass_attempt']+fields,filters=filters)
    pb=pb.rename(columns={'game_id':'modern','old_game_id':'game_id','week':'pb_week'});pb.game_id=pb.game_id.astype('int64')
    require((pb.play_id==np.floor(pb.play_id)).all(),'Invalid play keys');pb.play_id=pb.play_id.astype('int64')
    pb=pb.merge(plays[PLAY],on=PLAY,how='inner',validate='many_to_one')
    duplicates=pb.duplicated(PLAY,keep=False);duplicate_keys=len(pb.loc[duplicates,PLAY].drop_duplicates())
    joined=plays.merge(pb[~duplicates],on=PLAY,how='left',validate='one_to_one',sort=False,indicator=True)
    match=joined._merge.eq('both');j=joined[match]
    require(j.week.eq(j.pb_week).all() and j.season.eq(2023).all() and j.season_type.eq('REG').all() and j.groupby('modern').game_id.nunique().eq(1).all() and j.groupby('game_id').modern.nunique().eq(1).all(),'Game, season or week mismatch')
    modern_week=j.modern.str.extract(r'^2023_(\d\d)_[A-Z0-9]+_[A-Z0-9]+$')[0];require(modern_week.notna().all() and np.array_equal(modern_week.astype(int),j.week),'Modern game identity mismatch')
    c,i,t=[joined[k].eq(1).to_numpy() for k in fields];valid=joined[fields].isin([0,1]).all(axis=1)&joined.pass_attempt.eq(1)
    code=np.select([valid&t&~c,valid&c&~i&~t,valid&i&~c&~t],[2,0,1],default=-1)
    return code,dict(unique_matches=int(match.sum()),unmatched_or_duplicate=int((~match).sum()),duplicate_keys=duplicate_keys,
                     flag_overlaps=int(((c.astype(int)+i+t)>1).sum()),unknown=int((code<0).sum()),by_class={k:int((code==a).sum()) for a,k in enumerate(CLASSES)})


def observed_week(week,plays,hashes):
    path=ROOT/f'data/raw/train/input_2023_w{week:02d}.csv';blob=path.read_bytes();require(hashlib.sha256(blob).hexdigest()==hashes[path.name],'Wrong training histories')
    cols=KEY+['player_role','player_to_predict','num_frames_output','x','y','s','a','dir','o','play_direction','ball_land_x','ball_land_y','absolute_yardline_number']
    f=pd.read_csv(io.BytesIO(blob),usecols=cols).merge(plays[PLAY],on=PLAY,validate='many_to_one').sort_values(KEY,ignore_index=True)
    require(not f.duplicated(KEY).any(),'Duplicate player/frame observations')
    latest=f.groupby(PLAY).frame_id.transform('max');cut=f[f.frame_id.ge(latest-3)].groupby(TRACK,sort=False);first,last=cut.first(),cut.last()
    n=last.frame_id-first.frame_id;require((n+1).equals(cut.size()) and n.between(0,3).all(),'Gapped release observations')
    for a in 'xy':last['v'+a]=np.where(n>0,(last[a]-first[a])/(.1*n.clip(lower=1)),0.)
    last=last.reset_index();rx=last[last.player_role.eq('Targeted Receiver')].set_index(PLAY).sort_index();qb=last[last.player_role.eq('Passer')].set_index(PLAY).reindex(rx.index)
    require(rx.index.is_unique and len(rx)==len(plays) and rx.player_to_predict.all() and qb.nfl_id.notna().all(),'Missing release actor')
    d=last[last.player_role.eq('Defensive Coverage')].copy();di=rx.index.get_indexer(pd.MultiIndex.from_frame(d[PLAY]));require((di>=0).all(),'Unknown coverage play')
    r=rx[['x','y']].to_numpy();q=qb[['x','y']].to_numpy();b=rx[['ball_land_x','ball_land_y']].to_numpy();v=rx[['vx','vy']].to_numpy();qv=qb[['vx','vy']].to_numpy()
    attack=np.where(rx.play_direction.eq('right'),1.,-1.);sy=np.sign(b[:,1]-r[:,1]);sign=np.column_stack((attack,np.where(sy==0,attack,sy)))
    h=rx.num_frames_output.to_numpy()/10.;dd=d[['x','y']].to_numpy();dv=d[['vx','vy']].to_numpy();rp=r+h[:,None]*v;dp=dd+h[di,None]*dv
    features={};norm=lambda a:np.linalg.norm(a,axis=-1)
    def vec(k,a):features[k+'_x'],features[k+'_y']=(a*sign).T
    vec('pass',b-q);vec('receiver_from_qb',r-q);vec('ball_from_rx',b-r);vec('ball_from_rx_cv',b-rp);vec('receiver_v',v);vec('passer_v',qv)
    field=np.array([120.,53.3]);field_xy=np.where(sign>0,r,field-r);features['receiver_field_x'],features['receiver_field_y']=field_xy.T
    features.update(flight_seconds=h,pass_length=norm(b-q),rx_to_ball=norm(b-r),rx_cv_to_ball=norm(b-rp),rx_speed=rx.s.to_numpy(),rx_acceleration=rx.a.to_numpy(),
                    passer_speed=qb.s.to_numpy(),passer_acceleration=qb.a.to_numpy(),yardline=np.where(attack>0,rx.absolute_yardline_number,120-rx.absolute_yardline_number),
                    observed_defenders=np.bincount(di,minlength=len(rx)),requested_defenders=np.bincount(di,weights=d.player_to_predict.to_numpy(int),minlength=len(rx)))
    for name,gap,endpoint in [('near_receiver',dd-r[di],False),('near_landing',dd-b[di],False),('near_rx_cv',dp-rp[di],True),('near_ball_cv',dp-b[di],True)]:
        dist=norm(gap);tab=pd.DataFrame(dict(play=di,dist=dist,slot=np.arange(len(di)),id=d.nfl_id)).sort_values(['play','dist','id'])
        order=tab.drop_duplicates('play').set_index('play').reindex(np.arange(len(rx)));ok=order.slot.notna().to_numpy();j=order.slot.fillna(0).to_numpy(int)
        vec(name+'_offset',np.where(ok[:,None],gap[j],0.));vec(name+'_v',np.where(ok[:,None],dv[j],0.));features[name+'_distance']=np.where(ok,dist[j],0.)
        features[name+'_within3']=np.bincount(di,weights=(dist<=3),minlength=len(rx));features[name+'_within5']=np.bincount(di,weights=(dist<=5),minlength=len(rx))
    per_play=pd.DataFrame(features,index=rx.index).reset_index();require(np.isfinite(per_play.drop(columns=PLAY)).all().all(),'Nonfinite classifier features')
    return per_play,last.loc[last.player_to_predict,TRACK+['player_role','x','y','vx','vy','ball_land_x','ball_land_y','num_frames_output','play_direction']]


def data():
    plays,m=roster();code,coverage=outcomes(plays);parts=[];tracks=[]
    for week,g in plays.groupby('week'):
        a,b=observed_week(week,g,m['raw_sha256']);parts.append(a);tracks.append(b)
        if week%4==0:print('Verified release weeks 1 through',week,flush=True)
    x=plays[PLAY].merge(pd.concat(parts),on=PLAY,validate='one_to_one',how='left',sort=False).drop(columns=PLAY)
    trace=pd.concat(tracks,ignore_index=True).sort_values(TRACK,ignore_index=True)
    proposal=pd.read_parquet(checked(ORIGINS/'train_features.parquet',m['artifacts']['train_features.parquet']),columns=KEY+['week','horizon','play_direction','player_role','release_x','release_y','pred_x','pred_y']).sort_values(KEY,ignore_index=True)
    labels=pd.read_parquet(checked(ORIGINS/'train_labels.parquet',m['artifacts']['train_labels.parquet'])).sort_values(KEY,ignore_index=True)
    require(proposal[KEY].equals(labels[KEY]) and set(proposal.week)==set(range(1,17)) and len(labels)==498849,'Wrong training outcome keys')
    meta=proposal[proposal.frame_id.eq(1)].reset_index(drop=True);h=trace.num_frames_output.to_numpy(int);rowt=np.repeat(np.arange(len(meta)),h);clock=proposal.frame_id.to_numpy(int)
    require(trace[TRACK].equals(meta[TRACK]) and np.array_equal(trace[['x','y']],meta[['release_x','release_y']]) and np.array_equal(meta.horizon,h) and np.array_equal(trace.player_role,meta.player_role)
            and np.array_equal(meta.play_direction,trace.play_direction) and np.array_equal(proposal[TRACK],trace[TRACK].to_numpy()[rowt]) and np.array_equal(clock,np.arange(len(labels))-np.repeat(h.cumsum()-h,h)+1),'Mismatch in release track identity')
    pi=pd.MultiIndex.from_frame(plays[PLAY]).get_indexer(pd.MultiIndex.from_frame(trace[PLAY]));require((pi>=0).all(),'Unknown training play')
    return plays,code,coverage,x,trace,pi,rowt,clock,labels[['x','y']].to_numpy(),proposal[['pred_x','pred_y']].to_numpy(),m
