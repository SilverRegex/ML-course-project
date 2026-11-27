"""Construct release-only covariates and independently keyed raw training endpoints."""
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
KEY = ['game_id','play_id','nfl_id']
SPLIT_HASH = 'c0c979e0572556c80ade0f72bff93551b122d3b1900e326a132ab0989d6ea48a'
MANIFEST_HASH = 'cd12c663f1a9205544bf151e216eb9c0fd4829ac033c6c1fcf2d9ddb7e4c1d45'
FOLDS_HASH = '98241cec96b2682331b1e08642dd6774e43dc30ef57987145dd2dc1afa6d4eb0'


def checked(path, checksum):
    payload = (ROOT/path).read_bytes()
    if hashlib.sha256(payload).hexdigest() != checksum:
        raise ValueError(f'Unexpected bytes: {path}')
    return payload


def features(defender, receiver, ball, horizon, attack, motion):
    """Inputs are pre-release only. Right-aligned positions [tracks,time,2], left padding NaN."""
    base, old = {}, {}
    n, t, _ = defender.shape
    count = np.isfinite(defender[:,:,0]).sum(1)
    if not np.array_equal(np.isfinite(defender), np.isfinite(receiver)) or (count<4).any():
        raise ValueError('Defender and receiver history clocks do not align')
    sy = np.sign(ball[:,1]-defender[:,-1,1]); sy = np.where(sy==0, attack, sy)
    sign = np.column_stack((attack, sy))
    def put(table, name, vector):
        table[name+'_x'], table[name+'_y'] = vector.T
    def norm(a): return np.linalg.norm(a,axis=-1)
    def summary(table,name,xy):
        # Leading unavailable rows stay NaN. Valid points form a suffix of this window.
        valid = np.isfinite(xy[:,:,0]); k = valid.sum(axis=1); has=k>0
        if xy.shape[1] == 0:
            xy = np.full((n,1,2),np.nan)
        first = xy[np.arange(n), np.maximum(0, xy.shape[1]-k).clip(max=xy.shape[1]-1)]
        last = xy[:,-1]; delta = last-first
        mean = np.nansum(xy,axis=1)/np.maximum(1,k[:,None]); mean[~has]=np.nan
        step = np.diff(xy,axis=1); path = np.nansum(norm(step),axis=1); path[~has]=np.nan
        elapsed = np.where(k>1,(k-1)*.1,np.nan)
        put(table,name+'_first',first); put(table,name+'_last',last); put(table,name+'_mean',mean)
        put(table,name+'_velocity',delta/elapsed[:,None]); table[name+'_path']=path
        table[name+'_speed']=path/elapsed
        table[name+'_straightness']=norm(delta)/np.where(path>1e-8,path,np.nan)
        table[name+'_turn_excess']=path-norm(delta)
        return first,last,mean
    base['observations']=count; base['requested_horizon']=horizon
    d0,r0=defender[:,-1],receiver[:,-1]
    d=(defender-d0[:,None])*sign[:,None]; r=(receiver-r0[:,None])*sign[:,None]
    rx=(r0-d0)*sign; landing=(ball-d0)*sign
    for name,absolute in [('defender',d0),('receiver',r0),('ball',ball)]:
        put(base,name+'_field',np.where(sign>0,absolute,np.array([120.,53.3])-absolute))
    for name,v in [('receiver_gap',rx),('ball_gap',landing),('receiver_ball_gap',landing-rx)]:
        put(base,name,v);base[name+'_distance']=norm(v)
    for name,xy,tracking in [('defender',d,motion[:,0]),('receiver',r,motion[:,1])]:
        for lag in range(1,20):
            pos=xy[:,-1-lag] if lag<t else np.full((n,2),np.nan)
            put(base,f'{name}_lag{lag}',pos)
        for window in (4,10,20):
            summary(base,f'{name}_recent{window}',xy[:,-window:])
        base[name+'_tracking_speed']=tracking[:,0];base[name+'_tracking_acceleration']=tracking[:,1]
        for j,label in [(2,'velocity'),(3,'facing')]:
            angle=np.deg2rad(tracking[:,j]); v=np.column_stack((np.sin(angle),np.cos(angle)))*sign
            put(base,name+'_tracking_'+label,v*(tracking[:,0:1] if j==2 else 1.))
    dv=-d[:,-4]/.3; rv=-r[:,-4]/.3
    for s in (1.5,2.):
        for label,vec in [('receiver',rx+(rv-dv)*s),('ball',landing-dv*s),('receiver_ball',landing-rx-rv*s)]:
            put(base,f'{label}_inertial_{s}',vec); base[f'{label}_distance_{s}']=norm(vec)
    for label,sl in [('whole',slice(None,-20)),('last10',slice(-30,-20))]:
        for name,xy in [('defender',d),('receiver',r),('separation',rx[:,None]+r-d)]:
            first,last,mean=summary(old,f'older_{label}_{name}',xy[:,sl])
            if name=='separation':
                old[f'older_{label}_initial_separation']=norm(first)
                old[f'older_{label}_end_separation']=norm(last)
                old[f'older_{label}_mean_separation_vector_length']=norm(mean)
    if any(np.isinf(v).any() for v in (*base.values(),*old.values())):
        raise ValueError('Infinite feature')
    return pd.DataFrame(base),pd.DataFrame(old),sign,(d0-defender[:,-4])/.3


def week_table(item, hashes):
    week, plays=item
    def load(kind, extra):
        name=f'data/raw/train/{kind}_2023_w{week:02d}.csv'
        raw=pd.read_csv(io.BytesIO(checked(name,hashes[name])),usecols=KEY+['frame_id','x','y']+extra,float_precision='round_trip')
        raw=raw.merge(plays[KEY[:2]],on=KEY[:2],validate='many_to_one')
        if raw.duplicated(KEY+['frame_id']).any() or len(raw[KEY[:2]].drop_duplicates())!=len(plays):
            raise ValueError(f'Unexpected keys in {name}')
        return raw
    a=load('input',['player_role','player_to_predict','num_frames_output','ball_land_x','ball_land_y','play_direction','s','a','dir','o'])
    b=load('output',[])
    a['lag']=a.groupby(KEY[:2]).frame_id.transform('max')-a.frame_id
    last=a[a.lag.eq(0)].copy(); defenders=last[last.player_to_predict & last.player_role.eq('Defensive Coverage')]
    wanted=last[last.player_to_predict][KEY+['num_frames_output']].merge(b.groupby(KEY).frame_id.agg(['max','size']).reset_index(),on=KEY,how='outer',validate='one_to_one',indicator=True)
    if not (wanted._merge.eq('both') & wanted.num_frames_output.eq(wanted['max']) & wanted['max'].eq(wanted['size'])).all() or b.frame_id.min()!=1:
        raise ValueError('Input request and observed training targets differ')
    cohort=defenders[defenders.num_frames_output.ge(15)].copy()
    rec=last[last.player_role.eq('Targeted Receiver')][KEY].rename(columns={'nfl_id':'receiver_id'})
    cohort=cohort.merge(rec,on=KEY[:2],how='left',validate='many_to_one'); before=len(cohort)
    cohort=cohort.dropna(subset=['receiver_id']).reset_index(drop=True); cohort['receiver_id']=cohort.receiver_id.astype('int64')
    relevant=pd.concat([cohort[KEY],cohort[KEY[:2]+['receiver_id']].rename(columns={'receiver_id':'nfl_id'})]).drop_duplicates().reset_index(drop=True)
    relevant['slot']=np.arange(len(relevant)); rows=a.merge(relevant,on=KEY,validate='many_to_one')
    maxlag=rows.groupby('slot').lag.agg(['max','size']); expected=(maxlag['max']+1)
    if not expected.equals(maxlag['size']): raise ValueError('Gapped observation history')
    xy=np.full((len(relevant),1+rows.lag.max(),2),np.nan);xy[rows.slot,-1-rows.lag]=rows[['x','y']]
    release=rows[rows.lag.eq(0)].sort_values('slot'); motion=release[['s','a','dir','o']].to_numpy()
    cohort=cohort.merge(relevant,on=KEY,validate='one_to_one').merge(relevant.rename(columns={'nfl_id':'receiver_id','slot':'rx_slot'}),on=KEY[:2]+['receiver_id'],validate='many_to_one')
    cohort=cohort[cohort.slot.map(maxlag['size']).ge(4)].reset_index(drop=True)
    dslots=cohort.slot.to_numpy(); rslots=cohort.rx_slot.to_numpy(); direction=cohort.play_direction
    if not direction.isin(['left','right']).all(): raise ValueError('Unknown attack direction')
    base,old,sign,raw_velocity=features(xy[dslots],xy[rslots],cohort[['ball_land_x','ball_land_y']].to_numpy(),cohort.num_frames_output.to_numpy(),np.where(direction.eq('left'),-1,1),np.stack((motion[dslots],motion[rslots]),axis=1))
    meta=cohort[KEY+['num_frames_output']].copy(); meta['week']=week; meta['observations']=base.observations.to_numpy()
    for j,axis in enumerate('xy'):
        meta['sign_'+axis]=sign[:,j]; meta['release_'+axis]=xy[dslots,-1,j];meta['velocity_'+axis]=raw_velocity[:,j]
    # Supervision joins after all features have been finalized. No output field enters features().
    for endpoint in (15,20):
        y=b[b.frame_id.eq(endpoint)][KEY+['x','y']].rename(columns={axis:f'truth_{endpoint}_{axis}' for axis in 'xy'})
        meta=meta.merge(y,on=KEY,how='left',validate='one_to_one',sort=False)
        for axis in 'xy':
            if not np.array_equal(np.isfinite(meta[f'truth_{endpoint}_{axis}']),meta.num_frames_output.ge(endpoint)):
                raise ValueError('Missing or extra endpoint label')
    coverage=dict(week=int(week),retained_plays=len(plays),requested_defenders=len(defenders),reaching_15=before,eligible_15=len(meta),reaching_20=int(defenders.num_frames_output.ge(20).sum()),eligible_20=int(meta.num_frames_output.ge(20).sum()))
    return meta,base,old,coverage


def tables():
    split='data/cache/leading_reference/split.json'; manifest='data/cache/leading_reference/manifest.json'; receipt='research/proxy_targets/training_game_screen.json'
    m=json.loads(checked(manifest,MANIFEST_HASH)); hashes={v['path']:v['sha256'] for v in m['dataset_files']}
    train=pd.DataFrame(json.loads(checked(split,SPLIT_HASH))['training']).astype({'game_id':'int64','play_id':'int64'})
    folds=json.loads(checked(receipt,FOLDS_HASH))['folds']; flat=sum(folds,[])
    if (len(train)!=12544 or set(train.week)!=set(range(1,17)) or train.duplicated(KEY[:2]).any() or
        len(set(flat))!=len(flat) or set(flat)!=set(train.game_id) or [len(f) for f in folds]!=[48]*5):
        raise ValueError('Unexpected training roster or game folds')
    with ThreadPoolExecutor(4) as pool:
        pieces=list(pool.map(lambda item:week_table(item,hashes),train.groupby('week')))
    meta,base,old=[pd.concat([p[i] for p in pieces],ignore_index=True) for i in range(3)]
    meta['fold']=meta.game_id.map({game:f for f,game_ids in enumerate(folds) for game in game_ids})
    if meta.duplicated(KEY).any() or meta.fold.isna().any() or base.isna().all(axis=1).any():raise ValueError('Invalid joined feature table')
    paths=[f'data/raw/train/{kind}_2023_w{w:02d}.csv' for w in range(1,17) for kind in ('input','output')]
    return meta,base,old,[p[3] for p in pieces], {**{p:hashes[p] for p in paths},split:SPLIT_HASH,manifest:MANIFEST_HASH,receipt:FOLDS_HASH}
