"""Build receiver-direction and defender-specific histories from observed tracking alone."""
from pathlib import Path
import hashlib
import io

import numpy as np
import pandas as pd

ARMS = ('uniform', 'fixed', 'sequence')
TRACK = ['game_id', 'play_id', 'nfl_id']
RAW = Path(__file__).resolve().parents[2] / 'data/raw/train'


def cues(position, orientation, roles, requested, horizon, landing, attack):
    """Inputs in original field yards, angles clockwise from north; outputs in the pass basis."""
    qb, = np.flatnonzero(roles == 'Passer'); rec, = np.flatnonzero(roles == 'Targeted Receiver')
    catchers = np.flatnonzero(np.isin(roles, ['Targeted Receiver', 'Other Route Runner']))
    rc, = np.flatnonzero(catchers == rec)
    # Only the requested defenders' suffixes are ever corrected.
    defenders = np.flatnonzero((roles == 'Defensive Coverage') & requested)
    t = np.arange(max(0, position.shape[1]-12), position.shape[1]); lag = np.maximum(0,t-3)
    velocity = (position[:,t] - position[:,lag]) / (.1*np.maximum(1,t-lag)[None,:,None])
    loc = position[catchers][:,t]; vel = velocity[catchers]
    axis = landing-position[qb,-1]; norm = np.linalg.norm(axis)
    ex = axis/norm if norm >= .1 else np.array([attack,0.]); R = np.array([[ex[0],-ex[1]],[ex[1],ex[0]]])
    ray = loc + .4*vel - position[qb,t][None]
    leng = np.linalg.norm(ray,axis=-1,keepdims=True); ray = np.divide(ray,leng,out=np.zeros_like(ray),where=leng>0)
    theta = np.deg2rad(orientation[qb,t]); facing = np.column_stack((np.sin(theta),np.cos(theta)))
    affinity = {'uniform':np.zeros(ray.shape[:-1]), 'fixed':8*(ray@facing[-1]), 'sequence':8*np.einsum('rti,ti->rt',ray,facing)}
    rel = (loc-loc[rc])@R; dv = (vel-vel[rc])@R
    output={}
    for d in defenders:
        proximity = -np.linalg.norm(loc-position[d,t],axis=-1)/8.
        shared = np.r_[horizon,(position[d,-1]-landing)@R,(position[rec,-1]-position[d,-1])@R,
                       (position[qb,-1]-position[d,-1])@R,velocity[d,-1]@R,velocity[rec,-1]@R]
        covariates={}
        for name,z in affinity.items():
            logweights=z+proximity;w=np.exp(logweights-logweights.max(axis=0));w/=w.sum(axis=0)
            summary=np.column_stack((np.einsum('rt,rti->ti',w,rel),np.einsum('rt,rti->ti',w,dv),w[rc]))
            recent=summary[-4:].mean(0); full=summary.mean(0); suffix=np.cumprod((w[rc,::-1]>=.5).astype(int)).sum()
            covariates[name]=np.r_[summary[-1],recent,full,recent-full,.1*suffix]
        output[d]=(shared,covariates)
    return R,output


def build_week(task):
    week, retained, expected = task
    if not 1<=week<=16: raise ValueError('Training weeks only')
    raw=(RAW/f'input_2023_w{week:02d}.csv').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=expected:raise ValueError('Input hash changed')
    keys=TRACK+['frame_id']; cols=keys+['player_role','player_to_predict','play_direction','num_frames_output','ball_land_x','ball_land_y','x','y','o']
    f=pd.read_csv(io.BytesIO(raw),usecols=cols,float_precision='round_trip').sort_values(keys,ignore_index=True)
    rows=[];remaining=set(retained)
    for key, ix in f.groupby(TRACK[:2],sort=False).indices.items():
        if key not in remaining:continue
        remaining.remove(key);g=f.iloc[ix];ids=g.nfl_id.to_numpy(); actors=np.unique(ids); p=len(actors); hst=len(g)//p
        clock=g.frame_id.to_numpy().reshape(p,-1);roles=g.player_role.to_numpy()[::hst]; flags=g.player_to_predict.to_numpy()[::hst]
        if not (np.array_equal(ids,np.repeat(actors,hst)) and (clock==clock[0]).all() and (np.diff(clock[0])==1).all() and
                np.array_equal(g.player_role,np.repeat(roles,hst)) and np.array_equal(g.player_to_predict,np.repeat(flags,hst)) and g.num_frames_output.nunique()==1 and g.play_direction.nunique()==1):raise ValueError('Bad tracking roster/clock')
        h=int(g.num_frames_output.iat[0]);pos=g[['x','y']].to_numpy().reshape(p,hst,2);ori=g.o.to_numpy().reshape(p,hst)
        balls=g[['ball_land_x','ball_land_y']].to_numpy();direction=g.play_direction.iat[0]
        if not (np.isfinite(pos).all() and np.isfinite(ori).all() and np.isfinite(balls).all() and (balls==balls[0]).all() and direction in ('right','left')):raise ValueError('Invalid observation')
        R,features=cues(pos,ori,roles,flags,h,balls[0],1 if direction=='right' else -1)
        for d,(shared,parts) in features.items():
            rows.append((*key,actors[d],h,*pos[d,-1],*R.ravel(),*shared,*np.concatenate([parts[a] for a in ARMS])))
    if remaining:raise ValueError('Some retained releases were absent')
    return rows
