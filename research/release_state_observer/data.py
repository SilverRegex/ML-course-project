"""Build release-only state covariates from the original tracking histories."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];RUN=ROOT/'runtime/release_state_observer'
PROPOSALS=ROOT/'runtime/champion_formation';RECEIPT=ROOT/'research/champion_formation/extraction.json'
KEY=['game_id','play_id','nfl_id','frame_id'];PLAYER=KEY[:3]
FROZEN='27ee38304f3f401745574234e745bd4683eb42fcdc2f4bba1e64430a22298a2c'
LAGS=(1,3,6)


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def check(p,h):
    if sha(p)!=h:raise ValueError(f'Source hash mismatch {p}')


def write(path,obj):path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')


def pin():
    check(HERE/'protocol.md',FROZEN);check(RECEIPT,'a1c459e1749cd9a3f67e5f3f03afc0f0da4481d2d5b514b44f23d6f41a68f5b4');return json.loads(RECEIPT.read_bytes())


def norm(x):return np.linalg.norm(x,axis=-1)


def polar(deg):
    angle=np.deg2rad(deg);return np.stack((np.sin(angle),np.cos(angle)),axis=-1)


def angle(v,w):
    return np.arctan2(v[...,0]*w[...,1]-v[...,1]*w[...,0],(v*w).sum(axis=-1))


def project(v,basis):return np.einsum('nij,n...j->n...i',basis,v)


def observer_features(history,latest):
    """[track, reverse lag 0..12, x/y/s/dir/o/a]; missing old rows are NaNs."""
    xy=history[...,:2];s=history[...,2];u=polar(history[...,3])*s[...,None];face=polar(history[:,0,4]);a=history[...,5]
    loc=xy[:,0];ball=latest[['ball_land_x','ball_land_y']].to_numpy()-loc;dirsign=np.where(latest.play_direction.eq('right'),1.,-1.)
    v0=(loc-xy[:,3])/.3;speed=norm(v0);forward=np.column_stack((dirsign,np.zeros_like(dirsign)))
    np.divide(v0,speed[:,None],out=forward,where=(speed>=.5)[:,None]);lat=np.column_stack((-forward[:,1],forward[:,0]));lat*=np.where((ball*lat).sum(1)<0,-1.,1.)[:,None];basis=np.stack((forward,lat),axis=1)
    common={};motion={};accel={}
    def vec(d,name,v):
        p=project(v,basis);d[name+'_forward'],d[name+'_lateral']=p.T
    common['defender']=latest.player_role.eq('Defensive Coverage').to_numpy();common['horizon']=latest.num_frames_output.to_numpy();common['observations']=latest.frame_id.to_numpy();vec(common,'landing',ball)
    vec(motion,'reported_velocity',u[:,0]);vec(motion,'body_facing',face);accel['reported_a']=a[:,0]
    for k in LAGS:
        dt=.1*k;ch=(loc-xy[:,k])/dt;prev=(xy[:,k]-xy[:,2*k])/dt
        common[f'has_two_{k}']=np.isfinite(prev[:,0]);vec(common,f'chord_{k}',ch);vec(common,f'chord_change_{k}',(ch-prev)/dt)
        common[f'chord_turn_{k}']=angle(prev,ch)*np.linalg.det(basis)/dt
        vec(motion,f'reported_minus_chord_{k}',u[:,0]-ch);motion[f'speed_change_{k}']=(s[:,0]-s[:,k])/dt
        motion[f'reported_turn_{k}']=angle(u[:,k],u[:,0])*np.linalg.det(basis)/dt
        posv=(xy[:,:k]-xy[:,1:k+1])/.1; discrepancy=.5*(u[:,:k]+u[:,1:k+1])-posv
        motion[f'motion_rms_discrepancy_{k}']=np.sqrt(np.square(discrepancy).sum(-1).mean(-1))
        avg=np.mean(a[:,:k+1],axis=1);accel[f'mean_a_{k}']=avg;accel[f'acceleration_mismatch_{k}']=avg-norm(u[:,0]-u[:,k])/dt
    arrs=[pd.DataFrame(d) for d in (common,motion,accel)];return pd.concat(arrs,axis=1),basis,loc,v0,[list(d) for d in (common,motion,accel)]


def week_table(w,cohort,h):
    path=ROOT/f'data/raw/train/input_2023_w{w:02d}.csv';check(path,h)
    fields=['x','y','s','dir','o','a'];cols=KEY+fields+['ball_land_x','ball_land_y','play_direction','num_frames_output','player_role','player_to_predict']
    a=pd.read_csv(path,usecols=cols,float_precision='round_trip'); a=a[a.player_to_predict].merge(cohort,on=KEY[:2],validate='many_to_one').sort_values(KEY)
    a['slot']=a.groupby(PLAYER,sort=False).ngroup();a['lag']=a.groupby('slot').frame_id.transform('max')-a.frame_id
    latest=a[a.lag.eq(0)].reset_index(drop=True);sizes=a.groupby('slot').size()
    if a.duplicated(KEY).any() or not np.array_equal(latest.frame_id,sizes) or not np.array_equal(latest.slot,np.arange(len(latest))) or latest.frame_id.min()<4:raise ValueError('Invalid release clock')
    a=a[a.lag<=12];hist=np.full((len(latest),13,6),np.nan);hist[a.slot,a.lag]=a[fields]
    features,basis,xy,v0,columns=observer_features(hist,latest);table=pd.concat([latest[PLAYER],features],axis=1).assign(week=w)
    table[['fx','fy','lx','ly']]=basis.reshape(-1,4);table[['x0','y0']]=xy;table[['vx0','vy0']]=v0
    return table,columns


def prepare():
    parent=pin();sp=ROOT/'data/cache/leading_reference/split.json';check(sp,'c0c979e0572556c80ade0f72bff93551b122d3b1900e326a132ab0989d6ea48a');split=json.loads(sp.read_bytes()); tables=[];schema=None;raw={}
    with ProcessPoolExecutor(8) as pool:
        jobs=[]
        for name in ('training','validation'):
            frame=pd.DataFrame(split[name]).astype({'game_id':'int64','play_id':'int64'});raw.update(parent['splits'][name]['raw_inputs'])
            for w,sub in frame.groupby('week'):jobs.append(pool.submit(week_table,w,sub[KEY[:2]],raw[f'data/raw/train/input_2023_w{w:02d}.csv']))
        for i,job in enumerate(as_completed(jobs),1):
            tab,cols=job.result();tables.append(tab)
            if schema is not None and cols!=schema:raise ValueError('Schema changed')
            schema=cols
            if i%6==0:print('Release weeks extracted',i,'of 18',flush=True)
    merged=pd.concat(tables).sort_values(PLAYER);assert not merged.duplicated(PLAYER).any();merged.to_parquet(RUN/'release.parquet',index=False)
    write(HERE/'features.json',dict(groups=schema,input_sha256=raw,tracks=len(merged),file_sha256=sha(RUN/'release.parquet'),source_sha256=sha(HERE/'data.py'),protocol_sha256=FROZEN))


def trajectories(split):
    parent=pin();receipt=json.loads((HERE/'features.json').read_bytes());release=RUN/'release.parquet';check(release,receipt['file_sha256']);obs=pd.read_parquet(release).set_index(PLAYER,verify_integrity=True)
    path=PROPOSALS/f'{split}.npz';check(path,parent['splits'][split]['features_sha256']);
    with np.load(path) as d:keys=d['keys'];base=d['base']
    starts=np.flatnonzero(keys[:,3]==1);lengths=np.diff(np.r_[starts,len(keys)]);ids=pd.MultiIndex.from_arrays(keys[starts,:3].T,names=PLAYER)
    table=obs.loc[ids];index=np.repeat(np.arange(len(starts)),lengths);step=keys[:,3]-1
    if (not ids.is_unique or not np.array_equal(np.tile(0,len(step))+step,np.arange(len(step))-np.repeat(starts,lengths)) or not np.array_equal(keys[:,:3],keys[starts[index],:3]) or not np.array_equal(table.horizon,lengths) or not np.array_equal(keys[starts,-1],table.defender)):raise ValueError('Request clock or row mapping mismatch')
    weeks=set(range(1,17)) if split=='training' else {17,18}
    if set(table.week)!=weeks:raise ValueError('Incorrect split')
    basis=table[['fx','fy','lx','ly']].to_numpy().reshape(-1,2,2);loc=table[['x0','y0']].to_numpy();chord=table[['vx0','vy0']].to_numpy()
    past=base-loc[index];samples=[starts,starts+(lengths-1)//2,starts+lengths-1];shared=np.column_stack([project(past[s],basis) for s in samples]+[project(past[starts],basis)/.1]);names=receipt['groups']
    X=np.column_stack((shared,table[sum(names,[])].to_numpy(np.float64)));widths=[shared.shape[1]+len(names[0]),len(names[1]),len(names[2])]
    return dict(keys=keys,base=base,week=table.week.to_numpy(),X=X,widths=widths,index=index,step=step,loc=loc,basis=basis,chord=chord,starts=starts,lengths=lengths)


def state_targets(data,truth):
    st=data['starts']; basis=data['basis']; v0=data['chord']; v1=(truth[st+3]-truth[st+1])/.2
    mid=.45; acc=project((v1-v0)/mid,basis)[:,0]; omega=angle(v0,v1)*np.linalg.det(basis)/mid
    valid=(norm(v0)>.5)&(norm(v1)>.5); omega[~valid]=np.nan
    good=norm(truth[st+3]-data['loc']-.4*v0)<=.35
    return np.column_stack((acc,omega,good))


if __name__=='__main__':prepare()
