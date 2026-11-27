"""Release-anchored time dilation of one real, canonical-coordinate training pass."""
import hashlib
import json

import numpy as np


def new_horizon(h):
    return (5*h+2)//4


def interpolate(array, numerator, denominator, circular=False):
    """Sample [players,time,channels] at exactly rational, nonnegative source frame indices."""
    i, rem = np.divmod(numerator, denominator)
    j = np.minimum(i+1, array.shape[1]-1)
    start=array[:,i].astype(np.float64); diff=array[:,j].astype(np.float64)-start
    if circular: diff=(diff+180.)%360.-180.
    values=start+diff*(rem/denominator)[None,:,None]
    if circular: values=np.where(rem[None,:,None]==0,start,values%360.)
    return values.astype(array.dtype)


def dilate(item):
    history=item['i_data']; future=item['o_data'];info=item['i_info_df'];n,h,axes=future.shape
    hp=new_horizon(h);length=history.shape[1]
    if (not 1<=h<hp<=48 or length<2 or history.shape!=(len(info),length,6) or axes!=2
            or not np.array_equal(info.player_to_predict.to_numpy(),np.arange(len(info))<n)
            or not np.isfinite(history).all() or not np.isfinite(future).all()):raise ValueError('Invalid real pass or unsupported dilation')
    roles=info.player_role.to_numpy(); receiver,=np.flatnonzero(roles=='Targeted Receiver');passer,=np.flatnonzero(roles=='Passer')
    if receiver>=n:raise ValueError('Missing requested receiver')
    # Release-relative negative ticks. Rational indices avoid rounding either anchor.
    past_ticks=np.arange(-((length-1)*hp//h),1,dtype='int64'); hist_index=(length-1)*hp+past_ticks*h
    x=interpolate(history,hist_index,hp);x[...,4:]=interpolate(history[...,4:],hist_index,hp,circular=True)
    ratio=hp/h;x[...,2]/=ratio;x[...,3]/=ratio**2
    fut_index=np.arange(1,hp+1,dtype='int64')*h
    y=interpolate(np.concatenate((history[:n,-1:,:2],future),axis=1),fut_index,hp)
    assert np.array_equal(y[:,-1],future[:,-1]) and np.array_equal(x[:,-1,:2],history[:,-1,:2])
    # Rebuild keyed metadata using its original double-precision coordinates. This
    # preserves raw and canonical endpoints exactly even on leftward plays.
    raw=item['o_df']; first=raw.iloc[::h]; flags=first.play_direction.unique()
    if (len(raw)!=n*h or flags.tolist() not in (['left'],['right']) or
            not np.array_equal(first.nfl_id.to_numpy(),info.nfl_id.to_numpy()[:n])):raise ValueError('Incorrect real forecast keys')
    rows=first.iloc[np.repeat(np.arange(n),hp)].reset_index(drop=True).copy(); rows['frame_id']=np.tile(np.arange(1,hp+1),n)
    anchor=first[['x_last','y_last']].to_numpy()[:,None,:]
    for cols,start in [(['x','y'],anchor),(['original_x','original_y'],anchor if flags[0]=='right' else np.array([120.,53.3])-anchor)]:
        paths=np.concatenate((start,raw[cols].to_numpy().reshape(n,h,2)),axis=1)
        rows[cols]=interpolate(paths,fut_index,hp).reshape(-1,2)
    return {**item,'i_data':x,'o_data':y,'o_df':rows,'receiver_xy':x[receiver,:,:2].copy(),'passer_xy':x[passer,:,:2].copy()}


def eligible(frame,store):
    if len(frame)!=12544 or set(frame.week)!=set(range(1,17)) or not frame.game_play_id.is_unique: raise ValueError('Unexpected training split')
    return [i for i,key in enumerate(frame.game_play_id) if (h:=store[key]['o_data'].shape[1])>=15 and new_horizon(h)<=48]


def design(epoch, indices, count):
    if not indices or count<=0:raise ValueError('Empty supplemental pool or count')
    rng=np.random.default_rng(72419+epoch)
    return np.concatenate([rng.permutation(indices) for _ in range((count+len(indices)-1)//len(indices))])[:count]


def digest(obj):
    return hashlib.sha256(json.dumps(obj,separators=(',',':'),allow_nan=False).encode()).hexdigest()
