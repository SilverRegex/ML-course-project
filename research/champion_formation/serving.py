"""Observable release-formation residual head for keyed champion forecasts in field yards."""
import numpy as np
import pandas as pd

KEY=['game_id','play_id','nfl_id','frame_id']
RAW=['game_id','play_id','nfl_id','frame_id','player_to_predict','player_role','play_direction','x','y','s','dir','ball_land_x','ball_land_y','num_frames_output']
FIELD=np.array([120.,53.3])


def formation_values(pos,role,attack,landing_y):
    """One row per observed defender, using raw-yard athlete positions sorted by numeric ID."""
    de=pos[role=='Defensive Coverage']; route=np.isin(role,['Targeted Receiver','Other Route Runner']); re=pos[route]
    target,=np.flatnonzero(role[route]=='Targeted Receiver'); n=len(de)
    distances=np.linalg.norm(re[None]-de[:,None],axis=-1); near=distances.argmin(axis=1)
    mates=np.linalg.norm(de[None]-de[:,None],axis=-1);np.fill_diagonal(mates,np.inf)
    mate=de[mates.argmin(axis=1)]-de if n>1 else np.full((n,2),np.nan)
    dt=distances[:,target]; lateral=np.sign(landing_y-de[:,1]); lateral[lateral==0]=attack
    signs=np.column_stack((np.full(n,attack),lateral))
    def shared(value):return np.full(n,value)
    cols=[shared(n),shared(len(re)),near==target,(dt[None]<dt[:,None]).sum(axis=1),shared((dt<=5).sum()),shared((dt<=10).sum()),
          shared(((de[:,0]-re[target,0])*attack>0).sum()),dt,distances.min(axis=1),
          np.sort(distances,axis=1)[:,1] if len(re)>1 else shared(np.nan), (re[near]-de)*signs,mate*signs]
    for side in (de,re):
        cols.extend([(side.mean(axis=0)-de)*signs,np.broadcast_to(side.std(axis=0),(n,2))])
    return np.column_stack(cols)


def release_arrays(release):
    """One sorted row per observed player, all from the final pre-pass frame of one play."""
    role=release.player_role.to_numpy(); xy=release[['x','y']].to_numpy(np.float64)
    if (not release.nfl_id.is_monotonic_increasing or not release.nfl_id.is_unique or (role=='Targeted Receiver').sum()!=1
            or release.play_direction.nunique()!=1 or release.num_frames_output.nunique()!=1
            or len(release[['ball_land_x','ball_land_y']].drop_duplicates())!=1 or release.frame_id.nunique()!=1):
        raise ValueError('Invalid release roster, clock or play metadata')
    direction=release.play_direction.iat[0]
    if direction not in ('right','left'):raise ValueError('Invalid play direction')
    sign=1 if direction=='right' else -1
    landing=release[['ball_land_x','ball_land_y']].iloc[0].to_numpy(np.float64)
    # Match the champion's angular preprocessing and float32 kinematics.
    deg=(90.-release.dir.to_numpy(np.float64))%360.
    if sign==-1:deg=(deg+180.)%360.
    rad=np.deg2rad(deg.astype(np.float32)); velocity=np.stack((np.cos(rad),np.sin(rad)),axis=-1)*release.s.to_numpy(np.float32)[:,None]
    pos=(xy if sign==1 else FIELD-xy).astype(np.float32)
    ball=(landing if sign==1 else FIELD-landing).astype(np.float32)
    return role,xy,sign,landing,pos,velocity,ball


def inputs_for_play(release,forecasts):
    """Build both arms using only release tracking and the champion's keyed raw-yard path."""
    role,xy,sign,landing,pos,velocity,ball=release_arrays(release)
    h=int(release.num_frames_output.iat[0]); req=release.player_to_predict.to_numpy(bool)
    ids=release.nfl_id.to_numpy(); defense=role=='Defensive Coverage'; slots=np.flatnonzero(defense & req)
    if not (np.array_equal(forecasts.nfl_id,np.repeat(ids[req],h)) and np.array_equal(forecasts.frame_id,np.tile(np.arange(1,h+1),req.sum()))):
        raise ValueError('Forecasts do not exactly cover requested players and times')
    mask=np.repeat(defense[req],h)
    if not len(slots):return mask,np.empty((0,53),np.float32),sign
    target,=np.flatnonzero(role=='Targeted Receiver'); formation=formation_values(xy,role,sign,landing[1]); t=np.arange(1,h+1)*.1
    allpred=forecasts[['pred_x','pred_y']].to_numpy(np.float64).reshape(req.sum(),h,2)
    # The original context() uses requested players first, then other players, in source string-ID order.
    order=np.lexsort((ids.astype(str),~req)); rows=[]
    for slot in slots:
        other=order[defense[order] & (order!=slot)]
        if len(other):
            gap=pos[other]-pos[slot];dist=np.linalg.norm(gap,axis=1);nearest=np.argmin(dist)
            context=np.r_[len(other),gap.mean(0),gap[nearest],dist[nearest],velocity[other[nearest]],
                          np.linalg.norm(pos[other]-ball,axis=1).min(),np.linalg.norm(pos[other]-pos[target],axis=1).min()]
        else:context=np.r_[0.,np.full(9,np.nan)]
        gap=pos[target]-pos[slot];dest=ball-pos[slot];relv=velocity[target]-velocity[slot]
        fixed=np.r_[pos[slot],velocity[slot],velocity[target],gap,dest,relv,np.linalg.norm(gap),np.linalg.norm(dest),context]
        pred=allpred[np.count_nonzero(req[:slot])];delta=(pred-xy[slot])*sign
        formed=formation[np.count_nonzero(defense[:slot])]
        rows.append(np.column_stack((t,np.full(h,h),t/(h*.1),np.broadcast_to(fixed,(h,len(fixed))),delta,delta/t[:,None],np.broadcast_to(formed,(h,len(formed))))))
    return mask,np.concatenate(rows).astype(np.float32),sign


def predict_play(tracking,champion,heads):
    """Return corrected original-yard xy in champion row order; champion requires KEY + pred_x/y."""
    tracking=tracking[RAW]; pred=champion[KEY+['pred_x','pred_y']].copy()
    if (len(tracking[['game_id','play_id']].drop_duplicates())!=1 or len(pred[['game_id','play_id']].drop_duplicates())!=1
            or tuple(tracking[['game_id','play_id']].iloc[0])!=tuple(pred[['game_id','play_id']].iloc[0])
            or pred.duplicated(KEY).any() or not np.isfinite(pred[['pred_x','pred_y']]).all().all()):raise ValueError('Invalid single-play inputs')
    release=tracking[tracking.frame_id.eq(tracking.frame_id.max())].sort_values('nfl_id')
    if release.nfl_id.nunique()!=tracking.nfl_id.nunique():raise ValueError('A player is missing at release')
    pred['_order']=np.arange(len(pred));pred=pred.sort_values(KEY).reset_index(drop=True)
    mask,x,sign=inputs_for_play(release,pred)
    if mask.any():
        seconds=pred.loc[mask,'frame_id'].to_numpy()*.1
        pred.loc[mask,['pred_x','pred_y']]+=np.column_stack([m.predict(x) for m in heads])*sign*seconds[:,None]
    return pred.sort_values('_order').drop(columns='_order').reset_index(drop=True)
