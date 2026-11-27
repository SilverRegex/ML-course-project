"""Join original trained champion proposals to observed pre-release tracking only."""
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1];OUT=ROOT/'runtime/inverse_motion_policy'
sys.path.insert(0,str(ROOT/'research/defender_intent'))
import data as previous
from policy import DT, pool_runners


def history(split, observations):
    s=split; e=s.eligible; tr=s.tracks.iloc[e].reset_index(drop=True); n=len(e)
    context=torch.zeros(n,20,4,2); velocity=torch.zeros(n,20,2); position=torch.zeros_like(velocity)
    valid=torch.zeros(n,20,dtype=torch.bool); ball=torch.zeros(n,2); receiver_v=torch.zeros(n,2)
    origin=s.tracks[['release_x','release_y']].to_numpy(); signs=torch.from_numpy(np.where(tr.play_direction.eq('right'),1.,-1.).astype('float32'))
    for (game,play),ix in tr.groupby(['game_id','play_id'],sort=False).indices.items():
        item=observations[f'{game}_{play}']; info=item['i_info_df']; ids=info.nfl_id.to_numpy(dtype='int64')
        slots={int(id_):i for i,id_ in enumerate(ids)}; defenders=[slots[int(id_)] for id_ in tr.nfl_id.iloc[ix]]
        recv=np.flatnonzero(info.player_role.eq('Targeted Receiver'))
        runners=np.flatnonzero(info.player_role.isin(['Targeted Receiver','Other Route Runner']))
        previous.check(len(recv)==1 and len(runners)>=1,'Missing observed eligible runner')
        track=torch.as_tensor(item['i_data'][:,-20:,:]); L=track.shape[1];sgn=signs[ix[0]]
        xy=track[:,:,:2].float(); xy=xy if sgn==1 else xy.new_tensor([120,53.3])-xy
        phi=torch.deg2rad(track[:,:,4]);v=sgn*track[:,:,2:3]*torch.stack((phi.cos(),phi.sin()),dim=-1)
        d=xy[defenders];dv=v[defenders]
        previous.check(np.max(np.abs(d[:,-1].numpy()-origin[e[ix]]))<2e-5,'Wrong defender release location')
        delta,rv=pool_runners(d,xy[runners],v[runners],torch.ones(len(runners),L,dtype=torch.bool))
        context[ix,-L:]=torch.stack((dv,delta,rv,d[:,:1]-d),dim=-2)
        velocity[ix,-L:]=dv;position[ix,-L:]=d;valid[ix,-L:]=True;receiver_v[ix]=v[recv[0],-1]
        landing=torch.as_tensor(item['ball_land_xy']).float();ball[ix]=landing if sgn==1 else landing.new_tensor([120,53.3])-landing
    raw_actions=(velocity[:,3:]-velocity[:,2:-1])/DT
    action_valid=valid.unfold(1,4,1).all(-1)
    anchor=position[torch.arange(n),valid.int().argmax(1)]
    rx0=torch.as_tensor(origin[s.receiver]).float();rx=torch.as_tensor(s.proposals[s.receiver]).float()
    rid=torch.arange(n);H=torch.from_numpy(s.horizon)
    # Right-fill forecast padding using each track's last *predicted* point.
    def extend(a):
        return a.gather(1,torch.arange(a.shape[1]).expand(n,-1).minimum(H[:,None]-1)[:,:,None].expand(-1,-1,2))
    rx=extend(rx);rx_path=torch.cat((rx0[:,None],rx),dim=1);rx_vel=torch.cat((receiver_v[:,None],rx_path.diff(dim=1)/DT),dim=1)
    prop=extend(torch.from_numpy(s.proposals[e]).float());own=position[:,-1];fs=signs[:,None]
    canonical=torch.where(fs>0,own,own.new_tensor([120,53.3])-own)/own.new_tensor([120.,53.3])
    features=[H[:,None]*DT,canonical,velocity[:,-1]*fs/5,(rx0-own)*fs/10,receiver_v*fs/5,(ball-own)*fs/10,(anchor-own)*fs/10,
              context[:,-1,1]*fs/10,context[:,-1,2]*fs/5]
    for t in ((H+1)//2-1,H-1): features.extend([(prop[rid,t]-own)*fs/10,(rx[rid,t]-rx0)*fs/10])
    x=torch.cat(features,dim=1)
    values=dict(context=context[:,:-3],actions=raw_actions,valid=action_valid,features=x,
                rollout=(own,velocity[:,-1],anchor,context[:,-3:-1],valid[:,-3:-1],rx_path,rx_vel,prop))
    previous.check(all(torch.isfinite(t).all() for t in (x,context,raw_actions,*values['rollout'])),'Nonfinite release data')
    return values
