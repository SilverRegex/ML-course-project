"""Observation-only frozen context and physical motion at the true forecast origin."""
from dataclasses import dataclass
from pathlib import Path
import json
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'research/phase_corridor'))
from composition import observe, champion_features, origin, load_split, sha, require, EXTRACT, PHASE_CACHE, PHASE_CACHE_SHA, corridor


@dataclass
class Tracks:
    features: torch.Tensor
    proposal: torch.Tensor
    horizon: torch.Tensor
    velocity: torch.Tensor
    acceleration: torch.Tensor

    def batch(self, ids):
        return (self.features[ids],self.proposal[ids],self.horizon[ids],self.velocity[ids],self.acceleration[ids])


def inputs():
    ck=origin.load_checkpoint(origin.CHECKPOINT)
    cache,contract=origin.load_inputs(origin.CACHE,ck['conditions'],origin.norm)
    obs={k:origin.observation_fields(v) for k,v in cache['data'].items()}
    model=origin.ChampionModel().eval().requires_grad_(False); model.load_state_dict(ck['state_dict'])
    return model,origin.SourceEncoder(contract),obs,{name:cache[name] for name in ['training','validation']}


@torch.inference_mode()
def scene(plays,encoder,champ):
    b=encoder.inputs(plays)
    b['forecast_horizon']=torch.tensor([p.horizon for p in plays]); b['requested_player_mask']=torch.arange(22)[None]<torch.tensor([len(p.ids) for p in plays])[:,None]
    return champion_features(champ,b)


def build(name,model,encoder,observations,roster,manifest):
    s=load_split(name,manifest); plays,order=observe(roster,observations,s)
    if name=='train':
        require(sha(PHASE_CACHE)==PHASE_CACHE_SHA,'Frozen features differ')
        with np.load(PHASE_CACHE,allow_pickle=False) as z: features,h,index=[z[k] for k in ['features','length','plays']]
        require(np.array_equal(h,s.horizons[order]) and np.array_equal(index,np.repeat(np.arange(len(plays)),[len(p.ids) for p in plays])),'Cached source slot mapping differs')
        f,p,_=scene(plays[:64],encoder,model)
        require(float((f-torch.from_numpy(features[:len(f)])).abs().max())<1e-4,'Cached vs observed context differs')
    else:
        features=np.concatenate([scene(plays[i:i+64],encoder,model)[0].numpy() for i in range(0,len(plays),64)])
    inv=np.argsort(order); features=features[inv]
    # Check all track endpoints and in-request phase landmarks against an
    # independently computed table of physical direct champion coordinates.
    n=len(order); ix=np.arange(n); h=s.horizons
    sign=s.axes[:,0]; disp=(s.path[:,1:]-s.path[:,:1])*sign[:,None,None]; disp[~s.mask]=0
    errs=[]
    for k,j in enumerate([0,7,15,31,47]):
        ok=h>j
        if ok.any(): errs.append(np.max(np.abs(features[ok,256+2*k:258+2*k]*encoder.std+encoder.mean-disp[ok,j])))
    errs.append(np.max(np.abs(features[:,266:268]*encoder.std+encoder.mean-disp[ix,h-1])))
    require(max(errs)<2e-4,'Champion proposal vs features mismatch')
    velocity=[];accel=[]
    for p in plays:
        motion=p.history[:len(p.ids)]  # canonical x/y,s,a,mathematical direction,orientation
        lag=min(3,motion.shape[1]-1); require(lag>=1,'Too few observed velocity samples')
        def vel(k):
            ang=np.deg2rad(motion[:,k,4]); return motion[:,k,2:3]*np.stack([np.cos(ang),np.sin(ang)],1)
        v=vel(-1); velocity.append(v); accel.append((v-vel(-1-lag))/(.1*lag))
    v=np.concatenate(velocity)[inv]; a=np.concatenate(accel)[inv]
    rx=np.full(s.groups.max()+1,-1); rx[s.groups[s.receiver]]=ix[s.receiver]; partner=rx[s.groups]
    require(np.all(partner>=0) and np.array_equal(s.horizons[partner],h),'Missing predicted receiver/request mismatch')
    # Half-frame positions are linearly interpolated between neighboring frames.
    mid=(s.path[ix,h//2]+s.path[ix,(h+1)//2])*.5
    ctx=[(p[partner]-p)*sign[:,None]/10 for p in (s.path[:,0],mid,s.path[ix,h])]
    full=np.column_stack([features,v/10,a/10,s.receiver,*ctx]).astype('float32'); require(np.isfinite(full).all(),'Invalid release features')
    tracks=Tracks(torch.from_numpy(full),torch.tensor(disp,dtype=torch.float32),torch.from_numpy(h),torch.tensor(v),torch.tensor(a))
    return s,tracks,float(max(errs))


def training_target(s,manifest):
    raw=corridor.labels(s,'train',manifest)
    y=np.zeros((*s.mask.shape,2),np.float32); y[s.track,s.step-1]=(raw-s.path[s.track,0])*s.axes[s.track,:1]
    return torch.from_numpy(y)
