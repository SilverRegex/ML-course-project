"""A shared position-only motion representation and sport-specific track adapters."""
import json
import pickle

import numpy as np
import pandas as pd

from acquire import HERE,ROOT,RUN,FROZEN,sha

OFFSETS=np.array([3,7,12]); KEY=['game_id','play_id','nfl_id','frame_id']
CHAMP=ROOT/'runtime/champion_formation'; RECEIPT=ROOT/'research/champion_formation/extraction.json'


def require(path,expected):
    if sha(path)!=expected:raise ValueError(f'Input changed: {path}')


def local_motion(hist,available=None):
    """One observed scene [players,11,xy] in yards. Never accepts player futures."""
    n=len(hist);available=np.ones(11,bool) if available is None else np.asarray(available,bool)
    if hist.shape!=(n,11,2) or available.shape!=(11,) or not available[-1]:raise ValueError('Invalid observed clock')
    good=np.isfinite(hist).all(axis=(1,2));pos=hist[:,-1];chord=(pos-hist[:,-4])/.3
    direction=np.where((np.linalg.norm(chord,axis=-1)>=.5)[:,None],chord,pos-hist[:,0]);length=np.linalg.norm(direction,axis=-1)
    forward=np.zeros_like(direction);forward[:,0]=1.;np.divide(direction,length[:,None],out=forward,where=(length>1e-8)[:,None]);basis=np.stack((forward,np.column_stack((-forward[:,1],forward[:,0]))),axis=1)
    velocity=np.diff(hist,axis=1)*10.;local=np.einsum('nij,ntj->nti',basis,velocity);features=[local.reshape(n,-1)/10.,np.broadcast_to(available,(n,11))]
    distance=np.linalg.norm(pos[:,None]-pos[None],axis=-1);distance[:,~good]=np.inf;distance[~good]=np.inf;np.fill_diagonal(distance,np.inf)
    rank=np.argsort(distance,axis=1,kind='stable'); row=np.arange(n)
    for j in range(3):
        idx=rank[:,min(j,n-1)];valid=(j<n-1)&np.isfinite(distance[row,idx]); rel=np.einsum('nij,nj->ni',basis,pos[idx]-pos)/10.
        vel=np.einsum('nij,ntj->nti',basis,velocity[idx]);v=np.column_stack((rel,vel.reshape(n,-1)/10.));features.extend([np.where(valid[:,None],v,0.),valid[:,None]])
    return np.column_stack(features).astype(np.float32),basis,chord,good


def scene_example(hist,future):
    x,basis,chord,good=local_motion(hist);good &= np.isfinite(future).all(axis=(1,2));diff=future-hist[:,-1:, :]-chord[:,None,:]*(OFFSETS[None,:,None]*.1)
    target=np.einsum('nij,ntj->nti',basis,diff).reshape(len(hist),6)
    return x[good],target[good].astype(np.float32)


def resample25(xy,origin,rel10):
    # Integer and half-integer sample times share a single exact grid at 50 Hz.
    num=2*origin+5*np.asarray(rel10);left,half=np.divmod(num,2);right=left+half
    return (xy[:,left]+xy[:,right])*(.5/.9144)


def soccer():
    receipt=json.loads((HERE/'source.json').read_text());p=RUN/'soccer_25hz.npz';require(p,receipt['derived_sha256']);x_parts=[];y_parts=[];sections=[]
    with np.load(p) as tracks:
        for half in ('firstHalf','secondHalf'):
            blocks=[s for s in receipt['blocks'] if s['section']==half];ball,=[s for s in blocks if s['ball']];nk=tracks[ball['key']+'_n'];lo,hi=int(nk[0]),int(nk[-1]);active=np.zeros(hi-lo+1,bool);active[nk-lo]=tracks[ball['key']+'_active'];players=sorted((s for s in blocks if not s['ball']),key=lambda v:v['person']);xy=np.full((len(players),len(active),2),np.nan,np.float32)
            for i,s in enumerate(players):
                ns=tracks[s['key']+'_n'];vals=tracks[s['key']+'_xy']; inside=(ns>=lo)&(ns<=hi);xy[i,ns[inside]-lo]=vals[inside]
            examples=cuts=0
            for origin in range(25,len(active)-30,25):
                if not active[origin:origin+31].all():continue
                hist=resample25(xy,origin,np.arange(-10,1));future=resample25(xy,origin,OFFSETS)
                # Reject gaps in the original 25 Hz prefix for both focal and neighbor.
                valid_hist=np.isfinite(xy[:,origin-25:origin+1]).all(axis=(1,2));hist[~valid_hist]=np.nan
                future[~np.isfinite(xy[:,origin:origin+31]).all(axis=(1,2))]=np.nan
                x,y=scene_example(hist,future);x_parts.append(x);y_parts.append(y);examples+=len(y);cuts+=1
            sections.append(dict(half=half,player_tracks=len(players),in_play_origins=cuts,examples=examples,source_clock=[lo,hi]))
    return np.concatenate(x_parts),np.concatenate(y_parts),sections


def load_cache():
    require(HERE/'protocol.md',FROZEN);cache=ROOT/'data/cache/leading_reference/data.pkl';require(cache,'755699f90f1b62e38429cbd6e354b739fcdd47ce311af89062318cfce372b5dd');require(RECEIPT,'a1c459e1749cd9a3f67e5f3f03afc0f0da4481d2d5b514b44f23d6f41a68f5b4')
    with cache.open('rb') as f:c=pickle.load(f)
    if (set(c['training'].week)!=set(range(1,17)) or set(c['validation'].week)!={17,18}
            or len(c['training'])!=12544 or len(c['validation'])!=1559 or set(c['training'].game_id)&set(c['validation'].game_id)):
        raise ValueError('Unexpected retained temporal split')
    return c


def nfl(cache):
    x_src=[];y_src=[];targets={};record=json.loads(RECEIPT.read_text());cuts=0
    for split in ('training','validation'):
        path=CHAMP/(split+'.npz');require(path,record['splits'][split]['features_sha256'])
        with np.load(path) as data: keys=data['keys'];base=data['base'];sign=data['sign']
        starts=np.flatnonzero(keys[:,3]==1);lengths=np.diff(np.r_[starts,len(keys)]);index=np.repeat(np.arange(len(starts)),lengths);step=keys[:,3]
        if (not np.array_equal(keys[:,:3],keys[starts[index],:3]) or not np.array_equal(step,np.arange(len(keys))-np.repeat(starts,lengths)+1)):raise ValueError('Bad forecast key grid')
        release_x=[];release_basis=[];contexts=[];ids=[];weeks=[];cursor=0
        for row in cache[split].itertuples(index=False):
            item=cache['data'][row.game_play_id];xy=item['i_data'][...,:2];n,t,_=xy.shape;info=item['i_info_df'];request=info.player_to_predict.to_numpy(bool);amount=int(request.sum());slots=np.flatnonzero(request);group=np.arange(cursor,cursor+amount);cursor+=amount
            # Stable numeric player order for equal-distance ties in both domains.
            order=np.argsort(info.nfl_id.astype('int64').to_numpy(),kind='stable');xy=xy[order];inverse=np.argsort(order);slots=inverse[slots]
            if split=='training':
                for at in range(10,t-12,5):
                    x,y=scene_example(xy[:,at-10:at+1],xy[:,at+OFFSETS]);x_src.append(x);y_src.append(y);cuts+=1
            lag=np.arange(t-11,t);xx,basis,_,valid=local_motion(xy[:,lag.clip(0)],lag>=0);assert valid.all()
            release_x.append(xx[slots]);release_basis.append(basis[slots]);ends=xy[slots,-1].astype(float);signed=sign[starts[group]];canonical=np.where(signed[:,None]>0,ends,np.array([120.,53.3])-ends)
            context=[request[request].astype(float)*0 + info.player_role[request].eq('Defensive Coverage').to_numpy(),lengths[group]/48.,np.einsum('nij,nj->ni',basis[slots],item['ball_land_xy']-ends)]
            for which in [starts[group],starts[group]+(lengths[group]-1)//2,starts[group]+lengths[group]-1]:
                delta=(base[which]-canonical)*signed[:,None];context.append(np.einsum('nij,nj->ni',basis[slots],delta))
            contexts.append(np.column_stack(context));weeks.extend([row.week]*amount); ids.extend((int(row.game_id),int(row.play_id),int(id_)) for id_ in info.nfl_id[request])
        if not np.array_equal(keys[starts,:3],ids) or not np.isfinite(np.concatenate(contexts)).all():raise ValueError('Release feature alignment failed')
        targets[split]=dict(x=np.concatenate(release_x),basis=np.concatenate(release_basis).astype(float),ctx=np.concatenate(contexts),keys=keys,base=base,sign=sign,starts=starts,step=step,index=index,week=np.asarray(weeks))
        print(split,'causal release representations',len(starts),flush=True)
    labelpath=CHAMP/'training_targets.npy';require(labelpath,record['training_targets_sha256']);targets['training']['truth']=np.load(labelpath)
    return np.concatenate(x_src),np.concatenate(y_src),targets,cuts
