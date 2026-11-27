"""Construct release inputs and hindsight responsibilities at separate boundaries."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'runtime/defender_intent'
EX=ROOT/'runtime/origin_innovation/extraction'
KEY=['game_id','play_id','nfl_id','frame_id']
TRACK=KEY[:3]; PLAY=KEY[:2]
NAMES=['maintain','receiver','runner','ball']
PROTOCOL='0d48f4377c50d987ced2246538396a373e84db35706cccfa88f273ec027d125b'
MANIFEST='827e5006dcfe18f3bbcf87be9d5400348dc351722a22762c1d5dee22f40364ef'


def check(ok,message):
    if not ok: raise ValueError(message)


def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def save(path,value):
    with path.open('x') as f: json.dump(value,f,indent=2,allow_nan=False);f.write('\n')


def sources():
    check(sha(HERE/'protocol.md')==PROTOCOL and sha(EX/'manifest.json')==MANIFEST,'Protocol or extraction changed')
    m=json.loads((EX/'manifest.json').read_bytes());cache=ROOT/'data/cache/leading_reference/data.pkl'
    check(sha(cache)==m['cache_sha256'] and sha(ROOT/'runtime/role_priority/champion_huber_final.pt')==m['checkpoint_sha256'],'Cache/checkpoint mismatch')
    with cache.open('rb') as f: payload=pickle.load(f)
    return m,{k:{n:v[n] for n in ('i_data','i_info_df','ball_land_xy')} for k,v in payload['data'].items()}


@dataclass
class Split:
    rows: pd.DataFrame
    tracks: pd.DataFrame
    proposals: np.ndarray
    row: np.ndarray
    step: np.ndarray
    eligible: np.ndarray
    receiver: np.ndarray
    horizon: np.ndarray
    signs: np.ndarray
    available: np.ndarray
    refs: np.ndarray
    x: np.ndarray
    basis: np.ndarray
    mask: np.ndarray
    runner_id: np.ndarray


def split(name,m,observations):
    path=EX/(name+'_features.parquet');check(sha(path)==m['artifacts'][path.name],'Changed observations')
    f=pd.read_parquet(path,columns=KEY+['week','player_role','play_direction','horizon','release_x','release_y','pred_x','pred_y']).sort_values(KEY,ignore_index=True)
    tr=f.loc[f.frame_id==1].reset_index(drop=True); h=tr.horizon.to_numpy(dtype=int); row=np.repeat(np.arange(len(h)),h); step=f.frame_id.to_numpy()-1
    check(len(f)==len(row)==m['coverage'][name]['rows'] and np.array_equal(tr[TRACK].to_numpy()[row],f[TRACK]) and
          np.array_equal(step,np.arange(len(row))-np.repeat(np.cumsum(h)-h,h)),'Incomplete release trajectories')
    origin=tr[['release_x','release_y']].to_numpy(); prop=np.zeros((len(h),h.max(),2)); prop[row,step]=f[['pred_x','pred_y']].to_numpy()
    elig=np.flatnonzero(tr.player_role.eq('Defensive Coverage') & (h>=15)); n=len(elig); long=tr.iloc[elig].reset_index(drop=True); H=h[elig]
    rec=tr.loc[tr.player_role=='Targeted Receiver']; rid=pd.Series(rec.index.to_numpy(),index=pd.MultiIndex.from_frame(rec[PLAY]))
    check(rid.index.is_unique,'Receiver must be unique'); rx=rid.reindex(pd.MultiIndex.from_frame(long[PLAY])).to_numpy(dtype=int)
    check(np.array_equal(H,h[rx]),'Receiver clock mismatch')
    v=np.zeros((n,2)); rv=v.copy(); av=v.copy(); alt=v.copy(); ball=v.copy(); runner_id=np.full(n,-1,dtype=np.int64)
    field=np.array([120.,53.3]); pos=origin[elig]; rpos=origin[rx]
    for (g,p), ix in long.groupby(PLAY,sort=False).indices.items():
        part=long.iloc[ix]; item=observations[f'{g}_{p}']; info=item['i_info_df']; ids=info.nfl_id.to_numpy(dtype=np.int64)
        active=pd.Index(ids).get_indexer(part.nfl_id); r=np.flatnonzero(info.player_role.eq('Targeted Receiver'))
        check((active>=0).all() and len(r)==1 and ids[r[0]]==tr.nfl_id.iloc[rx[ix[0]]],'Request identity mismatch')
        hist=item['i_data']; tick=min(3,hist.shape[1]-1);check(tick>0,'Incomplete release chord')
        attack=1 if part.play_direction.iloc[0]=='right' else -1
        now=hist[:,-1,:2].astype(float); velocity=attack*(now-hist[:,-1-tick,:2].astype(float))/(tick*.1)
        if attack==-1: now=field-now
        check(np.max(np.abs(now[active]-pos[ix]))<1e-5 and np.max(np.abs(now[r]-rpos[ix]))<1e-5,'Release coordinate mismatch')
        v[ix]=velocity[active]; rv[ix]=velocity[r[0]]; ball[ix]=item['ball_land_xy'] if attack==1 else field-item['ball_land_xy']
        off=np.flatnonzero(info.player_role.eq('Other Route Runner'));off=off[np.argsort(ids[off])]
        if len(off):
            nearest=off[np.square(now[off][None]-now[active][:,None]).sum(-1).argmin(1)]
            av[ix]=velocity[nearest];alt[ix]=now[nearest];runner_id[ix]=ids[nearest]
        else: alt[ix]=pos[ix]
    available=np.ones((n,4),bool);available[:,2]=runner_id>=0
    tau=np.arange(1,h.max()+1)[None,:]*.1;mask=tau<=H[:,None]*.1;u=np.minimum(tau/(H[:,None]*.1),1.)
    attack=np.where(long.play_direction.eq('right'),1.,-1.);lat=np.sign(ball[:,1]-pos[:,1]);signs=np.column_stack((attack,np.where(lat==0,attack,lat)))
    to_ball=ball-pos;length=np.linalg.norm(to_ball,axis=-1); speed=np.clip(np.linalg.norm(v,axis=-1),4,9)
    ball_path=to_ball[:,None,:]*(np.minimum(speed[:,None]*tau,length[:,None])/np.maximum(length[:,None],1e-12))[...,None]
    refs=np.stack((v[:,None,:]*tau[...,None],prop[rx]-rpos[:,None,:],av[:,None,:]*tau[...,None],ball_path),axis=1)
    # Every input here ends at release or is produced by the already frozen champion.
    group=np.arange(n); x=[H[:,None]*.1,available[:,2:3]]
    canonical=np.where(signs>0,pos,field-pos);x.append(canonical/10.)
    for vec,scale in ((rpos-pos,10),(alt-pos,10),(ball-pos,10),(v,5),(rv,5),(av,5)):
        x.append(vec*signs/scale)
    for t in ((H+1)//2-1,H-1):
        x.extend([(prop[elig,t]-pos)*signs/10,(prop[rx,t]-rpos)*signs/10,(refs[group,:,t]*signs[:,None,:]/10).reshape(n,8)])
    x=np.column_stack(x).astype('float32'); check(np.isfinite(x).all(),'Nonfinite input')
    basis=np.stack([(1-u)**4,3*u*(1-u)**3,3*u*u*(1-u)**2,u**3*(1-u),u**4],-1)*tau[...,None]
    return Split(f,tr,prop,row,step,elig,rx,H,signs,available,refs,x,basis.astype('float32'),mask,runner_id)


def truth(s,name,m):
    rows=[]
    for w,group in s.rows.groupby('week'):
        path=ROOT/f'data/raw/train/output_2023_w{int(w):02d}.csv';check(sha(path)==m['raw_sha256'][path.name],'Raw outcome digest')
        frame=pd.read_csv(path,usecols=KEY+['x','y'])
        if name=='train': frame=frame.merge(group[PLAY].drop_duplicates(),on=PLAY,how='inner',validate='many_to_one')
        rows.append(frame)
    raw=pd.concat(rows).sort_values(KEY,ignore_index=True); check(raw[KEY].equals(s.rows[KEY]) and not raw.duplicated(KEY).any(),'Raw keys differ')
    path=EX/f'{name}_labels.parquet'; check(sha(path)==m['artifacts'][path.name],'Changed labels'); labels=pd.read_parquet(path).sort_values(KEY,ignore_index=True)
    xy=raw[['x','y']].to_numpy(); check(labels[KEY].equals(raw[KEY]) and np.array_equal(labels[['x','y']],xy) and np.isfinite(xy).all(),'Label verification failed')
    return xy


def hindsight(s,y):
    gt=np.zeros_like(s.proposals);gt[s.row,s.step]=y
    role_xy=s.tracks[['release_x','release_y']].to_numpy();e=s.eligible
    actual=gt[e]-role_xy[e,None,:]; ref=s.refs.copy();ref[:,1]=gt[s.receiver]-role_xy[s.receiver,None,:]
    late=s.mask & (np.arange(1,s.mask.shape[1]+1)[None]>=((s.horizon+1)//2)[:,None])
    cost=(np.square(actual[:,None]-ref).sum(-1)*late[:,None]).sum(-1)/late.sum(1)[:,None]
    cost=np.where(s.available,cost,np.inf); exponential=np.exp(-.5*(cost-cost.min(1,keepdims=True)));q=exponential/exponential.sum(1,keepdims=True)
    return q, ((gt[e]-s.proposals[e])*s.signs[:,None,:]).astype('float32')


def support(s,q):
    ids=q.argmax(1); tr=s.tracks.iloc[s.eligible].reset_index(drop=True); labels=tr[PLAY].assign(tag=ids)
    by_play=labels.groupby(PLAY).tag.agg(['size','nunique']);multi=by_play[by_play['size']>1]
    info={}
    for k,name in enumerate(NAMES):
        sub=tr[ids==k]; info[name]=dict(hard_tracks=len(sub),hard_fraction=float((ids==k).mean()),soft_mass=float(q[:,k].mean()),
                                         plays=len(sub[PLAY].drop_duplicates()),games=sub.game_id.nunique())
    passed=all(v['hard_tracks']>=100 and v['hard_fraction']>=.01 and v['games']>=20 for v in info.values())
    return dict(tracks=len(tr),games=tr.game_id.nunique(),plays=len(by_play),per_class=info,absent_runner=int((~s.available[:,2]).sum()),
                mean_max_responsibility=float(q.max(1).mean()),multi_defender_plays=len(multi),multi_plays_with_different_tags=int((multi['nunique']>1).sum()),supported=passed)
