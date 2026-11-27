"""Release-only flight corridor features in original field yards."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[2]
EXTRACT = ROOT / 'runtime/origin_innovation/extraction'
RAW = ROOT / 'data/raw/train'
KEY = ['game_id', 'play_id', 'nfl_id', 'frame_id']
PLAY = KEY[:2]
TRACK = KEY[:3]
AN = np.linspace(0., 1., 5)
FEATURES = KEY + ['week', 'player_role', 'play_direction', 'horizon', 'release_x', 'release_y', 'pred_x', 'pred_y']


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def raw_context(week, hashes):
    path = RAW / f'input_2023_w{week:02d}.csv'
    require(sha(path) == hashes[path.name], str(path))
    cols = KEY + ['player_role', 'x', 'y', 'ball_land_x', 'ball_land_y', 'num_frames_output', 'player_to_predict', 'play_direction']
    df = pd.read_csv(path, usecols=cols)
    release = df.loc[df.frame_id == df.groupby(PLAY, sort=False).frame_id.transform('max')]
    passer = release.loc[release.player_role == 'Passer', PLAY + ['x','y','ball_land_x','ball_land_y']]
    require(not passer.duplicated(PLAY).any(), 'Multiple release passers')
    return passer.rename(columns={'x':'qb_x','y':'qb_y'}), release.loc[release.player_to_predict, TRACK + ['x','y','player_role','play_direction','num_frames_output']]


@dataclass
class Split:
    rows: pd.DataFrame
    track: np.ndarray
    step: np.ndarray
    horizons: np.ndarray
    groups: np.ndarray
    receiver: np.ndarray
    path: np.ndarray
    passer: np.ndarray
    landing: np.ndarray
    axes: np.ndarray
    basis: np.ndarray
    mask: np.ndarray


def load_split(name, manifest):
    path = EXTRACT / f'{name}_features.parquet'
    require(sha(path) == manifest['artifacts'][path.name], 'Champion release table changed')
    rows = pd.read_parquet(path, columns=FEATURES).sort_values(KEY).reset_index(drop=True)
    weeks = list(range(1,17)) if name == 'train' else [17,18]
    coverage = manifest['coverage'][name]
    require(set(rows.week) == set(weeks) and len(rows) == coverage['rows'] and rows.game_id.nunique() == coverage['games'], 'Wrong split')
    require(not rows.duplicated(KEY).any() and set(rows.player_role) == {'Defensive Coverage','Targeted Receiver'}, 'Invalid release rows')
    with ThreadPoolExecutor(4) as pool:
        raw = list(pool.map(lambda w: raw_context(w, manifest['raw_sha256']), weeks))
    tracks = rows.drop_duplicates(TRACK).copy()
    tracks = tracks.merge(pd.concat([r[0] for r in raw]), on=PLAY, how='left', validate='many_to_one', sort=False)
    tracks = tracks.merge(pd.concat([r[1] for r in raw]), on=TRACK, how='left', validate='one_to_one', sort=False, suffixes=('','_raw'))
    require(not tracks.isna().any().any(), 'Missing raw release in official cohort')
    require(np.array_equal(tracks[['x','y']].to_numpy(),tracks[['release_x','release_y']].to_numpy()), 'Extraction release xy differs from raw')
    require(tracks.horizon.equals(tracks.num_frames_output) and tracks.player_role.equals(tracks.player_role_raw) and tracks.play_direction.equals(tracks.play_direction_raw), 'Raw release metadata mismatch')
    group = tracks.groupby(PLAY,sort=False).ngroup().to_numpy()
    require(len(set(group)) == coverage['plays'] and tracks.groupby(PLAY).horizon.nunique().eq(1).all(), 'Wrong play clock')
    n, h = len(tracks), tracks.horizon.to_numpy(dtype=int)
    track = rows.groupby(TRACK, sort=False).ngroup().to_numpy()
    step = rows.frame_id.to_numpy(dtype=int)
    require(np.array_equal(np.bincount(track),h) and (step>=1).all() and (step<=h[track]).all(), 'Incomplete trajectories')
    base = rows[['pred_x','pred_y']].to_numpy()
    require(np.isfinite(base).all(), 'Nonfinite proposal')
    path_xy = np.zeros((n, h.max()+1, 2))
    path_xy[:,0] = tracks[['x','y']].to_numpy()
    path_xy[track,step] = base
    mask = np.arange(1,h.max()+1)[None] <= h[:,None]
    tau = np.arange(1,h.max()+1)[None]*.1
    progress = np.minimum(tau/(h[:,None]*.1),1.)
    basis = np.stack([coef*(1-progress)**(4-i)*progress**i for i,coef in enumerate([1,4,6,4,1])],-1) * tau[...,None]
    landing = tracks[['ball_land_x','ball_land_y']].to_numpy()
    attack = np.where(tracks.play_direction == 'right',1.,-1.)
    lateral = np.sign(landing[:,1]-path_xy[:,0,1]); lateral[lateral==0] = attack[lateral==0]
    return Split(rows,track,step,h,group,tracks.player_role.eq('Targeted Receiver').to_numpy(),path_xy,
                 tracks[['qb_x','qb_y']].to_numpy(),landing,np.column_stack([attack,lateral]),basis.astype('float32'),mask)


def contact(path, passer, landing, h, moving):
    j = np.arange(path.shape[1])[None,:]
    u = np.minimum(j/h[:,None],1.)
    T = h[:,None]*.1
    B = landing[:,None,:] + (1-u[...,None])*(passer-landing)[:,None,:] if moving else np.broadcast_to(landing[:,None,:], path.shape)
    z = 2*(1-u)+u+0.5*10.73*T*T*u*(1-u) if moving else np.ones_like(u)
    distance = np.linalg.norm(B-path,axis=-1)
    hazard = expit((1.5-distance)/.75)*expit((2.7-z)/.5)
    hazard = np.where(j<=h[:,None], hazard, 0.)
    prob, wait = np.zeros_like(u), np.zeros_like(u)
    for k in reversed(range(path.shape[1])):
        p = prob[:,k+1] if k+1<path.shape[1] else 0.
        e = wait[:,k+1] if k+1<path.shape[1] else 0.
        prob[:,k] = hazard[:,k]+(1-hazard[:,k])*p
        wait[:,k] = np.where(k<=h, (1-hazard[:,k])*(.1+e),0.)
    return B,z,distance,hazard,prob,wait


def anchor(a,h):
    j = h[:,None]*AN
    left = j.astype(int); right = np.minimum(left+1,h[:,None]); w = j-left
    n = np.arange(len(h))[:,None]
    if a.ndim==3:
        w = w[...,None]
    return (1-w)*a[n,left]+w*a[n,right]


def opponent_indices(prob, groups, receiver):
    n = len(groups); index = np.arange(n)
    chosen = np.full((n,5),n,int)
    receiver_count = np.bincount(groups,weights=receiver.astype(int))
    require((receiver_count<=1).all(),'Multiple targeted receivers')
    rec = np.full(len(receiver_count),n,int); rec[groups[receiver]]=index[receiver]
    chosen[~receiver] = rec[groups[~receiver],None]
    for k in range(5):
        best = np.full(len(rec),-np.inf); np.maximum.at(best,groups[~receiver],prob[~receiver,k])
        ids = np.where((~receiver)&(prob[:,k]==best[groups]),index,n)
        selected = np.full(len(rec),n,int); np.minimum.at(selected,groups,ids)
        chosen[receiver,k] = selected[groups[receiver]]
    return chosen


def make_features(s,moving):
    h, path = s.horizons,s.path
    B,z,dist,hazard,prob,wait = contact(path,s.passer,s.landing,h,moving)
    b, q = anchor(B,h), anchor(path,h)
    v = np.diff(path,axis=1)/.1
    velocity = anchor(np.concatenate((v[:,:1],v),axis=1),h)
    p, e, hh, d = [anchor(a,h) for a in (prob,wait,hazard,dist)]
    chosen = opponent_indices(p,s.groups,s.receiver); avail = chosen < len(h)
    take = np.minimum(chosen,len(h)-1); k = np.arange(5)[None,:]
    def other(a):
        return np.where(avail,a[take,k],0.)
    def vec(a,scale):
        return np.broadcast_to(a, q.shape)*s.axes[:,None,:]/scale
    target0 = path[:,0,None,:]; endpoint = path[np.arange(len(h)),h][:,None,:]
    progress = np.broadcast_to(AN,p.shape); dur = np.broadcast_to(h[:,None]*.1,p.shape)
    features = [vec(q-target0,10),vec(endpoint-q,10),vec(velocity,10),vec(s.landing[:,None,:]-q,10),
                vec(b-q,10),vec(np.where(avail[...,None],q[take,k]-q,0.),10)]
    scalars = [np.broadcast_to(s.receiver[:,None],p.shape),progress,dur/3,progress*dur/3,(1-progress)*dur/3,
               anchor(z,h)/4,d/10,hh,p,e/3,avail,other(d)/10,other(hh),other(p),other(e)/3,
               np.where(avail,p-other(p),0.),np.where(avail,e-other(e),0.)/3]
    x=np.concatenate(features+[np.stack(scalars,axis=-1)],axis=-1).astype('float32')
    require(np.isfinite(x).all(),'Nonfinite nominal flight features')
    return x
