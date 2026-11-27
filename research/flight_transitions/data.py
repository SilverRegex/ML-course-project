"""Load direct release-time proposals and observation-only context separately from labels."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNTIME = ROOT / 'runtime/flight_transitions'
EXTRACTION = ROOT / 'runtime/origin_innovation/extraction'
PROTOCOL = '91081e655dca07e7b10de7d5583ecb5a99705f29ebacfbe6c8079d20cce647e7'
MANIFEST = '827e5006dcfe18f3bbcf87be9d5400348dc351722a22762c1d5dee22f40364ef'
KEYS = ['game_id','play_id','nfl_id','frame_id']
ALLOW = KEYS + ['week','player_role','play_direction','horizon','release_x','release_y','pred_x','pred_y']
FIELD = np.array([120.,53.3])


def require(condition, text):
    if not condition:
        raise ValueError(text)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def write_json(path, obj):
    with path.open('x') as f:
        json.dump(obj,f,indent=2,allow_nan=False)
        f.write('\n')


def sources():
    require(digest(HERE/'protocol.md')==PROTOCOL and digest(EXTRACTION/'manifest.json')==MANIFEST,'Changed protocol or manifest')
    manifest = json.loads((EXTRACTION/'manifest.json').read_bytes())
    path = ROOT/'data/cache/leading_reference/data.pkl'
    require(digest(path)==manifest['cache_sha256'],'Wrong release-observation cache')
    with path.open('rb') as f:
        cache = pickle.load(f)
    # Discard the original outcomes at the cache boundary. The model receives only the derived context tensor.
    observations = {k:{n:v[n] for n in ('i_info_df','i_data','ball_land_xy')} for k,v in cache['data'].items()}
    return manifest, observations


@dataclass
class Tracks:
    frame: pd.DataFrame
    x: torch.Tensor
    horizon: np.ndarray
    row_track: np.ndarray
    row_time: np.ndarray
    signs: np.ndarray


def geometry(tracks, observations):
    balls = np.empty((len(tracks),2))
    chords = np.empty_like(balls)
    for (game,play), ix in tracks.groupby(KEYS[:2],sort=False).indices.items():
        item = observations[f'{game}_{play}']
        ids = item['i_info_df'].nfl_id.to_numpy(np.int64)
        info = item['i_info_df']
        t = tracks.iloc[ix]
        slots = pd.Index(ids).get_indexer(t.nfl_id)
        require((slots>=0).all() and len(slots)==info.player_to_predict.sum() and info.player_to_predict.to_numpy()[slots].all()
                and np.array_equal(info.player_role.to_numpy()[slots],t.player_role),'Observed request mismatch')
        history = item['i_data'][slots,:,:2]
        attack = 1 if t.play_direction.iloc[0]=='right' else -1
        release = t[['release_x','release_y']].to_numpy()
        require(np.array_equal(history[:,-1], (release if attack==1 else FIELD-release).astype(np.float32)), 'Release geometry mismatch')
        ball = np.asarray(item['ball_land_xy'],np.float64)
        balls[ix] = ball if attack==1 else FIELD-ball
        n = min(3,history.shape[1]-1)
        require(n>0,'Missing release motion')
        chords[ix] = attack*(history[:,-1].astype(float)-history[:,-1-n].astype(float))/n
    return balls,chords


def read_context(split, manifest, observations):
    name = split+'_features.parquet'
    require(digest(EXTRACTION/name)==manifest['artifacts'][name],'Wrong proposal file')
    f = pd.read_parquet(EXTRACTION/name,columns=ALLOW).sort_values(KEYS,ignore_index=True)
    cov = manifest['coverage'][split]
    weeks = set(range(1,17)) if split=='train' else {17,18}
    require(set(f.week)==weeks and len(f)==cov['rows'] and f.game_id.nunique()==cov['games'] and not f.duplicated(KEYS).any()
            and set(f.player_role)=={'Defensive Coverage','Targeted Receiver'},'Wrong release requests')
    tracks = f[f.frame_id==1].reset_index(drop=True)
    lengths = tracks.horizon.to_numpy(np.int64)
    row = np.repeat(np.arange(len(tracks)),lengths)
    tick = f.frame_id.to_numpy(np.int64)-1
    require(len(row)==len(f) and np.array_equal(f[KEYS[:3]].to_numpy(),tracks[KEYS[:3]].to_numpy()[row])
            and np.array_equal(tick,np.arange(len(f))-np.repeat(np.cumsum(lengths)-lengths,lengths)), 'Gapped timeline')
    ball,chord = geometry(tracks,observations)
    release = tracks[['release_x','release_y']].to_numpy()
    attack = np.where(tracks.play_direction.eq('right'),1.,-1.)
    lateral = np.sign(ball[:,1]-release[:,1])
    signs = np.column_stack((attack,np.where(lateral==0,attack,lateral)))
    base = f[['pred_x','pred_y']].to_numpy()
    pos = np.zeros((len(tracks),int(lengths.max())+1,2),np.float64)
    pos[:,0] = release
    pos[row,tick+1] = base
    rec = tracks.player_role.eq('Targeted Receiver').to_numpy()
    rec_track = pd.Series(np.flatnonzero(rec),index=pd.MultiIndex.from_frame(tracks.loc[rec,KEYS[:2]]))
    require(rec_track.index.is_unique and len(rec_track)==cov['plays'],'Ambiguous targeted receiver')
    rx = rec_track.reindex(pd.MultiIndex.from_frame(tracks[KEYS[:2]])).to_numpy(np.int64)
    require(np.array_equal(lengths[rx],lengths),'Receiver clock differs')
    step = base-pos[row,tick]
    prev = np.where((tick==0)[:,None],chord[row],pos[row,tick]-pos[row,np.maximum(0,tick-1)])
    canonical_release = np.where(signs>0,release,FIELD-release)
    vectors = [(base-release[row])/10, step, prev, (pos[row,lengths[row]]-base)/10,
               (pos[rx[row],tick+1]-base)/10, (ball[row]-base)/10]
    features = np.column_stack([rec[row],(tick+1)/20,lengths[row]/20,(lengths[row]-tick-1)/20,(tick+1)/lengths[row],
                                *(v*signs[row] for v in vectors),canonical_release[row]/(FIELD/2)-1,chord[row]*signs[row]])
    require(features.shape==(len(f),21) and np.isfinite(features).all(),'Invalid transition context')
    packed = np.zeros((len(tracks),int(lengths.max()),21),np.float32)
    packed[row,tick] = features
    return Tracks(f,torch.from_numpy(packed),lengths,row,tick,signs)


def label_rows(split, manifest, tracks):
    name = split+'_labels.parquet'
    require(digest(EXTRACTION/name)==manifest['artifacts'][name],'Wrong label file')
    raw = pd.read_parquet(EXTRACTION/name).sort_values(KEYS,ignore_index=True)
    require(raw[KEYS].equals(tracks.frame[KEYS]) and np.isfinite(raw[['x','y']]).all().all(),'Label keys or coordinates differ')
    return raw


def training_targets(manifest,tracks):
    raw = label_rows('train',manifest,tracks)
    residual = (raw[['x','y']].to_numpy()-tracks.frame[['pred_x','pred_y']].to_numpy())*tracks.signs[tracks.row_track]
    padded = np.zeros((*tracks.x.shape[:2],2),np.float32)
    padded[tracks.row_track,tracks.row_time] = residual
    return torch.from_numpy(padded)
