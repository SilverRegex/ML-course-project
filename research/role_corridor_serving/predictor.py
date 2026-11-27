"""One-play CPU inference for the fixed role model and moving-corridor readout."""
from dataclasses import dataclass
import hashlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import polars as pl
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from nfl_role_decomposition import RoleDecompositionModel
from research.flight_corridor.features import make_features

ROLE_PATH = ROOT / 'runtime/role_corridor/role_final.pt'
HEAD_PATH = ROOT / 'research/role_corridor/moving.pt'
ROLE_SHA = 'b364c74f975118bf26547029b4cd13ab23103979cff90a9b0edc5be861609287'
HEAD_SHA = 'c15820398fcc01cb79fe0ba920abcd2b55c06daf826ca39333f9106c6d3684cc'
NORM_SHA = 'cc08c0d2e8b077ce40793cb8ff8ad2ca22f1ce0c32e56142cb6e6ed7edf90aaf'
KEYS = ['game_id', 'play_id', 'nfl_id', 'frame_id']
PHYSICAL = ['x', 'y', 's', 'a', 'dir', 'o', 'ball_land_x', 'ball_land_y']
META = ['play_direction', 'num_frames_output', 'player_to_predict', 'player_role']
HISTORY = KEYS + META + PHYSICAL
ROLES = ['Defensive Coverage', 'Targeted Receiver', 'Passer', 'Other Route Runner']
DYNAMIC = ['x', 'y', 'ori_sin', 'ori_cos', 'ball_land_x_dx', 'ball_land_y_dy',
           'receiver_dx', 'receiver_dy', 'dir_sin_s', 'dir_cos_s']
FIELD = np.array([120., 53.3])


def load_pinned(path, expected):
    with Path(path).open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
            raise ValueError(f'Unexpected weight checksum for {path}')
        stream.seek(0)
        return torch.load(stream, map_location='cpu', weights_only=True)


def select_columns(frame, columns, name):
    if not isinstance(frame, (pd.DataFrame, pl.DataFrame)):
        raise TypeError(f'{name} must be a pandas or Polars DataFrame')
    missing = set(columns).difference(frame.columns)
    if missing or len(set(frame.columns)) != len(frame.columns):
        raise ValueError(f'{name} has missing or duplicate columns: {sorted(missing)}')
    if isinstance(frame, pl.DataFrame):
        return frame.select(columns).to_pandas()
    return frame.loc[:, columns].reset_index(drop=True).copy()


def positive_ints(values, name):
    converted = pd.to_numeric(values, errors='raise')
    if (pd.api.types.is_bool_dtype(converted.dtype) or converted.isna().any() or
            not pd.api.types.is_integer_dtype(converted.dtype) or (converted <= 0).any() or
            converted.max() > np.iinfo(np.int64).max):
        raise ValueError(f'{name} must contain positive int64 keys')
    return converted.to_numpy(dtype=np.int64)


@dataclass
class Play:
    ids: np.ndarray          # real targets first, sorted by numeric nfl_id within each group
    roles: np.ndarray
    targets: int
    horizon: int
    left: bool
    motion: np.ndarray       # canonical float32 [players, frames, x/y/s/a/mathdir/matho]
    ball: np.ndarray         # canonical float32
    release: np.ndarray      # original field float64, all players
    landing: np.ndarray      # original field float64
    take: np.ndarray         # flattened player-major trajectory -> incoming request order


def parse_play(test, test_input):
    req = select_columns(test, KEYS + (['id'] if 'id' in test.columns else []), 'request')
    obs = select_columns(test_input, HISTORY, 'history')
    if req.empty or obs.empty:
        raise ValueError('Require nonempty requests and observed history for one play')
    if 'id' in req and (req.id.isna().any() or req.id.duplicated().any()):
        raise ValueError('Missing or duplicate request id')
    for name, frame in [('request', req), ('history', obs)]:
        for key in KEYS:
            frame[key] = positive_ints(frame[key], f'{name}.{key}')
        if frame.duplicated(KEYS).any():
            raise ValueError(f'Duplicate {name} player/frame key')
        if frame[KEYS[:2]].drop_duplicates().shape[0] != 1:
            raise ValueError(f'{name} must contain exactly one play')
    if tuple(req[KEYS[:2]].iloc[0]) != tuple(obs[KEYS[:2]].iloc[0]):
        raise ValueError('Request and history play keys differ')
    obs['num_frames_output'] = positive_ints(obs.num_frames_output, 'num_frames_output')
    if (obs.num_frames_output.nunique() != 1 or obs.num_frames_output.iloc[0] > 48 or
            obs.play_direction.nunique(dropna=False) != 1 or not obs.play_direction.isin(['left','right']).all()):
        raise ValueError('Invalid request horizon or play direction')
    if (not pd.api.types.is_bool_dtype(obs.player_to_predict.dtype) or obs.player_to_predict.isna().any()
            or not obs.player_role.isin(ROLES).all()):
        raise ValueError('Invalid prediction flag or player role')
    if obs.groupby('nfl_id')[['player_role','player_to_predict']].nunique().gt(1).any().any():
        raise ValueError('Player role or prediction flag changed during history')
    raw = obs.sort_values(['player_to_predict','nfl_id','frame_id'], ascending=[False,True,True])
    roster = raw.drop_duplicates('nfl_id'); ids = roster.nfl_id.to_numpy(); p = len(ids)
    frames = np.unique(raw.frame_id); h = int(raw.num_frames_output.iloc[0]); n = int(roster.player_to_predict.sum())
    if not (1 <= n <= p <= 22 and len(frames) >= 2 and len(raw) == p*len(frames) and np.all(np.diff(frames)==1)):
        raise ValueError('Incomplete observed player histories, clock, or roster')
    roles = roster.player_role.to_numpy()
    if (roles=='Passer').sum()!=1 or (roles=='Targeted Receiver').sum()!=1:
        raise ValueError('Exactly one observed passer and one observed targeted receiver are required')
    if not np.isin(roles[:n], ROLES[:2]).all():
        raise ValueError('Moving corridor supports requested defenders and targeted receiver')
    slots = pd.Index(ids[:n]).get_indexer(req.nfl_id)
    step = req.frame_id.to_numpy()
    if (len(req) != n*h or (slots < 0).any() or (step > h).any()):
        raise ValueError('Missing or unexpected request player/frame keys')
    flat = raw[PHYSICAL].to_numpy(dtype=np.float64)
    if not np.isfinite(flat).all() or not (flat[:,6:] == flat[0,6:]).all():
        raise ValueError('Invalid tracking values or inconsistent landing point')
    motion = flat[:,:6].copy().reshape(p,len(frames),6)
    release = motion[:,-1,:2].copy(); landing = flat[0,6:].copy()
    left = raw.play_direction.iloc[0]=='left'
    motion[...,4:6] = (90.-motion[...,4:6]) % 360.
    if left:
        motion[...,:2] = FIELD-motion[...,:2]; motion[...,4:6] = (motion[...,4:6]+180.)%360.
    return Play(ids,roles,n,h,left,motion.astype(np.float32),
                (FIELD-landing if left else landing).astype(np.float32),release,landing,slots*h+step-1)


def encode(play, norm):
    """Reproduce the checkpoint's source dynamic channels and broadcast static padding."""
    m=play.motion[:,-20:]; p,t=m.shape[:2]; rec=int(np.flatnonzero(play.roles=='Targeted Receiver')[0])
    qb=int(np.flatnonzero(play.roles=='Passer')[0]); v=np.deg2rad(m[...,4]); facing=np.deg2rad(m[...,5])
    raw=np.stack((m[...,0],m[...,1],np.sin(facing),np.cos(facing),play.ball[0]-m[...,0],
                  play.ball[1]-m[...,1],m[rec,:,0]-m[...,0],m[rec,:,1]-m[...,1],
                  np.sin(v)*m[...,2],np.cos(v)*m[...,2]),axis=-1)
    def scale(x,names):
        means=np.array([norm['feature_mean'][k] for k in names]);std=np.array([norm['feature_std'][k] for k in names])
        return (x-means)/std
    dynamic=np.zeros((22,20,10),np.float32); dynamic[:p,-t:]=scale(raw,DYNAMIC)
    static=np.zeros((22,12),np.float32);static[np.arange(p),[ROLES.index(r) for r in play.roles]]=1.
    static[:,4]=scale(play.horizon,['num_frame_output']);static[:,5]=-1.
    static[:,6:8]=scale(m[qb,-1,:2],['passer_last_x','passer_last_y'])
    static[:,8:10]=scale(play.ball,['ball_land_x','ball_land_y'])
    static[:p,10:12]=scale(m[:,-1,:2],['player_last_x','player_last_y'])
    return dict(dynamic=torch.from_numpy(dynamic[None]),static=torch.from_numpy(static[None]),
                history_mask=(torch.arange(20)>=20-t)[None], player_mask=(torch.arange(22)<p)[None],
                requested_player_mask=(torch.arange(22)<play.targets)[None], forecast_horizon=torch.tensor([play.horizon]))


@dataclass
class CorridorInputs:
    horizons: np.ndarray
    path: np.ndarray
    passer: np.ndarray
    landing: np.ndarray
    axes: np.ndarray
    groups: np.ndarray
    receiver: np.ndarray


def correct(play, proposal, weights):
    n,h=proposal.shape[:2]; release=play.release[:n];attack=-1. if play.left else 1.
    lateral=np.sign(play.landing[1]-release[:,1]);lateral[lateral==0]=attack
    axes=np.column_stack([np.full(n,attack),lateral]); clock=np.arange(1,h+1)[None]*.1
    progress=np.minimum(clock/(h*.1),1.)
    basis=np.stack([c*(1-progress)**(4-i)*progress**i for i,c in enumerate([1,4,6,4,1])],-1)*clock[...,None]
    scene=CorridorInputs(np.full(n,h),np.concatenate((release[:,None],proposal),axis=1),
                         np.broadcast_to(play.release[play.roles=='Passer'],(n,2)),
                         np.broadcast_to(play.landing,(n,2)),axes,np.zeros(n,dtype=int),play.roles[:n]=='Targeted Receiver')
    x=torch.from_numpy(make_features(scene,moving=True))
    hidden=F.silu(F.linear(x,weights['hidden.weight'],weights['hidden.bias']))
    velocity=1.5*F.linear(hidden,weights['coeff.weight'],weights['coeff.bias']).tanh()
    correction=torch.bmm(torch.from_numpy(np.broadcast_to(basis,(n,h,5)).astype(np.float32)),velocity).numpy()*axes[:,None]
    return proposal+correction


class RoleCorridorPredictor:
    """Load once, then call predict(test, test_input) for each gateway play."""
    def __init__(self, role_path=ROLE_PATH, readout_path=HEAD_PATH):
        ck=load_pinned(role_path,ROLE_SHA); head=load_pinned(readout_path,HEAD_SHA)
        if (ck['model'],ck['epoch'],ck['selection'],ck['model_kind'],ck['controls']) != ('discovery_role_decomposition',120,'fixed_final_pass','ema',{'mode':'role'}):
            raise ValueError('Wrong role checkpoint identity')
        self.norm=ck['conditions']['normalization']
        if self.norm['contract_sha256']!=NORM_SHA or self.norm['feature_names']!=DYNAMIC or head['arm']!='moving' or head['inputs']!=29:
            raise ValueError('Wrong feature or normalization contract')
        with torch.random.fork_rng(devices=[]):
            self.model=RoleDecompositionModel(hidden_dim=ck['hidden_dim'],**ck['controls']).cpu().eval().requires_grad_(False)
        self.model.load_state_dict(ck['state_dict'],strict=True)
        self.weights=head['state_dict']
        self.mean=np.array([self.norm['target_mean'][k] for k in ('dx','dy')]); self.std=np.array([self.norm['target_std'][k] for k in ('dx','dy')])

    @torch.inference_mode()
    def predict(self, test, test_input):
        play=parse_play(test,test_input)
        mean=self.model(encode(play,self.norm))['mean'][0,:play.targets,:play.horizon].numpy().astype(np.float64)
        proposal=play.release[:play.targets,None]+(-1. if play.left else 1.)*(mean*self.std+self.mean)
        xy=correct(play,proposal,self.weights).reshape(-1,2)[play.take]
        if not np.isfinite(xy).all():raise FloatingPointError('Nonfinite forecast')
        return pd.DataFrame(xy,columns=['x','y'])
