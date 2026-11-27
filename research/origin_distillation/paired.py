"""Build the two observed origins and align them to the same post-release yard coordinates."""
from dataclasses import dataclass
import io
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNTIME = ROOT / 'runtime/origin_distillation'
sys.path[:0] = [str(ROOT / 'research' / name) for name in ('origin_innovation','decoder_adaptation','role_priority')]
import extract as origins
from run import context, packed_mean
from evaluate_discovery_final import KEYS, file_hash, load_inputs

PROTOCOL = '45fc6c0f8950382daad926991620ee1f2077d22023b5d6b72d560fd6638617cc'
MANIFEST = '827e5006dcfe18f3bbcf87be9d5400348dc351722a22762c1d5dee22f40364ef'
EXTRACTOR = '0e7640bdcfcd5df5d8d9b446db8ed85db044a3ee93b7668b58beae74ae2c5f6f'
ARMS = ('labels_only','release_teacher')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def manifest():
    src = origins.OUTPUT/'manifest.json'
    require(file_hash(HERE/'protocol.md')==PROTOCOL and file_hash(src)==MANIFEST and file_hash(Path(origins.__file__))==EXTRACTOR,
            'Changed protocol, extractor or source manifest')
    record = json.loads(src.read_bytes())
    require(origins.SHIFT==record['shift']==4 and record['checkpoint_sha256']==origins.CHECKPOINT_SHA,'Wrong source or shift')
    return record


def plays_for(split, record, checkpoint):
    cache, contract = load_inputs(origins.CACHE,checkpoint['conditions'],origins.norm)
    roster = cache[split]
    observations = {k:origins.observation_fields(cache['data'][k]) for k in roster.game_play_id}
    del cache
    plays = {}
    from hashlib import sha256
    for week, group in roster.groupby('week'):
        name = f'input_2023_w{week:02d}.csv'
        raw = (origins.RAW/name).read_bytes()
        require(sha256(raw).hexdigest()==record['raw_sha256'][name],'Raw history changed')
        history = pd.read_csv(io.BytesIO(raw),usecols=KEYS+['player_to_predict','player_role','play_direction','num_frames_output','x','y'])
        for play in origins.make_plays(history,group,observations,int(week)):
            plays[f'{play.game}_{play.play}'] = play
    require(set(plays)==set(roster.game_play_id) and roster.game_play_id.is_unique,'Incomplete play roster')
    return [plays[k] for k in roster.game_play_id], origins.SourceEncoder(contract)


def read_training_tables(record):
    tables = []
    for tail,cols in [('features',['release_x','release_y','pred_x','pred_y','eligible','horizon']),('labels',['x','y'])]:
        name = 'train_'+tail+'.parquet'
        path = origins.OUTPUT/name
        require(file_hash(path)==record['artifacts'][name],'Wrong training targets or teacher')
        table = pd.read_parquet(path,columns=KEYS+cols).set_index(KEYS,verify_integrity=True)
        tables.append(table)
    require(tables[0].index.equals(tables[1].index),'Teacher/label key mismatch')
    return tables[0].join(tables[1],validate='one_to_one')


def decode_postrelease(mean, shift, anchor, sign, target_mean, target_std):
    """Frame 1 uses output index `shift`; the anchor belongs to the observed origin."""
    return anchor[:,None,:] + sign[:,None,None]*(mean[:,shift:].double()*target_std + target_mean)


@dataclass
class Pairs:
    states: torch.Tensor
    early_states: torch.Tensor
    anchor: torch.Tensor
    early_anchor: torch.Tensor
    sign: torch.Tensor
    horizon: torch.Tensor
    eligible: torch.Tensor
    true_xy: torch.Tensor
    teacher_xy: torch.Tensor
    counts: np.ndarray
    target_mean: torch.Tensor
    target_std: torch.Tensor


@torch.no_grad()
def packed_states(model,encoder,plays,shift):
    inputs = encoder.inputs(plays,shift)
    require(set(inputs)=={'dynamic','static','player_mask'},'Unexpected encoder input')
    opts = torch.tensor([len(p.ids) for p in plays])
    requested = torch.arange(22)[None,:] < opts[:,None]
    return context(model,inputs)[requested]


def prepare(record,checkpoint,source):
    started=time.monotonic()
    plays,encoder = plays_for('training',record,checkpoint)
    require(len(plays)==12544 and {p.week for p in plays}==set(range(1,17)),'Wrong training split')
    counts = np.array([len(p.ids) for p in plays]); n=int(counts.sum())
    horizons=np.repeat([p.horizon for p in plays],counts)
    eligible=np.repeat([p.eligible for p in plays],counts)
    signs=np.repeat([1. if p.direction=='right' else -1. for p in plays],counts)
    frame=np.arange(int(horizons.max()))[None,:]; valid=frame<horizons[:,None]
    ids=np.concatenate([p.ids for p in plays]); tracks=np.repeat(np.arange(n),horizons)
    keys=pd.MultiIndex.from_arrays([np.repeat([p.game for p in plays],counts)[tracks],np.repeat([p.play for p in plays],counts)[tracks],
                                    ids[tracks],np.broadcast_to(frame,valid.shape)[valid]+1],names=KEYS)
    table=read_training_tables(record)
    require(keys.is_unique and len(keys)==len(table)==498849 and table.index.get_indexer(keys).min()>=0,'Missing or duplicated original future keys')
    table=table.reindex(keys)
    anchor=np.concatenate([p.prefix_xy[:,-1] for p in plays]); early=np.concatenate([p.prefix_xy[:,0] if p.eligible else p.prefix_xy[:,-1] for p in plays])
    require(np.array_equal(table[['release_x','release_y']],anchor[tracks]) and np.array_equal(table.eligible,eligible[tracks])
            and np.array_equal(table.horizon,horizons[tracks]) and eligible[tracks].sum()==498777,'Training release/eligibility mismatch')
    def pad(cols):
        a=np.zeros((n,48,2),np.float64);i,t=np.nonzero(valid);a[i,t]=table[cols].to_numpy();return torch.from_numpy(a)
    truth=pad(['x','y']);teacher=pad(['pred_x','pred_y'])
    states=torch.empty(n,256);early_states=torch.zeros_like(states);offsets=np.r_[0,counts.cumsum()]
    tm,ts=torch.from_numpy(encoder.mean),torch.from_numpy(encoder.std)
    max_delta=0.
    for i in range(0,len(plays),64):
        chunk=plays[i:i+64]; rows=slice(offsets[i],offsets[i+len(chunk)])
        release_state=packed_states(source,encoder,chunk,0);states[rows]=release_state
        idx=np.arange(offsets[i],offsets[i+len(chunk)])[eligible[rows]]
        if len(idx):early_states[idx]=packed_states(source,encoder,[p for p in chunk if p.eligible],4)
        with torch.no_grad():
            normalized=packed_mean(source,release_state,slice(None))
            coords=decode_postrelease(normalized,0,torch.from_numpy(anchor[rows]),torch.from_numpy(signs[rows]),tm,ts)
            mask=torch.arange(48)[None,:]<torch.from_numpy(horizons[rows])[:,None]
            max_delta=max(max_delta,float((coords[mask]-teacher[rows][mask]).abs().max()))
        if i%2048==0 or i+64>=len(plays):print(f'Prepared frozen views for {min(i+64,len(plays))}/{len(plays)} plays in {time.monotonic()-started:.1f}s',flush=True)
    require(max_delta<2e-4,'Training teacher output or keyed player ordering differs')
    return Pairs(states,early_states,torch.from_numpy(anchor),torch.from_numpy(early),torch.from_numpy(signs),torch.from_numpy(horizons),
                 torch.from_numpy(eligible),truth,teacher,counts,tm,ts),dict(plays=len(plays),eligible_plays=sum(p.eligible for p in plays),
                 games=len({p.game for p in plays}),tracks=n,rows=len(table),early_rows=int(eligible[tracks].sum()),
                 max_teacher_replay_difference_yards=max_delta,preparation_seconds=time.monotonic()-started)
