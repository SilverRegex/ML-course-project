"""Rebuild the integrated base before computing release-only reaction features."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from geometry import features

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OUT=ROOT/'runtime/perceptual_reaction';ROLE=ROOT/'runtime/role_corridor'
sys.path.insert(0,str(ROOT))
from research.flight_corridor import features as corridor

REG='4a72ad02325a7b48e033ef2f9709e0c3929354d9cf2835b106862d2e3c77f3c2'
ROLE_SHA='b364c74f975118bf26547029b4cd13ab23103979cff90a9b0edc5be861609287'
HEAD_SHA='c15820398fcc01cb79fe0ba920abcd2b55c06daf826ca39333f9106c6d3684cc'
UP_SHA='82e43868d034d6a61986c94523ef88dff2ed59af3c811ecb20b6c0204059b88d'
KEY=corridor.KEY; MODES=('control','view')


def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def dump(path,obj):path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')


def guard():
    if len(os.sched_getaffinity(0))>4 or os.environ.get('CUDA_VISIBLE_DEVICES')!='' or sha(HERE/'protocol.md')!=REG:
        raise ValueError('Use frozen protocol on up to four local CPUs with empty CUDA visibility')


def originals():
    guard(); receipt=ROOT/'research/role_corridor/result.json'
    if sha(receipt)!=UP_SHA or sha(ROLE/'role_final.pt')!=ROLE_SHA or sha(ROLE/'moving.pt')!=HEAD_SHA:raise ValueError('Integrated parent differs')
    r=json.loads(receipt.read_bytes())
    if sha(Path(corridor.__file__))!=r['prerequisites_sha256']['research/flight_corridor/features.py']:raise ValueError('Corridor builder changed')
    return r


def load_proposals(split,r):
    coverage=r['proposals']['splits']; manifest=dict(coverage=coverage,raw_sha256=r['raw_input_sha256'],
        artifacts={f'{k}_features.parquet':v['sha256'] for k,v in coverage.items()})
    # Bind the upstream loader to the role tables, only inside this experiment's process.
    old=corridor.EXTRACT
    try:
        corridor.EXTRACT=ROLE
        scene=corridor.load_split(split, manifest)
    finally:corridor.EXTRACT=old
    state=torch.load(ROLE/'moving.pt',weights_only=True,map_location='cpu');w=state['state_dict']
    if (state['inputs'],state['arm'],state['protocol_sha256'])!=(29,'moving',r['protocol_sha256']):raise ValueError('Wrong readout identity')
    with torch.inference_mode():
        feat=torch.from_numpy(corridor.make_features(scene,True));hidden=F.silu(F.linear(feat,w['hidden.weight'],w['hidden.bias']))
        v=1.5*F.linear(hidden,w['coeff.weight'],w['coeff.bias']).tanh()
        correction=torch.bmm(torch.from_numpy(scene.basis),v).numpy()*scene.axes[:,None]
    scene.path[:,1:]+=correction
    xy=scene.path[scene.track,scene.step].copy()
    if split=='dev':
        path=ROOT/'research/role_corridor/forecasts.parquet'
        if sha(path)!=r['predictions_sha256']:raise ValueError('Integrated forecast archive changed')
        archived=pd.read_parquet(path,columns=KEY+['moving_x','moving_y'])
        if not scene.rows[KEY].equals(archived[KEY]):raise ValueError('Integrated dev keys differ')
        np.testing.assert_allclose(xy,archived[['moving_x','moving_y']].to_numpy(),atol=2e-7,rtol=0)
    return scene,xy


def release_orientations(scene,r):
    pieces=[]
    for wk,group in scene.rows.groupby('week'):
        name=f'input_2023_w{wk:02d}.csv';path=ROOT/'data/raw/train'/name
        if sha(path)!=r['raw_input_sha256'][name]:raise ValueError('Weekly observations changed')
        raw=pd.read_csv(path,usecols=KEY+['o','x','y','player_to_predict','player_role'])
        at_release=raw.frame_id.eq(raw.groupby(KEY[:2]).frame_id.transform('max')) & raw.player_to_predict
        piece=raw.loc[at_release,KEY[:3]+['o','x','y','player_role']]
        pieces.append(piece)
    obs=pd.concat(pieces);tracks=scene.rows.drop_duplicates(KEY[:3]); checked=tracks.merge(obs,on=KEY[:3],how='left',validate='one_to_one',suffixes=('','_raw'),sort=False)
    if not np.array_equal(checked[KEY[:3]],tracks[KEY[:3]]) or not np.array_equal(checked[['x','y']],tracks[['release_x','release_y']]) or not np.array_equal(checked.player_role,checked.player_role_raw):raise ValueError('Release orientation join differs')
    return checked.o.to_numpy()


def build(split):
    r=originals();s,base=load_proposals(split,r); o=release_orientations(s,r);d=np.flatnonzero(~s.receiver)
    parts=[]
    for start in range(0,len(d),512):
        ix=d[start:start+512]; f=features(s.path[ix],s.passer[ix],s.landing[ix],s.horizons[ix],o[ix]);parts.append(f[s.mask[ix]])
    x=np.concatenate(parts);row_idx=np.flatnonzero(~s.receiver[s.track]); hs=s.horizons[d];plays=s.groups[d]
    if len(x)!=len(row_idx) or not np.array_equal(s.track[row_idx],np.repeat(d,hs)):raise ValueError('Lost defender rows')
    data=dict(x=x,hs=hs,plays=plays);meta=dict(defender_rows=len(x),defender_tracks=len(d),missing_orientation=int((~np.isfinite(o[d])).sum()),
        total_rows=len(base),plays=int(s.groups.max()+1),games=s.rows.game_id.nunique(),weeks=sorted(map(int,s.rows.week.unique())))
    return s.rows,base,row_idx,data,meta


def truth(rows,split):
    r=json.loads((ROOT/'research/role_corridor/result.json').read_bytes());parts=[];hashes={}
    for w,g in rows.groupby('week'):
        name=f'output_2023_w{w:02d}.csv';path=ROOT/'data/raw/train'/name; hashes[name]=sha(path)
        if hashes[name]!=r['raw_input_sha256'][name]:raise ValueError('Raw targets changed')
        y=pd.read_csv(path,usecols=KEY+['x','y']).assign(week=w)
        if split=='train':y=y.merge(g[KEY[:2]].drop_duplicates(),on=KEY[:2],validate='many_to_one')
        parts.append(y)
    y=pd.concat(parts).sort_values(KEY).reset_index(drop=True)
    if y.duplicated(KEY).any() or not y[KEY+['week']].equals(rows[KEY+['week']]):raise ValueError('Raw target request mismatch')
    return y[['x','y']].to_numpy(),hashes


def prepare():
    start=time.monotonic();torch.set_num_threads(2);rows,base,ix,data,meta=build('train');y,hashes=truth(rows,'train')
    if (len(ix),len(y),meta['plays'],meta['games'])!=(356646,498849,12544,240):raise ValueError('Incomplete training coverage')
    data['y']=(y[ix]-base[ix]).astype('float32');dest=OUT/'train.npz';np.savez(dest,**data)
    dump(HERE/'training_data.json',dict(**meta,protocol_sha256=REG,training_sha256=sha(dest),raw_target_sha256=hashes,
        training_base_rmse_yards=float(np.mean((y-base)**2)**.5),source_sha256={p.name:sha(p) for p in (HERE/'data.py',HERE/'geometry.py')},wall_seconds=time.monotonic()-start))
    print(meta,flush=True)

if __name__=='__main__':prepare()
