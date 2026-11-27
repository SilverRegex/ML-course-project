"""Read hash-pinned role proposals and verified raw weekly release histories."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]; OUT=ROOT/'runtime/non_target_routes'
KEY=['game_id','play_id','nfl_id','frame_id']; PLAY=KEY[:2]; FIELD=np.array([120.,53.3])
PROTOCOL='ff13bb68f463b211e99907afdc952656671f3dbf7ab0500101e3edcb3ce3d3ad'
BASE='b364c74f975118bf26547029b4cd13ab23103979cff90a9b0edc5be861609287'
ARM=('constant','learned')


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def dump(p,obj):p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')


def source(split):
    if (len(os.sched_getaffinity(0))>5 or os.getenv('CUDA_VISIBLE_DEVICES')!='' or sha(HERE/'protocol.md')!=PROTOCOL):raise ValueError('Resource policy or frozen protocol mismatch')
    receipt=json.loads((ROOT/'research/role_corridor/result.json').read_bytes()); record=receipt['proposals']['splits'][split]
    p=ROOT/f'runtime/role_corridor/{split}_features.parquet'
    if receipt['source_checkpoint_sha256']!=BASE or sha(p)!=record['sha256']:raise ValueError('Role proposal source changed')
    rows=pd.read_parquet(p).sort_values(KEY).reset_index(drop=True)
    if rows.duplicated(KEY).any() or len(rows)!=record['rows']:raise ValueError('Invalid role keys')
    table=rows.drop_duplicates(KEY[:3]); byplay={k:v for k,v in table.groupby(PLAY,sort=False)}
    scenes={}; hashes={}
    for w in record['weeks']:
        name=f'input_2023_w{w:02d}.csv';file=ROOT/'data/raw/train'/name;hashes[name]=sha(file)
        if hashes[name]!=receipt['raw_input_sha256'][name]:raise ValueError('Weekly tracking source changed')
        raw=pd.read_csv(file,usecols=KEY+['x','y','player_role','player_to_predict','play_direction','num_frames_output'])
        raw=raw.sort_values(KEY); local=0
        for k,group in raw.groupby(PLAY,sort=False):
            if k not in byplay:continue
            tr=byplay[k];ids=group.nfl_id.unique();n=len(ids);t=len(group)//n
            g=group.reset_index(drop=True); meta=g.iloc[::t]; h=int(meta.num_frames_output.iloc[0]);left=meta.play_direction.iloc[0]=='left';sign=-1. if left else 1.
            clock=g.frame_id.to_numpy().reshape(n,t);positions=g[['x','y']].to_numpy().reshape(n,t,2);roles=meta.player_role.to_numpy();request=meta.player_to_predict.to_numpy()
            if (not np.array_equal(g.nfl_id.to_numpy(),np.repeat(ids,t)) or (clock!=clock[:1]).any() or (np.diff(clock,axis=1)!=1).any()
                    or not np.isfinite(positions).all() or not np.array_equal(g.player_role,np.repeat(roles,t)) or not np.array_equal(g.player_to_predict,np.repeat(request,t))
                    or not g.play_direction.eq(meta.play_direction.iloc[0]).all() or not g.num_frames_output.eq(h).all()):raise ValueError('Invalid raw observation clock or roles')
            if (not np.array_equal(ids[request],tr.nfl_id) or not np.array_equal(roles[request],tr.player_role) or not tr.horizon.eq(h).all()
                    or not tr.play_direction.eq(meta.play_direction.iloc[0]).all() or not np.array_equal(positions[request,-1],tr[['release_x','release_y']])): raise ValueError('Role proposal/request anchor mismatch')
            canonical=FIELD-positions if left else positions;runner=roles=='Other Route Runner';defender=(roles=='Defensive Coverage') & request
            if (runner&request).any():raise ValueError('Unexpected requested non-target runner')
            scenes[k]=(ids[runner],canonical[runner],ids[defender],canonical[defender],sign,h);local+=1
        print(f'{split}: verified {name}, {local} retained plays',flush=True)
    if set(scenes)!=set(byplay):raise ValueError('Missing release histories')
    return rows,scenes,dict(role_proposal_sha256=record['sha256'],raw_input_sha256=hashes,plays=len(scenes),games=rows.game_id.nunique(),rows=len(rows))


def labels(rows,split):
    hashes=json.loads((ROOT/'research/role_corridor/result.json').read_bytes())['raw_input_sha256']; parts=[]; used={}
    for w,s in rows.groupby('week'):
        name=f'output_2023_w{w:02d}.csv'; p=ROOT/'data/raw/train'/name;used[name]=sha(p)
        if used[name]!=hashes[name]:raise ValueError('Raw weekly target source changed')
        y=pd.read_csv(p,usecols=KEY+['x','y']);y['week']=w
        if split=='train':y=y.merge(s[PLAY].drop_duplicates(),on=PLAY,validate='many_to_one')
        parts.append(y)
    raw=pd.concat(parts).sort_values(KEY).reset_index(drop=True)
    if not raw[KEY+['week']].equals(rows[KEY+['week']]) or raw.duplicated(KEY).any():raise ValueError('Raw key universe mismatch')
    return raw[['x','y']].to_numpy(),used
