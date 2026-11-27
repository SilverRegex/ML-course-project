"""Compute integrated proposals and this role backbone's intermediate release representation."""
from dataclasses import dataclass
import hashlib
import io
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNTIME = ROOT/'runtime/role_corridor_energy'
sys.path[:0] = [str(ROOT),str(ROOT/'research/joint_energy_decoder')]
from scene import SceneHead,expectation,objective,require,sha,write_json
from research.role_corridor_serving import predictor as serving

PROTOCOL='5ac575d1a19fd9578f538ac764dfba3d7810f126973403ebe274b30e9c390118'
HEAD_CODE='b63bd965f8decb47d51ca36cf11a30b32dfccbf05152d00964c9dac8b2b83626'
PRIMITIVE='6f6ab46094c9b805d71ac1cc51234bd336224ccca5abd46bc909f485ac92cea4'
SERVING='645c1fca0e13cb9851623432c76f6fad38e940e1fd44b3874ddddc81740203c5'
SPLIT=ROOT/'data/cache/leading_reference/split.json'
SPLIT_SHA='c0c979e0572556c80ade0f72bff93551b122d3b1900e326a132ab0989d6ea48a'
MANIFEST=ROOT/'data/cache/leading_reference/manifest.json'
MANIFEST_SHA='cd12c663f1a9205544bf151e216eb9c0fd4829ac033c6c1fcf2d9ddb7e4c1d45'
ARCHIVE=ROOT/'research/role_corridor/forecasts.parquet'
ARCHIVE_SHA='bd82a23d764fbefe7cc958518309128a4af44d2d381fea4412ba27f37c0ac1d0'
PILOT_SHA='79dcd1ec990f5bd5da1af4b28cc9a8138390f2d14abe528debd7606b2f9fffdd'
ARMS=('mean_mse','player_energy')
KEYS=serving.KEYS


def configure():
    require(os.getenv('CUDA_VISIBLE_DEVICES')=='' and len(os.sched_getaffinity(0))<=5,'Require at most five CPU cores')
    require(sha(HERE/'protocol.md')==PROTOCOL and sha(Path(serving.__file__))==SERVING and
            sha(ROOT/'research/joint_energy_decoder/scene.py')==HEAD_CODE and sha(ROOT/'src/nfl_primary_path_scores.py')==PRIMITIVE,'Changed protocol or source')
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)


def roster(split):
    require(sha(SPLIT)==SPLIT_SHA and sha(MANIFEST)==MANIFEST_SHA,'Wrong training split or raw-file identities')
    f=pd.DataFrame(json.loads(SPLIT.read_bytes())[split]).astype({'game_id':'int64','play_id':'int64'})
    count,weeks=(12544,set(range(1,17))) if split=='training' else (1559,{17,18})
    require(len(f)==count and set(f.week)==weeks and not f.duplicated(KEYS[:2]).any(),'Wrong play roster')
    return f,{r['path']:r['sha256'] for r in json.loads(MANIFEST.read_bytes())['dataset_files']}


def raw_table(kind,week,group,hashes):
    path=f'data/raw/train/{kind}_2023_w{week:02d}.csv';raw=(ROOT/path).read_bytes()
    require(hashlib.sha256(raw).hexdigest()==hashes[path],'Raw file identity changed')
    cols=serving.HISTORY if kind=='input' else KEYS+['x','y']
    frame=pd.read_csv(io.BytesIO(raw),usecols=cols).merge(group[KEYS[:2]],on=KEYS[:2],validate='many_to_one')
    require(not frame.duplicated(KEYS).any() and frame.groupby(KEYS[:2]).ngroups==len(group),'Incomplete play coverage')
    return frame


@dataclass
class Release:
    game:int
    play:int
    week:int
    inputs:serving.Play
    features:np.ndarray
    native:np.ndarray


def observed_plays(raw,group):
    # Pack the source track layout once per week. Use the same canonical motion and
    # raw-field geometry as the single-play callback; future request lengths are input fields.
    raw=raw.sort_values(KEYS[:2]+['player_to_predict','nfl_id','frame_id'],ascending=[True,True,False,True,True],ignore_index=True)
    groups=raw.groupby(KEYS[:2],sort=False).indices
    for r in group.itertuples(index=False):
        g=raw.iloc[groups[(r.game_id,r.play_id)]];meta=g.drop_duplicates('nfl_id');ids=meta.nfl_id.to_numpy();p=len(ids);n=int(meta.player_to_predict.sum());h=int(meta.num_frames_output.iloc[0]);role=meta.player_role.to_numpy()
        require(1<=n<=p<=22 and g.num_frames_output.eq(h).all() and g.play_direction.nunique()==1 and 1<=h<=48,'Bad request')
        clock=g.frame_id.to_numpy().reshape(p,-1);size=clock.shape[1]
        require(size>=2 and np.all(clock==clock[0]) and np.all(np.diff(clock[0])==1) and np.array_equal(g.nfl_id,np.repeat(ids,size)),'Gapped tracking input')
        require(np.array_equal(g.player_to_predict,np.repeat(np.arange(p)<n,size)) and np.array_equal(g.player_role,np.repeat(role,size))
                and sum(role=='Passer')==sum(role=='Targeted Receiver')==1 and np.isin(role[:n],serving.ROLES[:2]).all(),'Inconsistent player metadata')
        xy=g[serving.PHYSICAL].to_numpy(float);require(np.isfinite(xy).all() and np.all(xy[:,6:]==xy[0,6:]),'Nonfinite/changing release geometry')
        motion=xy[:,:6].copy().reshape(p,size,6);release=motion[:,-1,:2].copy();landing=xy[0,6:].copy();left=meta.play_direction.iloc[0]=='left'
        motion[...,4:]=(90.-motion[...,4:])%360.
        if left:motion[...,:2]=serving.FIELD-motion[...,:2];motion[...,4:]=(motion[...,4:]+180.)%360.
        parsed=serving.Play(ids,role,n,h,left,motion.astype('float32'),(serving.FIELD-landing if left else landing).astype('float32'),release,landing,np.arange(n*h))
        yield r.game_id,r.play_id,parsed


@torch.inference_mode()
def integrated_batch(cb,chunk,week):
    encoded=[serving.encode(p,cb.norm) for _,_,p in chunk]
    batch={k:torch.cat([item[k] for item in encoded]) for k in encoded[0]}
    captured=[];hook=cb.model.backbone.encoder.register_forward_hook(lambda _m,_args,out:captured.append(out))
    try:mean=cb.model(batch)['mean'].numpy()
    finally:hook.remove()
    require(len(captured)==1,'Expected the role model’s single release representation')
    context=captured[0].numpy();result=[]
    for j,(game,play,p) in enumerate(chunk):
        n,h=p.targets,p.horizon;sign=-1 if p.left else 1
        role_xy=p.release[:n,None,:]+sign*(mean[j,:n,:h].astype(float)*cb.std+cb.mean)
        native=serving.correct(p,role_xy,cb.weights)
        normalized=((native-p.release[:n,None,:])*sign-cb.mean)/cb.std
        times=np.minimum([0,7,15,31,47,h-1],h-1)
        x=np.column_stack((context[j,:n,:],normalized[:,times,:].reshape(n,12),np.full(n,h/48))).astype('float32')
        require(x.shape==(n,269) and np.isfinite(x).all() and np.isfinite(native).all(),'Invalid integrated features')
        result.append(Release(game,play,week,p,x,native))
    return result


def release_week(cb,raw,group,week):
    queue=[]
    for scene in observed_plays(raw,group):
        queue.append(scene)
        if len(queue)==64:
            yield from integrated_batch(cb,queue,week);queue=[]
    if queue:yield from integrated_batch(cb,queue,week)
