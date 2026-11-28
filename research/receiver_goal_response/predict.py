"""Recompute entire frozen trajectory predictors with a receiver-centered landing cue."""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from research.objective_transport.gateway import EqualMeanPredictor, GAUSSIAN_SHA, serving
from research.objective_transport.raw_replay import RAW
from research.seed_objective_ensemble.replay import request, seal
from research.energy_seed_mean.evaluate import KEYS, check, sha, dump
from research.role_energy_serving.predictor import ENERGY_SHA

PROTO='9ad4d2d4beb368706b15f4feb03eb5321226759d8a1c911616f1b7264d5c4712'
WEIGHTS = [GAUSSIAN_SHA, serving.ROLE_SHA, serving.HEAD_SHA, ENERGY_SHA]


def cue(endpoint, landing):
    delta = np.asarray(endpoint, dtype=float) - landing
    length = float(np.linalg.norm(delta))
    check(np.isfinite(length) and delta.shape == (2,), 'Invalid original field endpoint')
    return delta * (4 / length) if length > 4 else delta, length


def views(net, requests, obs):
    base = net.predict(requests, obs).to_numpy()
    metas = obs[['nfl_id','player_role','num_frames_output']].drop_duplicates()
    rec = metas[metas.player_role.eq('Targeted Receiver')]
    check(len(rec)==1 and metas.num_frames_output.nunique()==1, 'Ambiguous receiver or clock')
    receiver = requests.nfl_id.eq(rec.nfl_id.iat[0]).to_numpy()
    ending = receiver & requests.frame_id.eq(rec.num_frames_output.iat[0]).to_numpy()
    check(ending.sum()==1 and receiver.sum()==rec.num_frames_output.iat[0], 'Missing receiver endpoint')
    landing = obs[['ball_land_x','ball_land_y']].iloc[0].to_numpy(float)
    delta,size = cue(base[ending][0], landing)
    alternatives=[]
    for sign in (1.,-1.):
        pred=base.copy()
        if (~receiver).any():
            changed=obs.assign(ball_land_x=landing[0]+sign*delta[0], ball_land_y=landing[1]+sign*delta[1])
            pred[~receiver]=net.predict(requests,changed).to_numpy()[~receiver]
        alternatives.append(pred)
    check(all(np.isfinite(v).all() and np.array_equal(v[receiver],base[receiver]) for v in alternatives), 'Invalid candidate')
    return base, *alternatives, size, receiver


def worker(week,part,total,dest):
    check(week in RAW and 0<=part<total and os.getenv('CUDA_VISIBLE_DEVICES')=='', 'Invalid CPU shard')
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    source=ROOT/f'data/raw/train/input_2023_w{week}.csv'; check(sha(source)==RAW[week] and sha(HERE/'protocol.md')==PROTO, 'Wrong source')
    code=sha(Path(__file__));net=EqualMeanPredictor();folder=dest/f'w{week}_{part}';folder.mkdir(parents=True,exist_ok=False)
    abi=seal([source,folder,Path(sys.base_prefix),ROOT/'.venv-neural',Path('/usr/lib'),Path('/usr/share/zoneinfo'),Path('/sys/devices/system/cpu'),Path('/proc/cpuinfo')]);check(abi>0,'Require OS read isolation')
    for path in (ROOT/f'data/raw/train/output_2023_w{week}.csv',ROOT/'runtime/objective_transport/forecasts.parquet'):
        try:
            with path.open('rb') as stream:stream.read(1)
        except PermissionError:continue
        raise ValueError('Label or archive is readable during prediction')
    rng=np.random.default_rng(261128+week*10+part); frames=[]; cost=[0,0]; expected=0; tick=time.monotonic()
    def count(j):
        def hook(*args):cost[j]+=1
        return hook
    hooks=[net.integrated.corridor.model.backbone.encoder.register_forward_hook(count(0)),net.gaussian.encoder.register_forward_hook(count(1))]
    for j,((game,play),obs) in enumerate(pd.read_csv(source,usecols=serving.HISTORY).groupby(KEYS[:2],sort=True)):
        if j%total!=part:continue
        req,obs=request(game,play,obs,rng);base,plus,minus,size,receiver=views(net,req,obs);expected+=1+2*int((~receiver).any())
        row=req.assign(week=week,receiver=receiver,miss_yards=size)
        for n,v in [('native',base),('plus',plus),('minus',minus)]:row[[n+'_x',n+'_y']]=v
        frames.append(row)
    for hook in hooks: hook.remove()
    check(cost==[expected]*2,'Unaccounted recurrent inference');f=pd.concat(frames,ignore_index=True).sort_values(KEYS,ignore_index=True)
    check(not f.duplicated(KEYS).any(),'Duplicate raw request');path=folder/'points.parquet';f.to_parquet(path,index=False)
    dump(folder/'seal.json',dict(week=week,part=part,shards=total,plays=len(frames),rows=len(f),encoder_calls=cost,landlock=abi,source=code,protocol=PROTO,weights=WEIGHTS,input=RAW[week],points=sha(path),elapsed_seconds=time.monotonic()-tick));print(week,part,len(frames),len(f),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('week',type=int);ap.add_argument('part',type=int);ap.add_argument('total',type=int);ap.add_argument('dest',type=Path);a=ap.parse_args();worker(a.week,a.part,a.total,a.dest)
