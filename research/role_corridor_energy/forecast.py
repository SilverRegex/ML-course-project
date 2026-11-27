"""Seal native and adapted release forecasts with development targets and archives unreadable."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from release_data import (ARCHIVE,ARMS,HERE,KEYS,MANIFEST,PROTOCOL,ROOT,RUNTIME,SPLIT,SceneHead,configure,
                          raw_table,release_week,require,roster,serving,sha,write_json)
sys.path.insert(0,str(ROOT/'research/episodic_release_adapter'))
from predict import seal


@torch.inference_mode()
def emit(chunk, heads, frames, probs, offsets, timings):
    nmax=max(r.inputs.targets for r in chunk);x=torch.zeros(len(chunk),nmax,269);length=torch.zeros(len(chunk),nmax,dtype=torch.long)
    for j,r in enumerate(chunk):
        n=r.inputs.targets;x[j,:n]=torch.from_numpy(r.features);length[j,:n]=r.inputs.horizon
    atoms={};weights={}
    for arm,head in heads.items():
        start=time.monotonic();d,logits,_=head(x,length);atoms[arm]=d.numpy();weights[arm]=logits.double().softmax(-1).numpy();timings[arm]+=time.monotonic()-start
    for j,r in enumerate(chunk):
        p=r.inputs;n,h=p.targets,p.horizon;sign=-1 if p.left else 1;xy=r.native.reshape(-1,2)
        row=dict(game_id=r.game,play_id=r.play,nfl_id=np.repeat(p.ids[:n],h),frame_id=np.tile(np.arange(1,h+1),n),week=r.week,horizon=h,
                 player_role=np.repeat(p.roles[:n],h),play_direction='left' if p.left else 'right',native_x=xy[:,0],native_y=xy[:,1]);pr=dict(game_id=r.game,play_id=r.play)
        for arm in heads:
            d=sign*atoms[arm][j,:,:n,:h].reshape(4,-1,2).transpose(1,0,2);w=weights[arm][j];offsets[arm].append(d)
            point=xy+np.einsum('k,rkd->rd',w,d);row[arm+'_x'],row[arm+'_y']=point.T
            for k in range(4):pr[f'{arm}_{k}']=w[k]
        frames.append(pd.DataFrame(row));probs.append(pr)


def predict(fit_dir,output):
    configure();output.mkdir(parents=True,exist_ok=False)
    project=[SPLIT,MANIFEST,serving.ROLE_PATH,serving.HEAD_PATH,fit_dir/'fit.json',HERE/'protocol.md',Path(__file__),HERE/'fit.py',HERE/'release_data.py',
             ROOT/'research/flight_corridor/features.py',Path(serving.__file__),ROOT/'src/nfl_role_decomposition.py',
             *[fit_dir/(a+'.pt') for a in ARMS],*[ROOT/f'data/raw/train/input_2023_w{w}.csv' for w in (17,18)]]
    libs=[Path(sys.base_prefix),ROOT/'.venv-neural',Path('/usr/lib'),Path('/usr/share/zoneinfo'),Path('/sys/devices/system/cpu'),Path('/proc/cpuinfo')]
    abi=seal(project+libs+[output]);denied=[]
    for p in [ROOT/f'data/raw/train/output_2023_w{w}.csv' for w in (17,18)]+[ARCHIVE,ROOT/'runtime/role_corridor/dev_features.parquet',ROOT/'data/cache/leading_reference/data.pkl']:
        try:
            if p.suffix=='.parquet':pq.ParquetFile(p)
            else:
                with p.open('rb') as stream:stream.read(1)
        except PermissionError:denied.append(str(p.relative_to(ROOT)))
        else:raise RuntimeError('Unexpected development-data access: '+str(p))
    start=time.monotonic();fit=json.loads((fit_dir/'fit.json').read_bytes());require(fit['protocol_sha256']==PROTOCOL and all(sha(ROOT/n)==v for n,v in fit['code_sha256'].items()),'Wrong fit sources')
    cb=serving.RoleCorridorPredictor();models={}
    for arm in ARMS:
        path=fit_dir/(arm+'.pt');require(sha(path)==fit['fits'][arm]['checkpoint_sha256'],'Wrong head checkpoint');ck=torch.load(path,map_location='cpu',weights_only=True)
        require(ck['arm']==arm and ck['protocol_sha256']==PROTOCOL and ck['role_sha256']==serving.ROLE_SHA and ck['corridor_sha256']==serving.HEAD_SHA,'Wrong head provenance')
        models[arm]=SceneHead().eval().requires_grad_(False);models[arm].load_state_dict(ck['state_dict'],strict=True)
    f,files=roster('validation');parts=[];probs=[];offsets={a:[] for a in ARMS};timings={a:0. for a in ARMS};batch=[];raw_ids={}
    for week,group in f.groupby('week'):
        raw=raw_table('input',week,group,files);raw_ids[str(week)]=files[f'data/raw/train/input_2023_w{week:02d}.csv']
        for rec in release_week(cb,raw,group,week):
            batch.append(rec)
            if len(batch)==64:emit(batch,models,parts,probs,offsets,timings);batch=[]
        print(f'Regenerated {len(group)} game/play releases in week {week}',flush=True)
    if batch:emit(batch,models,parts,probs,offsets,timings)
    unsorted=pd.concat(parts,ignore_index=True);frame=unsorted.sort_values(KEYS);order=frame.index.to_numpy();frame=frame.reset_index(drop=True)
    require(len(frame)==62758 and not frame.duplicated(KEYS).any() and len(probs)==1559,'Incomplete development forecasts')
    frame.to_parquet(output/'means.parquet',index=False);pd.DataFrame(probs).sort_values(KEYS[:2]).to_parquet(output/'probabilities.parquet',index=False)
    np.savez(output/'offsets.npz',**{a:np.concatenate(parts)[order] for a,parts in offsets.items()});hashes={}
    for n in ('means.parquet','probabilities.parquet','offsets.npz'):
        path=output/n;path.chmod(0o444);hashes[n]=sha(path)
    write_json(output/'sealed.json',dict(protocol_sha256=PROTOCOL,fit_sha256=sha(fit_dir/'fit.json'),hashes=hashes,raw_inputs_sha256=raw_ids,
               blocked_reads=denied,landlock_abi=abi,script_sha256=sha(Path(__file__)),rows=len(frame),plays=len(probs),head_seconds=timings,elapsed_seconds=time.monotonic()-start))
    print('Sealed means',hashes['means.parquet'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fit',type=Path,default=RUNTIME/'fit');p.add_argument('--output',type=Path,default=RUNTIME/'release');q=p.parse_args();predict(q.fit,q.output)
