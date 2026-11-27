"""Run the frozen inference pipeline under a read allowlist, then seal distributions."""
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from study import ARMS, HERE, KEYS, OUT, PROTOCOL, ROOT, UP, SceneHead, read, require, setup, sha, state_digest, write_json
from release_data import ARCHIVE, MANIFEST, SPLIT, raw_table, release_week, roster, serving
from research.role_corridor_energy.forecast import emit, seal


def replay():
    setup(); output=OUT/'release'; output.mkdir(exist_ok=False); fit_path=OUT/'fit/fit.json'; fit=read(fit_path)
    require(fit['protocol_sha256']==PROTOCOL and all(sha(ROOT/file)==digest for file,digest in fit['code_sha256'].items()),'Wrong fit provenance')
    allowed=[SPLIT, MANIFEST, serving.ROLE_PATH, serving.HEAD_PATH, output, fit_path,
             *[OUT/'fit'/f'{name}.pt' for name in ARMS], *[ROOT/f'data/raw/train/input_2023_w{w}.csv' for w in (17,18)],
             Path(sys.base_prefix), ROOT/'.venv-neural', Path('/usr/lib'),Path('/usr/share/zoneinfo'),Path('/sys/devices/system/cpu'),Path('/proc/cpuinfo')]
    replay_code={str(p.relative_to(ROOT)):sha(p) for p in (HERE/'replay.py',UP/'forecast.py',UP/'release_data.py',ROOT/'research/episodic_release_adapter/predict.py')}
    abi=seal(allowed); denied=[]
    for p in [ROOT/f'data/raw/train/output_2023_w{w}.csv' for w in (17,18)]+[ARCHIVE,ROOT/'runtime/role_corridor/dev_features.parquet',ROOT/'data/cache/leading_reference/data.pkl',UP/'means.parquet',ROOT/'runtime/role_corridor_energy/release/offsets.npz']:
        try:
            with p.open('rb') as f: f.read(1)
        except PermissionError: denied.append(str(p.relative_to(ROOT)))
        else: raise RuntimeError('Forbidden read allowed: '+str(p))
    start=time.monotonic();cb=serving.RoleCorridorPredictor();models={}
    for name in ARMS:
        path=OUT/'fit'/f'{name}.pt'; r=fit['fits'][name];require(sha(path)==r['checkpoint_sha256'],'Changed checkpoint')
        ck=torch.load(path,map_location='cpu',weights_only=True)
        require((ck['arm'],ck['protocol_sha256'],ck['role_sha256'],ck['corridor_sha256'])==(name,PROTOCOL,serving.ROLE_SHA,serving.HEAD_SHA),'Wrong checkpoint')
        model=SceneHead().eval().requires_grad_(False);model.load_state_dict(ck['state_dict'],strict=True)
        require(state_digest(model.state_dict())==r['state_tensor_sha256'],'Wrong reloaded parameters');models[name]=model
    validation,files=roster('validation'); parts=[];probs=[];offsets={k:[] for k in ARMS};timings={k:0. for k in ARMS};batch=[];inputs={}
    for w,g in validation.groupby('week'):
        raw=raw_table('input',w,g,files);inputs[str(w)]=files[f'data/raw/train/input_2023_w{w}.csv']
        for rec in release_week(cb,raw,g,w):
            batch.append(rec)
            if len(batch)==64:emit(batch,models,parts,probs,offsets,timings);batch=[]
        print(f'Served week {w}, {len(g)} plays',flush=True)
    if batch: emit(batch,models,parts,probs,offsets,timings)
    rows=pd.concat(parts,ignore_index=True).sort_values(KEYS);order=rows.index.to_numpy();rows=rows.reset_index(drop=True)
    require(len(rows)==62758 and not rows.duplicated(KEYS).any() and len(probs)==1559,'Incomplete seal')
    rows.to_parquet(output/'means.parquet',index=False);pd.DataFrame(probs).sort_values(KEYS[:2]).to_parquet(output/'probabilities.parquet',index=False)
    np.savez(output/'offsets.npz',**{name:np.concatenate(chunks)[order] for name,chunks in offsets.items()})
    hashes={}
    for fn in ('means.parquet','probabilities.parquet','offsets.npz'):
        p=output/fn;p.chmod(0o444);hashes[fn]=sha(p)
    write_json(output/'seal.json',dict(protocol_sha256=PROTOCOL,fit_sha256=sha(fit_path),hashes=hashes,input_sha256=inputs,
                denied=denied,landlock_abi=abi,rows=len(rows),plays=len(probs),forward_head_seconds=timings,wall_seconds=time.monotonic()-start,source_sha256=replay_code))
    print('Sealed all forecasts and distribution parameters.',flush=True)

if __name__=='__main__':replay()
