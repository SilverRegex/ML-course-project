"""Evaluate two later-deadline views with each original game's excluded teacher."""
import argparse
from dataclasses import replace
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT/'scripts')]
from research.defender_mark_reference.predict import TEACHERS, KEY, load_teachers, rd, check, dump, read, sha, seal

PROTOCOL='20164cf976eabeff9bae3bd912abb7ee6e9905de8767fc449b810f32a903bc09'
PARENT='08d4c2bcbf9368208861324147543374664275292590a1ecdb20bab1054dfd86'


def extend(play):
    h=play.horizon; h2=h+max(1,(h+2)//4)
    if h2>48 or 'Defensive Coverage' not in play.roles[:play.targets]:return None
    q,=play.release[play.roles=='Passer']; landing=q+(h2/h)*(play.landing-q)
    if np.any(landing<0) or np.any(landing>rd.serving.FIELD):return None
    canon=(rd.serving.FIELD-landing if play.left else landing).astype(np.float32)
    return replace(play,horizon=h2,landing=landing,ball=canon),replace(play,horizon=h2)


@torch.inference_mode()
def evaluate(chunk,model,norm):
    inputs=[];blocks=[]
    for _,_,p in chunk:
        views=extend(p);blocks.append((len(inputs),views is not None));items=(p,*views) if views is not None else (p,)
        inputs.extend(rd.serving.encode(v,norm) for v in items)
    outputs=[]
    for i in range(0,len(inputs),64):
        group=inputs[i:i+64];outs=model({k:torch.cat([s[k] for s in group]) for k in ('dynamic','static','player_mask')})['mean'];outputs.extend(outs.double().numpy())
    mean=np.array([norm['target_mean'][k] for k in ('dx','dy')]);sd=np.array([norm['target_std'][k] for k in ('dx','dy')]);tables=[]
    for (g,k,p),(offset,ok) in zip(chunk,blocks,strict=True):
        n,h=p.targets,p.horizon;defense=p.roles[:n]=='Defensive Coverage';row=pd.DataFrame(dict(game_id=g,play_id=k,nfl_id=np.repeat(p.ids[:n],h),frame_id=np.tile(np.arange(1,h+1),n),horizon=h,defender=np.repeat(defense,h),eligible=np.repeat(defense & ok,h)))
        def dec(idx):return p.release[:n,None,:]+(-1 if p.left else 1)*(outputs[idx][:n,:h]*sd+mean)
        base=dec(offset)
        for j,name in enumerate(('native','flight','deadline')):
            v=base if j==0 or not ok else np.where(defense[:,None,None],dec(offset+j),base)
            check(np.isfinite(v).all(),'Nonfinite forecast');row[[name+'_x',name+'_y']]=v.reshape(-1,2)
        tables.append(row)
    return tables,len(inputs)


def predict(week,dest):
    check(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and 1<=week<=16 and sha(HERE/'protocol.md')==PROTOCOL and sha(ROOT/'research/defender_mark_reference/predict.py')==PARENT,'Require pinned CPU training-only screen');torch.set_num_threads(2);torch.set_num_interop_threads(1);start=time.monotonic()
    source=sha(Path(__file__));models,assigned=load_teachers();f,hashes=rd.roster('training');group=f[f.week==week];inp=ROOT/f'data/raw/train/input_2023_w{week:02}.csv';out=dest/f'week_{week:02}';out.mkdir(parents=True,exist_ok=False)
    abi=seal([inp,out,Path(sys.base_prefix),ROOT/'.venv-neural',Path('/usr/lib'),Path('/usr/share/zoneinfo'),Path('/sys/devices/system/cpu'),Path('/proc/cpuinfo')]);check(abi>0,'Missing isolation')
    for path in (TEACHERS/'merged/teacher.parquet',ROOT/f'data/raw/train/output_2023_w{week:02}.csv'):
        try:
            with path.open('rb') as stream:stream.read(1)
        except PermissionError:continue
        raise ValueError('Forecast process can read withheld data')
    obs=rd.raw_table('input',week,group,hashes);items=list(rd.observed_plays(obs,group));total=0;rows=[]
    for fold,(model,norm) in models.items():
        held=[i for i in items if assigned[i[0]]==fold]
        for j in range(0,len(held),32):
            q,views=evaluate(held[j:j+32],model,norm);rows.extend(t.assign(week=week,fold=fold) for t in q);total+=views
    result=pd.concat(rows).sort_values(KEY,ignore_index=True);check(not result.duplicated(KEY).any() and result.groupby(KEY[:2]).ngroups==len(group),'Lost or duplicated plays');p=out/'points.parquet';result.to_parquet(p,index=False)
    dump(out/'seal.json',dict(points=sha(p),protocol=PROTOCOL,source=source,input=hashes[str(inp.relative_to(ROOT))],landlock=abi,week=week,rows=len(result),plays=len(group),views=total,elapsed=time.monotonic()-start))
    print(week,len(group),len(result),total,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('week',type=int);parser.add_argument('dest',type=Path);a=parser.parse_args();predict(a.week,a.dest)
