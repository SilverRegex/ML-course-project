"""Read each committed pass-120 state before compaction and verify its realized updates."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import torch
from campaign import HERE, OPS, RELEASE, read, require, write
sys.path.insert(0,str(RELEASE/'src'))
from nfl_training_state import load_training_state


def inspect(run, seed, layout):
    pointer=run/'training_state/latest.json'
    condition=read(run/'conditions.json')
    state=load_training_state(pointer,condition['training_identity'])
    arguments=condition['arguments']
    require(arguments['controls']=={'layout':layout} and arguments['seed']==seed and arguments['batch_size']==64 and condition['training_plays']==12544,'Wrong member')
    require(state['completed_pass']==120 and state['ema']['decay']==.9995 and state['ema']['updates']==17640,'Wrong final EMA count or decay')
    steps={int(x['step']) for x in state['optimizer_state']['state'].values()}
    require(steps=={23520},'Wrong per-parameter update count')
    counters={k:int(v) for k,v in state['ema']['state'].items() if k.endswith('num_batches_tracked')}
    require(len(counters)==17 and set(counters.values())=={23520},'Wrong EMA BatchNorm counters')
    return dict(sha256=read(pointer)['sha256'],optimizer_steps=23520,ema_updates=17640,ema_decay=.9995,
                norm_layers=len(counters),batchnorm_batches=23520,loader_state_sha256=hashlib.sha256(state['rng']['loader'].numpy().tobytes()).hexdigest())


def audit():
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','Hide GPU in CPU checkpoint audit')
    torch.set_num_threads(1)
    jobs={(s,m):OPS/'full/runs'/f'active_roster_{m}_seed{s}' for s in (0,1) for m in ('packed','padded')}
    pending=dict(jobs); reports={}
    while pending:
        for (seed,layout),run in list(pending.items()):
            pointer=run/'training_state/latest.json'
            path=run/'update_counts.json'
            if path.exists():
                record=read(path)
            elif pointer.is_file() and read(pointer)['completed_pass']==120:
                record=inspect(run,seed,layout);write(path,record)
            else:
                continue
            reports[run.name]=record
            del pending[seed,layout]
            print(run.name,record,flush=True)
        if pending:
            time.sleep(2)
    for seed in (0,1):
        require(reports[jobs[seed,'packed'].name]['loader_state_sha256']==reports[jobs[seed,'padded'].name]['loader_state_sha256'],'Paired loaders ended in different RNG states')
    write(HERE/'full_update_counts.json',reports)


if __name__=='__main__':
    audit()
