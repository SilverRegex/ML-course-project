"""Native stem continuation matched to the measured duration of latent pretraining."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

from evaluate import (ARCHIVE, HERE, KEY, ROOT, RoleEnergyPredictor, batch, check, checked_bytes, dump, gaussian,
                      paired_game_bootstrap, pooled_rmse, rd, read, read_truth, seal, sha, sources, squared_errors,
                      SNAPSHOT, SNAPSHOT_HASH, xy)
from motion import Windows, schedule
from train import configure, downstream, identities, native_pass, tensor_hash, training

SUPPLEMENT='dd8c40609434169bf0ed7c46ba7b6ea390ad73b654513239830367d56e8c970f'


def fit(root):
    out=root/'time_native';out.mkdir(exist_ok=False);launch=configure('5');parent,norm=gaussian();parent.cuda();parent.sequence_stem.requires_grad_(True)
    data,_=training(norm);data.train=data.source.is_train=False;store=Windows(root,norm,'cuda');lookup={key:index for index,key in enumerate(data.frame.game_play_id)}
    mapping=np.array([lookup[f'{game}_{play}'] for game,play in store.meta[:,:2]])
    logs={name:read(root/name/'pretraining.json')['passes'] for name in ('native','latent')};secs={name:sum(row['seconds'] for row in records) for name,records in logs.items()}
    budget=round(sum(row['updates'] for row in logs['native'])*secs['latent']/secs['native']);check(0<budget<1032,'Unexpected timing budget')
    dump(out/'launch.json',dict(**launch,supplement=SUPPLEMENT,primary_sources=identities(),source=sha(Path(__file__)),
         timing_receipts={name:sha(root/name/'pretraining.json') for name in logs},seconds=secs,updates=budget))
    optimizer=torch.optim.AdamW(parent.sequence_stem.parameters(),lr=.00002,weight_decay=.0001);remaining=budget;pre=[]
    for epoch in range(1,5):
        if remaining==0:break
        order,_,_=schedule(store.meta,epoch);order=order[:32*remaining];record=native_pass(parent,data,mapping[order],32,optimizer)
        if len(order)==len(store.meta):check(record['data_sha256']==logs['native'][epoch-1]['data_sha256'],'Different matched schedule')
        pre.append(record);remaining-=record['updates']
    check(remaining==0,'Timing target missed');data.train=data.source.is_train=True;stem=parent.sequence_stem
    optimizer=torch.optim.AdamW(stem.parameters(),lr=.00001,weight_decay=.0001);shadow=deepcopy(stem).requires_grad_(False);fine=[]
    for epoch in (121,122):
        data.epoch=epoch;fine.append(native_pass(parent,data,np.random.default_rng(epoch).permutation(len(data)),64,optimizer,shadow))
    primary=read(root/'native/fit.json');check([row['data_sha256'] for row in fine]==[row['data_sha256'] for row in primary['passes']]
             and downstream(parent)==primary['final_downstream'],'Different fine-tuning or downstream weights')
    path=out/'final_stem.pt';torch.save(shadow.cpu().state_dict(),path)
    dump(out/'fit.json',dict(launch_sha256=sha(out/'launch.json'),checkpoint_sha256=sha(path),downstream=downstream(parent),
         final_temporal=tensor_hash(shadow),pre=pre,fine=fine,actual_seconds=sum(row['seconds'] for row in pre),end=time.time()))


def replay(root):
    torch.set_num_threads(6);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);folder=root/'time_native';meta=read(folder/'fit.json')
    check(meta['launch_sha256']==sha(folder/'launch.json') and read(folder/'launch.json')['source']==sha(Path(__file__)),'Changed timed fit')
    model,norm=gaussian();role=RoleEnergyPredictor();model.sequence_stem.load_state_dict(rd.serving.load_pinned(folder/'final_stem.pt',meta['checkpoint_sha256']))
    check(tensor_hash(model.sequence_stem)==meta['final_temporal'] and downstream(model)==meta['downstream'] and norm==role.corridor.norm,'Incorrect reloaded timed model')
    dst=folder/'replay';dst.mkdir(exist_ok=False);roster,files=rd.roster('validation');inputs=[ROOT/f'data/raw/train/input_2023_w{w}.csv' for w in (17,18)]
    token=sha(folder/'fit.json');evaluator=sha(HERE/'evaluate.py');abi=seal(inputs+[dst,Path(sys.base_prefix),ROOT/'.venv-neural',Path('/usr/lib'),Path('/usr/share/zoneinfo'),Path('/sys/devices/system/cpu'),Path('/proc/cpuinfo')]);denied=[]
    for path in [ROOT/f'data/raw/train/output_2023_w{w}.csv' for w in (17,18)]+[ARCHIVE,root/'replay/points.parquet']:
        try:
            with path.open('rb') as stream:stream.read(1)
        except PermissionError:denied.append(str(path.relative_to(ROOT)))
        else:raise RuntimeError('Unsealed time-match replay')
    frames=[]
    for week,group in roster.groupby('week'):
        raw=rd.raw_table('input',week,group,files);chunk=[]
        for item in rd.observed_plays(raw,group):
            chunk.append(item)
            if len(chunk)==32:frames.extend(batch({'time_native':model},role,chunk,week));chunk=[]
        if chunk:frames.extend(batch({'time_native':model},role,chunk,week))
        print('Sealed week',week,flush=True)
    table=pd.concat(frames).sort_values(KEY,ignore_index=True);path=dst/'points.parquet';check(len(table)==62758 and not table.duplicated(KEY).any(),'Unexpected raw key set');table.to_parquet(path,index=False)
    dump(dst/'seal.json',dict(fit=token,points=sha(path),evaluator=evaluator,denied=denied,landlock_abi=abi))


def score(root):
    dst=root/'time_native';rec=read(dst/'replay/seal.json');check(rec['fit']==sha(dst/'fit.json') and rec['points']==sha(dst/'replay/points.parquet') and rec['evaluator']==sha(HERE/'evaluate.py'),'Changed timed forecasts')
    primary,_=sources(root);table=pd.read_parquet(dst/'replay/points.parquet');truth,_=read_truth(json.loads(checked_bytes(SNAPSHOT,SNAPSHOT_HASH)))
    check(primary[KEY].equals(table[KEY]) and table[KEY].equals(truth[KEY]) and np.array_equal(xy(primary,'role_energy'),xy(table,'role_energy')),'Different role member or requests')
    errors={name:squared_errors(xy(table if 'time_native' in name else primary,name)-truth[['x','y']].to_numpy()) for name in
            ('time_native','pair_time_native','latent','pair_latent','native','pair_native','original','pair_original')}
    pairs={}
    for prefix in ('','pair_'):
        for first,second in [('latent','time_native'),('time_native','native'),('time_native','original')]:
            first,second=prefix+first,prefix+second;pairs[first+'_vs_'+second]=paired_game_bootstrap(errors[first],errors[second],table.game_id.to_numpy(),2000,0)
    result=dict(primary_seal_sha256=sha(root/'replay/seal.json'),timed_seal_sha256=sha(dst/'replay/seal.json'),rows=len(table),
                rmse={name:pooled_rmse(values) for name,values in errors.items()},paired=pairs);dump(dst/'result.json',result);print(result)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['fit','replay','score']);parser.add_argument('root',type=Path);args=parser.parse_args()
    check(args.root.resolve().is_relative_to(HERE) and sha(HERE/'time_control.md')==SUPPLEMENT,'Wrong registered timing experiment')
    if args.action!='fit':check(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU-only scoring and replay')
    {'fit':fit,'replay':replay,'score':score}[args.action](args.root)
