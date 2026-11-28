"""Freeze the three four-path sources; build training sufficient statistics or release-only rows."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from research.role_corridor_energy import release_data as rd
from research.objective_transport.gateway import GAUSSIAN_SHA

PROTO='62e4f5d7df6715965af3d4d052dc087d72750cd48316d15f604c523f5fa7c564'
SOLVER='af8db75cac01bd282475104f41a6d95ae065ceabc1e301262234f1c25956e857'
RECEIPTS=('2a4bec5524182abdce5df4daab34dceba180d7ab060a134f1e77825932784198',
          '52d1a17cd388328182160f325898bdad4a9e00a7c151e9b03dcefd0898fb384d',
          '0b386af70673001f957d4d7c44705efa68ed510498358248492fb58d7bcd95a6')
GAUSSIAN_SHARDS=('78a788c070db15bbf0c1e87181c6dc460b61b84bdbccc1fada8a7e918e204e05',
                 'b4ba51c863d7451dca5ba8738fc3bd230ce79d49539e300b7df0472005d21717',
                 '7f51d739c25b850d3b23f9975d9dec3718d46f1d914c4156b712ad27d56fbc11',
                 '1d588abc3c3d7ec549a12512d9df3aa82902c17746decde2fd1b3c189dcdad1a',
                 '3fdb662076b2d6f908dcb1115e0ec0e2eabb4d25897653c37db19d3a778be560',
                 'de2204fae6ead91331316ea76e2f018d50689ae5ab4cd8930a7ff94b5cd29ede')
KEY=rd.KEYS; check,sha,dump=rd.require,rd.sha,rd.write_json
read=lambda path:json.loads(path.read_bytes())


def load_models(seed):
    path=ROOT/f'runtime/role_energy_confirmation/seed_{seed}'
    check(sha(path/'receipt.json')==RECEIPTS[seed],'Changed source receipt');receipt=read(path/'receipt.json');inputs=receipt['inputs']
    role=rd.serving.load_pinned(inputs['role'],inputs['role_sha256']);moving=rd.serving.load_pinned(inputs['moving'],inputs['moving_sha256'])
    energy_digest=receipt['artifacts_sha256']['fit/player_energy.pt'];energy=rd.serving.load_pinned(path/'fit/player_energy.pt',energy_digest)
    check(inputs['seed']==seed and role['conditions']['arguments']['seed']==seed and role['selection']=='fixed_final_pass'
          and role['epoch']==120 and role['model_kind']=='ema' and moving['arm']=='moving' and energy['arm']=='player_energy'
          and energy['role_sha256']==inputs['role_sha256'] and energy['corridor_sha256']==inputs['moving_sha256'],'Incorrect frozen chain')
    model=rd.serving.RoleDecompositionModel(hidden_dim=role['hidden_dim'],**role['controls']).eval().requires_grad_(False)
    model.load_state_dict(role['state_dict']);head=rd.SceneHead().eval().requires_grad_(False);head.load_state_dict(energy['state_dict'])
    norm=role['conditions']['normalization'];mean,std=[np.array([norm[n][k] for k in ('dx','dy')]) for n in ('target_mean','target_std')]
    return SimpleNamespace(model=model,weights=moving['state_dict'],norm=norm,mean=mean,std=std),head


def gaussian(week,group):
    shard=(week-1)//4 if week<=16 else week-13
    folder=ROOT/f'runtime/member_reliability/shard_{shard}';r=read(folder/'receipt.json');path=folder/'gaussian.parquet'
    check(sha(folder/'receipt.json')==GAUSSIAN_SHARDS[shard] and sha(path)==r['table_sha256'] and r['weight_sha256']==GAUSSIAN_SHA and
          week in r['weeks'],'Incorrect Gaussian release')
    table=pd.read_parquet(path,columns=KEY+['gx','gy']).merge(group[KEY[:2]],on=KEY[:2],validate='many_to_one')
    return table.sort_values(KEY,ignore_index=True)


@torch.inference_mode()
def geometry(records,head):
    width=max(rec.inputs.targets for rec in records);dim=len(records);features=torch.zeros(dim,width,269);lengths=torch.zeros(dim,width,dtype=torch.long)
    for idx,rec in enumerate(records):
        count=rec.inputs.targets;features[idx,:count]=torch.from_numpy(rec.features);lengths[idx,:count]=rec.inputs.horizon
    offsets,logits,_=head(features,lengths);logprob=logits.double().log_softmax(-1).numpy()
    for idx,rec in enumerate(records):
        play=rec.inputs;count=play.targets;horizon=play.horizon;sign=-1 if play.left else 1
        delta=sign*offsets[idx,:,:count,:horizon].permute(1,2,0,3).numpy()
        yield rec,delta,np.broadcast_to(logprob[idx],(count,4))


def pieces(rec,delta,prior,partner,label):
    play=rec.inputs;count,horizon=play.targets,play.horizon;steps=np.minimum([5,12,horizon],horizon)-1
    diff=(partner-rec.native)[:,steps,:]*(-1 if play.left else 1)
    features=np.column_stack((rec.features,prior,(play.roles[:count]=='Targeted Receiver'),diff.reshape(count,6))).astype('float32')
    check(features.shape==(count,280) and np.isfinite(features).all(),'Incorrect release features')
    keys=np.column_stack((np.full(count,rec.game),np.full(count,rec.play),play.ids[:count]));length=np.full(count,horizon)
    result=dict(features=features,prior=prior,length=length,keys=keys)
    if label is None:
        result.update(corridor=rec.native.reshape(-1,2),gaussian=partner.reshape(-1,2),offset=delta.reshape(-1,4,2))
    else:
        design=.5*delta.astype(float).transpose(0,2,1,3).reshape(count,4,-1)
        residual=(label-(partner+rec.native)*.5).reshape(count,-1)
        gram=design@design.transpose(0,2,1);cross=np.einsum('nki,ni->nk',design,residual);constant=(residual**2).sum(-1)
        weights=np.exp(prior);explicit=((residual-np.einsum('nk,nki->ni',weights,design))**2).sum(1)
        np.testing.assert_allclose(np.einsum('ni,nij,nj->n',weights,gram,weights)-2*(weights*cross).sum(1)+constant,explicit,rtol=1e-10,atol=1e-10)
        result.update(gram=gram,cross=cross,constant=constant)
    return result


def prepare_week(week,group,files,dest):
    training=week<=16;raw=rd.raw_table('input',week,group,files);plays=list(rd.observed_plays(raw,group));table=gaussian(week,group)
    index=table.groupby(KEY[:2],sort=False).indices;ids=table.nfl_id.to_numpy();steps=table.frame_id.to_numpy();partner=table[['gx','gy']].to_numpy()
    labels=None
    if training:
        truth=rd.raw_table('output',week,group,files).sort_values(KEY,ignore_index=True)
        check(table[KEY].equals(truth[KEY]),'Training partner keys differ'); labels=truth[['x','y']].to_numpy()
    digests={}
    for seed in range(3):
        corridor,head=load_models(seed);arrays=defaultdict(list)
        for start in range(0,len(plays),64):
            records=rd.integrated_batch(corridor,plays[start:start+64],week)
            for rec,delta,prior in geometry(records,head):
                count,horizon=rec.inputs.targets,rec.inputs.horizon;idx=index[rec.game,rec.play]
                check(np.array_equal(ids[idx],np.repeat(rec.inputs.ids[:count],horizon)) and
                      np.array_equal(steps[idx],np.tile(np.arange(1,horizon+1),count)), 'Partner/track order mismatch')
                label=labels[idx].reshape(count,horizon,2) if training else None
                for key,value in pieces(rec,delta,prior,partner[idx].reshape(count,horizon,2),label).items(): arrays[key].append(value)
        arrays={key:np.concatenate(value) for key,value in arrays.items()};check(arrays['length'].sum()==len(table),'Missing output rows')
        path=dest/f'week_{week:02}_seed_{seed}.npz'
        with path.open('xb') as stream: np.savez_compressed(stream,**arrays)
        digests[str(seed)]=sha(path)
    return dict(week=week,files=digests,plays=len(group),tracks=len(arrays['keys']),rows=len(table),
                raw_sha256={name:digest for name,digest in files.items() if name.endswith(f'_w{week:02}.csv') and (training or 'input_' in name)})


def run(dest):
    check(os.getenv('CUDA_VISIBLE_DEVICES')=='' and sha(HERE/'protocol.md')==PROTO and sha(ROOT/'research/path_support/project.py')==SOLVER,'Protocol/solver changed')
    started=time.monotonic();torch.set_num_threads(1);dest.mkdir(parents=True,exist_ok=False);done=[]
    with ProcessPoolExecutor(18,mp_context=multiprocessing.get_context('fork')) as pool:
        jobs=[]
        for split in ('training','validation'):
            roster,files=rd.roster(split)
            jobs.extend(pool.submit(prepare_week,int(week),group,files,dest) for week,group in roster.groupby('week'))
        for job in as_completed(jobs):
            row=job.result();done.append(row);print(f'{len(done)}/18 weeks, all 3 role seeds: week {row["week"]}, elapsed {time.monotonic()-started:.1f}s',flush=True)
    done.sort(key=lambda row:row['week'])
    for group,expected in ((done[:16],(12544,40981,498849)),(done[16:],(1559,5038,62758))):
        check(tuple(sum(row[key] for row in group) for key in ('plays','tracks','rows'))==expected,'Invalid full split')
    dump(dest/'manifest.json',dict(protocol=PROTO,source=sha(Path(__file__)),receipts=RECEIPTS,gaussian_shards=GAUSSIAN_SHARDS,
                                  weeks=done,elapsed_s=time.monotonic()-started))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('dest',type=Path);run(parser.parse_args().dest)
