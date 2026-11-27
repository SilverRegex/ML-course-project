"""Replay the frozen CPU champion and the ordinary feature builder without fitting a head."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
RUN=ROOT/'runtime/champion_formation'
FROZEN='da2a7ae35af45181227f7b2468d3ad1e607fd66308e7c0c98ee6122450a338c4'
ORIGINAL=ROOT/'research/request_context'
CK=ROOT/'runtime/role_priority/champion_huber_final.pt'
CPU_ARCHIVE=ROOT/'runtime/discovery_slices/champion_temporal_huber/evaluation/final_predictions.parquet'
PAST=ROOT/'runtime/request_context/primary/predictions.parquet'


def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def pinned(path,expected):
    if sha(path)!=expected:raise ValueError(f'Unexpected digest for {path}')


def write_json(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')


def original():
    pinned(HERE/'protocol.md',FROZEN)
    pinned(ORIGINAL/'screen.py','3c331c6edfe60929f57c8a31cd9e4bd204f94f42c2c4b5ea7c3b2fb422bb1545')
    pinned(ORIGINAL/'result.json','37a9215a13225c2f6668c5a0c01ff13a039e1330223f912687acff44b087f33f')
    sys.path.insert(0,str(ORIGINAL)); import screen
    return screen


def extract():
    start=time.monotonic(); prior=original()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or os.environ.get('OMP_NUM_THREADS')!='1':raise ValueError('Use documented CPU settings')
    pinned(CK,prior.CK); pinned(CPU_ARCHIVE,prior.PRED)
    torch.set_num_threads(8)
    checkpoint=torch.load(CK,weights_only=True,map_location='cpu'); conditions=checkpoint['conditions']
    cache,contract=prior.load_inputs(ROOT/'data/cache/leading_reference',conditions,prior.norm)
    ref,cfg=prior._load_reference(prior.norm.SOURCE); ref=prior.norm.apply_normalization(ref,contract)
    model=prior.ChampionModel().eval();model.load_state_dict(checkpoint['state_dict'])
    sets={split:set(cache[split].game_id.astype(int)) for split in ('training','validation')}
    if sets['training']&sets['validation']: raise ValueError('Games overlap')
    record={}
    for split,weeks,counts in [('training',range(1,17),(498849,356646)),('validation',(17,18),(62758,44792))]:
        if set(cache[split].week)!=set(weeks):raise ValueError('Unexpected weeks')
        all_features,cut,keys,base,truth,sign,raw_hash=prior.build(split,cache,conditions,model,ref,cfg)
        if (len(keys),int(keys[:,-1].sum()))!=counts:raise ValueError('Unexpected forecast universe')
        # Preserve the exact strided float32 layout used by the original fit.
        np.savez(RUN/f'{split}.npz',features=all_features,cut=cut,keys=keys,base=base,sign=sign)
        if split=='training':np.save(RUN/'training_targets.npy',truth)
        record[split]=dict(weeks=list(weeks),games=len(sets[split]),plays=len(cache[split]),rows=len(keys),defenders=len(all_features),base_columns=cut,
                           raw_inputs=raw_hash,features_sha256=sha(RUN/f'{split}.npz'))
        print('Finished ordinary extraction',split,record[split]['rows'],flush=True)
    write_json(HERE/'extraction.json',dict(protocol_sha256=FROZEN,source_sha256=sha(Path(__file__)),checkpoint_sha256=prior.CK,
               cpu_archive_sha256=prior.PRED,cache_sha256=conditions['cache_sha256'],normalization_sha256=contract['contract_sha256'],
               training_targets_sha256=sha(RUN/'training_targets.npy'),splits=record,seconds=time.monotonic()-start))


if __name__=='__main__':extract()
