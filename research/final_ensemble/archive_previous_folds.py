"""Verify and offload the completed prior 240-game study's resumable states."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

from common import ROOT,read,sha,require
from archive import enumerate_files,mirror_and_prune,DEFAULT_REMOTE


def one(fold):
    import torch
    directory=ROOT/'runtime/held_game_landmarks'/f'fold_{fold}'
    identity=read(directory/'identity.json');receipt=read(directory/'fit.json')
    require(not identity['smoke'] and receipt['identity']==sha(directory/'identity.json') and identity['fold']==fold,'Wrong completed fold')
    require(receipt['updates']==120*identity['steps_per_pass'] and receipt['ema_updates']==90*identity['steps_per_pass'],'Wrong completed budget')
    paths=[directory/name for name in ('identity.json','normalization.json','fit.json','epochs.jsonl','seal.json','predictions.parquet')]
    for arm in ('native','long'):
        pointer=read(directory/arm/'state/latest.json');state=directory/arm/'state'/pointer['file']
        require(pointer['completed_pass']==120 and sha(state)==pointer['sha256'] and sha(directory/arm/'final.pt')==receipt['finals'][arm],'Final/source state changed')
        ck=torch.load(state,weights_only=True,map_location='cpu');final=torch.load(directory/arm/'final.pt',weights_only=True,map_location='cpu')
        require(ck['identity']==dict(identity,arm=arm) and ck['completed_pass']==120 and ck['ema']['updates']==receipt['ema_updates'] and
            set(final)==set(ck['ema']['state']) and all(torch.equal(v,ck['ema']['state'][k]) for k,v in final.items()),'Wrong final EMA')
        paths.extend([directory/arm/'final.pt',directory/arm/'state/latest.json',state]);del ck,final
    records=enumerate_files(directory,paths,lambda name:'/state/pass_' in name and name.endswith('.pt'))
    return mirror_and_prune(directory,records,DEFAULT_REMOTE,'previous_completed_fold')


if __name__=='__main__':
    require(read(ROOT/'runtime/held_game_landmarks/status.json')['stage']=='complete','Prior study not complete')
    with ThreadPoolExecutor(3) as pool:
        for receipt in pool.map(one,(1,2,3)):print(receipt['recovered_bytes'],flush=True)
