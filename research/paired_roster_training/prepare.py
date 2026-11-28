"""Pack intact play rosters; development packs cannot contain future positions."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT))
from research.path_responsibility.prepare import RECEIPTS, GAUSSIAN_SHARDS, KEY, check, dump, gaussian, geometry, load_models, rd, read, sha


def week_pack(week,group,files,out):
    training=week<=16;partner=gaussian(week,group);lookup=partner.groupby(KEY[:2]).indices;ids=partner.nfl_id.to_numpy();steps=partner.frame_id.to_numpy()
    partner_xy=partner[['gx','gy']].to_numpy();label=None
    if training:
        truth=rd.raw_table('output',week,group,files).sort_values(KEY,ignore_index=True);check(partner[KEY].equals(truth[KEY]),'Training label mismatch');label=truth[['x','y']].to_numpy()
    model,head=load_models(0);raw=rd.raw_table('input',week,group,files);plays=list(rd.observed_plays(raw,group));arrays=defaultdict(list)
    for start in range(0,len(plays),64):
        for rec,offset,logprob in geometry(rd.integrated_batch(model,plays[start:start+64],week),head):
            play=rec.inputs;count,horizon=play.targets,play.horizon;sign=-1 if play.left else 1;idx=lookup[rec.game,rec.play]
            check(np.array_equal(ids[idx],np.repeat(play.ids[:count],horizon)) and np.array_equal(steps[idx],np.tile(np.arange(1,horizon+1),count)), 'Raw key order mismatch')
            energy=rec.native+np.einsum('nk,nhkd->nhd',np.exp(logprob),offset);fixed=partner_xy[idx].reshape(count,horizon,2)
            at=np.minimum([5,12,horizon],horizon)-1;disagreement=sign*(fixed[:,at]-energy[:,at]);x=np.column_stack((rec.features,play.roles[:count]=='Targeted Receiver',disagreement.reshape(count,6))).astype('float32')
            check(x.shape==(count,276) and np.isfinite(x).all(),'Invalid features')
            parts=dict(features=x,keys=np.column_stack((np.full(count,rec.game),np.full(count,rec.play),play.ids[:count])),
                       horizon=np.full(count,horizon),sign=np.full(count,sign),release=play.release[:count],gaussian=fixed.reshape(-1,2),energy=energy.reshape(-1,2))
            if training:parts['label']=label[idx]
            for key,val in parts.items():arrays[key].append(val)
    data={key:np.concatenate(parts) for key,parts in arrays.items()};check(data['horizon'].sum()==len(partner),'Missing frames')
    path=out/f'week_{week:02}.npz'
    with path.open('xb') as stream:np.savez_compressed(stream,**data)
    return dict(week=week,plays=len(group),tracks=len(data['keys']),frames=len(partner),sha256=sha(path),
                raw={p:d for p,d in files.items() if p.endswith(f'_w{week:02}.csv') and (training or 'input_' in p)})


def run(dest):
    check(os.getenv('CUDA_VISIBLE_DEVICES')=='','Use CPU only');torch.set_num_threads(1);start=time.monotonic();dest.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(18,mp_context=multiprocessing.get_context('fork')) as pool:
        jobs=[];rows=[]
        for split in ('training','validation'):
            roster,files=rd.roster(split);jobs.extend(pool.submit(week_pack,int(week),group,files,dest) for week,group in roster.groupby('week'))
        for job in as_completed(jobs):
            row=job.result();rows.append(row);print(f'{len(rows)}/18 weeks packed; week {row["week"]}, elapsed {time.monotonic()-start:.1f}s',flush=True)
    rows.sort(key=lambda row:row['week'])
    for group,expected in ((rows[:16],(12544,40981,498849)),(rows[16:],(1559,5038,62758))):
        check(tuple(sum(row[key] for row in group) for key in ('plays','tracks','frames'))==expected,'Lost training or validation requests')
    dump(dest/'manifest.json',dict(protocol=sha(HERE/'protocol.md'),source=sha(Path(__file__)),upstream=sha(ROOT/'research/path_responsibility/prepare.py'),
         role_receipt=RECEIPTS[0],gaussian_shards=GAUSSIAN_SHARDS,weeks=rows,elapsed_s=time.monotonic()-start))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('dest',type=Path);run(parser.parse_args().dest)
