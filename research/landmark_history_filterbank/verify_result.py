"""Independent post-score audit: reconstruct all keyed forecasts and game intervals."""
import argparse
from datetime import datetime
import json
import time

import numpy as np
import pandas as pd

from common import CACHE,HOME,PROJECT,REFERENCE,ROLE,RUN,check,read,sha,write

KEYS=['game_id','play_id','nfl_id','frame_id']
ARMS=['innovation','slow_proxy']


def verify():
    dest=HOME/'fixed_final';seal=read(dest/'seal.json');score=read(dest/'result.json');freeze=read(HOME/'freeze.json')
    check(score['forecasts']==seal['forecasts']==sha(dest/'forecasts.parquet') and seal['freeze']==score['freeze']==sha(HOME/'freeze.json'),'Seal mismatch')
    frame=pd.read_parquet(dest/'forecasts.parquet');receipts=[read(RUN/'full'/arm/'receipt.json') for arm in ARMS];histories=[];evidence={}
    for arm,receipt in zip(ARMS,receipts,strict=True):
        history=[json.loads(row) for row in (RUN/'full'/arm/'epochs.jsonl').read_text().splitlines()];histories.append(history)
        check(len(history)==120 and receipt['freeze']==seal['freeze'] and sha(RUN/'full'/arm/'final.pt')==receipt['checkpoint'] and seal['receipts'][arm]==sha(RUN/'full'/arm/'receipt.json'),'Training receipt mismatch')
        for index,epoch in enumerate(history,1):
            check(epoch['epoch']==index and epoch['updates']==index*196 and epoch['ema_updates']==max(0,index-30)*196 and epoch['rows']==12544 and np.isfinite(epoch['loss']) and 0<epoch['shifted']<=12544,'Invalid pass record')
        evidence[arm]={'training_seconds':history[-1]['elapsed_seconds'],'checkpoint_sha256':receipt['checkpoint'],'peak_cuda_allocated_bytes':receipt['peak_cuda_bytes']}
    check(receipts[0]['initial']==receipts[1]['initial'],'Mismatched initial parameters')
    for left,right in zip(*histories,strict=True):
        check(all(left[key]==right[key] for key in ['order','sampled_augmented_batches','shifted']),'Different per-pass stream')
    manifest={entry['path']:entry for entry in read(CACHE/'manifest.json')['dataset_files']};gold=[]
    for week in (17,18):
        name=f'data/raw/train/output_2023_w{week}.csv';check(sha(PROJECT/name)==manifest[name]['sha256']==score['raw_truth'][name],'Gold identity mismatch')
        gold.append(pd.read_csv(PROJECT/name,usecols=KEYS+['x','y'],float_precision='round_trip').assign(week=week))
    frame=frame.merge(pd.concat(gold),on=KEYS+['week'],how='outer',indicator=True,validate='one_to_one');check(frame.pop('_merge').eq('both').all(),'Requested key mismatch with source CSV')
    for archive,name,column in [(REFERENCE,'synchronized','route_time_seed0'),(ROLE,'role_energy','player_energy'),(PROJECT/'runtime/objective_transport/forecasts.parquet','native_gaussian','gaussian')]:
        check(sha(archive)==freeze['references'][str(archive.relative_to(PROJECT))],'Archive hash mismatch')
        extra=['horizon','play_direction'] if name=='role_energy' else []
        table=pd.read_parquet(archive,columns=KEYS+[column+'_x',column+'_y',*extra]).rename(columns={column+'_'+axis:name+'_'+axis for axis in ('x','y')})
        frame=frame.merge(table,on=KEYS,how='outer',indicator=True,validate='one_to_one');check(frame.pop('_merge').eq('both').all(),'Comparator coverage mismatch')
    frame=frame.sort_values(KEYS,ignore_index=True);check(len(frame)==62758 and frame[['x','y']].notna().all().all(),'Wrong final table')
    member_names=[*ARMS,'synchronized','native_gaussian'];pair_names=[]
    for name in member_names:
        pair_names.append(name+'_pair')
        for axis in ('x','y'):frame[name+'_pair_'+axis]=(frame[name+'_'+axis]+frame['role_energy_'+axis])/2
    defender=frame.player_role.eq('Defensive Coverage');masks=dict(all=frame.week.gt(0),week17=frame.week.eq(17),week18=frame.week.eq(18),receiver=~defender,defender=defender,late_defender=defender & frame.frame_id.gt(10),history_le20=frame.history.le(20),history_gt20=frame.history.gt(20))
    for name,mask in masks.items():
        sub=frame[mask];original=score['slices'][name];check(len(sub)==original['rows'],'Slice size');stats={}
        for model in [*member_names,'role_energy',*pair_names]:
            error=(sub[model+'_x']-sub.x)**2+(sub[model+'_y']-sub.y)**2
            check(abs(np.sqrt(error.mean()/2)-original['rmse'][model])<1e-12,'RMSE drift');stats[model]=error.groupby(sub.game_id).sum().to_numpy()
        counts=sub.groupby('game_id').size().to_numpy();draws=np.random.default_rng(0).integers(len(counts),size=(2000,len(counts)))
        for comparison,interval in original['paired'].items():
            first,second=comparison.split('_over_');sample=lambda model:np.sqrt(stats[model][draws].sum(axis=1)/(2*counts[draws].sum(axis=1)))
            low,high=np.percentile(sample(second)-sample(first),[2.5,97.5]);check(max(abs(low-interval['ci95_low_yards']),abs(high-interval['ci95_high_yards']))<1e-12,'Game interval drift')
    filename=dest/'scored_rows.parquet';check(not filename.exists(),'Refuse to overwrite audited scores');frame.to_parquet(filename,index=False);filename.chmod(0o444)
    write(dest/'audit.json',dict(freeze=seal['freeze'],result_sha256=sha(dest/'result.json'),scored_rows_sha256=sha(filename),games=32,plays=1559,rows=len(frame),checked_slices=len(masks),
          parameters=receipts[0]['parameters'],training=evidence,matched_passes=120,order_sha256=histories[0][-1]['order'],first_batch_each_pass_sha256=histories[0][-1]['sampled_augmented_batches'],
          training_play_visits=120*12544,earlier_origin_visits=sum(epoch['shifted'] for epoch in histories[0])))


def watch():
    while True:
        events=[json.loads(row) for row in (RUN/'events.jsonl').read_text().splitlines()];check(not any(row['event']=='FAILED' for row in events),'Frozen controller reports failure')
        if events[-1]['event']=='complete':break
        for arm in ARMS:
            log=RUN/'full'/arm/'epochs.jsonl';records=[json.loads(row) for row in log.read_text().splitlines()];last=records[-1]
            check(time.time()-log.stat().st_mtime<180 or last['epoch']==120,f'{arm}: pass log stalled for >180 s')
            speed=np.median([row['pass_seconds'] for row in records[-5:]]);remain=(120-last['epoch'])*speed
            print(datetime.now().isoformat(timespec='seconds'),arm,f"{last['epoch']}/120; {last['updates']} updates; estimated fit remaining {remain/60:.1f} min",flush=True)
        time.sleep(60)
    verify();print('Independent raw-key, all-pass and game-bootstrap audit passed.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--watch',action='store_true');args=parser.parse_args();watch() if args.watch else verify()
