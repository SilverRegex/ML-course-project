"""Compare the mock by request ID, seal raw points, then verify the accepted reference."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE));from worker import HERE, INPUTS, KEY, MANIFEST, MOCK, OUT, RAW, ROOT, check, sha, write
BUNDLE='de2ac682013c1e45fad3c8b4fdd04a5937804e3e07b1bec05485a9c1a95aea8a';OLD='4dd465b50f7a3f71aa992b4d3395224643cf7c702c01e351505c9199242e9718'


def read(path):return json.loads(path.read_bytes())


def bundle():
    path=OUT/'route-clock.zip';built=read(OUT/'build.json');payload=OUT/'payload';manifest=read(payload/'manifest.json');check(sha(path)==built['archive_sha256']==BUNDLE and sha(payload/'manifest.json')==built['manifest_sha256']==MANIFEST and built['two_archives_identical'],'Wrong bundle generation')
    expected={'adapter.py','networks.py','release.py','geometry.py','role.npz','time0.npz','time1.npz','corridor.npz','energy.npz','normalization.json','manifest.json'}
    with zipfile.ZipFile(path) as archive:
        check(len(archive.namelist())==len(expected) and set(archive.namelist())==expected,'Unexpected payload')
        for name,token in {**manifest['files'],'manifest.json':MANIFEST}.items():check(sha(payload/name)==hashlib.sha256(archive.read(name)).hexdigest()==token,'Member bytes differ')
    return built,manifest


def load(folder,action,week=None,part=0):
    record=read(folder/'seal.json');path=folder/('submission.parquet' if action=='gateway' else 'points.parquet');check(record['source']==sha(HERE/'worker.py') and record['manifest']==MANIFEST and record['landlock_abi']>=1 and record['preimport'] and
        record['calls']==[record['plays']]*3 and (record['action'],record['week'],record['part'])==(action,week,part) and len(record['affinity'])<=10 and record['points']==sha(path),'Invalid worker/point seal')
    if action=='raw':check(record['inputs']=={f'data/raw/train/input_2023_w{week}.csv':INPUTS[week]},'Non-observation data admitted')
    else:check(all(record['inputs']['data/raw/'+name]==token for name,token in MOCK.items()),'Wrong public mock')
    frame=pd.read_parquet(path);check(len(frame)==record['rows'] and np.isfinite(frame[['x','y']].to_numpy()).all(),'Missing forecasts');return frame,record


def equal(first,second):
    first=np.ascontiguousarray(first,dtype=np.float64);second=np.ascontiguousarray(second,dtype=np.float64);check(first.shape==second.shape and np.array_equal(first.view('uint64'),second.view('uint64')),'Coordinate bits differ');return float(np.max(np.abs(first-second)))


def keep(path,value):
    if path.exists():check(read(path)==value,'Receipt changed: '+str(path))
    else:write(path,value)


def mock(dest):
    bundle();actual,record=load(dest/'gateway','gateway');reference,original=load(dest/'original','original');requests=pd.read_csv(RAW/'test.csv');expected=np.concatenate([frame.id.to_numpy() for _,frame in requests.groupby(KEY[:2],sort=False)])
    check(len(actual)==len(reference)==len(requests)==5837 and record['plays']==original['plays']==143 and not requests.duplicated(KEY).any() and np.array_equal(actual.id,expected),'Wrong mock request order or coverage')
    indexed=reference.set_index('id',verify_integrity=True);check(set(indexed.index)==set(actual.id) and actual.id.is_unique,'Wrong mock IDs');delta=equal(actual[['x','y']],indexed.loc[actual.id,['x','y']]);keep(dest/'mock.json',dict(rows=len(actual),plays=143,games=int(requests.game_id.nunique()),bitwise_equal=True,order_exact=True,max_coordinate_delta_yards=delta,
        gateway_seal=sha(dest/'gateway/seal.json'),original_seal=sha(dest/'original/seal.json'),latency_ms=record['callback_ms'],loop_seconds=record['loop_seconds'],load_seconds=record['load_seconds'],archive=BUNDLE));print('Mock passed:',len(actual),'rows, exact bits and request order')


def raw_seal(dest):
    mock(dest);parts=[];seals={};stats={};affinity=set()
    for week in (17,18):
        for part in (0,1):
            name=f'w{week}_{part}';frame,record=load(dest/name,'raw',week,part);parts.append(frame);seals[name]=sha(dest/name/'seal.json');affinity.update(record['affinity']);stats[name]={key:record[key] for key in ('rows','plays','callback_ms','loop_seconds','load_seconds')}
    frame=pd.concat(parts).sort_values(KEY,ignore_index=True);check(len(affinity)<=10 and (len(frame),len(frame[KEY[:2]].drop_duplicates()),frame.game_id.nunique())==(62758,1559,32) and not frame.duplicated(KEY).any(),'Wrong raw cohort or CPU budget')
    path=dest/'points.parquet'
    if not path.exists():frame.to_parquet(path,index=False)
    else:pd.testing.assert_frame_equal(pd.read_parquet(path),frame,check_exact=True)
    keep(dest/'raw_seal.json',dict(rows=len(frame),plays=1559,games=32,archive=BUNDLE,mock=sha(dest/'mock.json'),shards=seals,stats=stats,points=sha(path),affinity=sorted(affinity)));print('All raw forecasts sealed:',len(frame))


def compare(dest):
    record=read(dest/'raw_seal.json');built,manifest=bundle();check(record['archive']==BUNDLE and record['points']==sha(dest/'points.parquet') and record['mock']==sha(dest/'mock.json') and all(sha(dest/name/'seal.json')==token for name,token in record['shards'].items()),'Raw seal changed')
    native=ROOT/'research/route_clock_serving/raw';check(sha(native/'seal.json')==OLD and sha(native/'points.parquet')==read(native/'seal.json')['points'],'Changed accepted native replay')
    original=pd.read_parquet(native/'points.parquet',columns=KEY+['candidate_x','candidate_y']).set_index(KEY,verify_integrity=True).sort_index();current=pd.read_parquet(dest/'points.parquet').set_index(KEY,verify_integrity=True).sort_index()
    check(len(original)==len(current)==62758 and current.index.equals(original.index),'Mismatched original keys');delta=equal(current[['x','y']],original[['candidate_x','candidate_y']]);summary=dict(accepted=True,archive=built,manifest_sha256=MANIFEST,dependencies=manifest['tested_dependencies'],python=manifest['python'],
        mock=read(dest/'mock.json'),raw=dict(keys=len(original),coordinates=2*len(original),plays=1559,games=32,max_coordinate_delta_yards=delta,bitwise_equal=True,original_seal=OLD,delivery_seal=sha(dest/'raw_seal.json'),shards=record['stats']),
        fit=False,submitted=False,weekly_labels_used=False,cpu_affinity=record['affinity'],worker_source=sha(HERE/'worker.py'),audit_source=sha(Path(__file__)),launcher_source=sha(HERE/'validate.sh'))
    keep(dest/'receipt.json',summary);print('Accepted:',len(current),'raw keys and',summary['mock']['rows'],'mock keys; all coordinates bitwise equal')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('mock','seal','compare'));parser.add_argument('dest',type=Path);args=parser.parse_args();dest=args.dest.resolve();check(dest.parent==OUT and len(os.sched_getaffinity(0))<=10,'Use local CPU study');{'mock':mock,'seal':raw_seal,'compare':compare}[args.action](dest)
