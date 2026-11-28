"""Check keyed native forecasts against their exports and both prior raw-serving means."""
import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from replay import ACCEPT, BLOCKED, FINAL, HERE, KEY, PRIOR, RAW, ROLE, ROOT, binding, check, read, sha, write
from research.energy_seed_mean import evaluate as metrics
from research.trajectory_verification import verify as independent

PRIOR_SEAL='a38d05617af6b129c7ff68759dd1950ff419ae981d79c319538bc9408b4d2f06';PRIOR_ACCEPT='7d1b43787278464cb9524558b7b6e4d672a42466fd68a6517cfecc9005b375d4'
EXPORT_SEAL='e7f5d75695f6fa35000848c8bf45250644abaefebdb63e073037c0ce4a32ff60';MEMBERS=('seed0','seed1','role','seed_mean','candidate');NAMES=(*MEMBERS,'prior_three','prior_two')


def table(path,token):
    check(sha(path)==token,'Changed points: '+str(path));frame=pd.read_parquet(path).sort_values(KEY,ignore_index=True)
    check(not frame.duplicated(KEY).any() and (len(frame),len(frame[KEY[:2]].drop_duplicates()),frame.game_id.nunique())==(62758,1559,32),'Wrong original keys');return frame


def predictions(out):
    record=read(out/'seal.json');pins=binding();parts=[out/f'w{week}_{part}/seal.json' for week in (17,18) for part in range(4)]
    check(record['binding']==pins and record['shards']==[sha(path) for path in parts] and record['forwards_per_member']==1559 and sum(record['history_bins'])==1559 and record['max_history_difference']<=1e-6,'Wrong serving seal')
    for path in parts:
        row=read(path);check(row['binding']==pins and row['calls']==[row['plays']]*3 and row['points']==sha(path.parent/'points.parquet') and
            row['denied']==[str(item.relative_to(ROOT)) for item in BLOCKED] and row['abi']>0 and len(row['affinity'])<=12 and row['input_sha256']==RAW[row['week']],'Wrong replay shard')
    frame=table(out/'points.parquet',record['points']);check(sha(PRIOR/'seal.json')==PRIOR_SEAL and sha(PRIOR.parent/'scored/acceptance.json')==PRIOR_ACCEPT,'Wrong previous raw replay')
    base=table(PRIOR/'points.parquet',read(PRIOR/'seal.json')['points']);check(frame[KEY+['week']].equals(base[KEY+['week']]),'Prior serving roster differs');xy=metrics.xy
    first,second,role=[xy(base,name) for name in ('seed0','seed1','integrated')]
    check(np.array_equal(role,xy(frame,'role')),'Different role member');three=((first+second)*.5+role)*.5;two=(first+role)*.5
    check(np.array_equal(three,xy(base,'candidate')) and np.array_equal(two,xy(base,'original')),'Prior point arithmetic differs')
    frame[['prior_three_x','prior_three_y']]=three;frame[['prior_two_x','prior_two_y']]=two
    check(np.array_equal(xy(frame,'seed_mean'),(xy(frame,'seed0')+xy(frame,'seed1'))*.5) and np.array_equal(xy(frame,'candidate'),(xy(frame,'seed_mean')+role)*.5),'Current point arithmetic differs');return frame


def parity(frame,truth):
    folder=FINAL/'comparison';check(sha(folder/'seal.json')==EXPORT_SEAL and sha(folder/'result.json')=='7232cca85d084e6d836f1abc2ac9356d674e14fe9bda082def44ff9a0ec9ab4f','Changed comparison exports');seal=read(folder/'seal.json')
    check(seal['acceptance']==ACCEPT,'Wrong campaign source');export=table(folder/'forecasts.parquet',seal['forecasts']);role=table(ROLE,seal['integrated'])
    for rows in (role,export):check(frame[KEY+['week']].equals(rows[KEY+['week']]) and np.array_equal(rows.player_role,truth.player_role),'Different reference keys or roles')
    xy=metrics.xy;ref=dict(seed0=xy(export,'route_time_seed0'),seed1=xy(export,'route_time_seed1'),role=xy(role,'player_energy'),seed_mean=xy(export,'time_pair'),candidate=xy(export,'time_with_integrated'),prior_two=xy(export,'incumbent'))
    check(np.array_equal((ref['seed0']+ref['seed1'])*.5,ref['seed_mean']) and np.array_equal((ref['seed_mean']+ref['role'])*.5,ref['candidate']),'Export arithmetic differs')
    target=truth[['x','y']].to_numpy();stats={}
    for name,expected in ref.items():
        current=xy(frame,name);scores=[float(np.sqrt(np.mean((points-target)**2))) for points in (expected,current)];delta=float(np.max(np.abs(current-expected)))
        check(delta<=.0002 and abs(scores[0]-scores[1])<=.000002,'Parity failed: '+name);stats[name]=dict(max_coordinate_delta_yards=delta,export_rmse=scores[0],native_rmse=scores[1],abs_rmse_delta_yards=abs(scores[0]-scores[1]))
    check(abs(stats['candidate']['export_rmse']-read(folder/'result.json')['scores']['all']['rmse']['time_with_integrated'])<1e-12,'Export score differs');return stats


def score(out,dest):
    frame=predictions(out);truth,raw=metrics.read_truth(json.loads(metrics.checked_bytes(metrics.SNAPSHOT,metrics.SNAPSHOT_HASH)));truth=truth.sort_values(KEY,ignore_index=True)
    check(frame[KEY+['week']].equals(truth[KEY+['week']]),'Wrong raw output keys');deltas=parity(frame,truth);target=truth[['x','y']].to_numpy();err={name:metrics.squared_errors(metrics.xy(frame,name)-target) for name in NAMES};scopes={};tables=[]
    for scope,mask in dict(all=np.ones(len(frame),bool),week17=frame.week.eq(17),week18=frame.week.eq(18),late_defenders=truth.player_role.eq('Defensive Coverage')&frame.frame_id.gt(10)).items():
        ids=frame.game_id[mask].to_numpy();games=pd.DataFrame(dict(game_id=ids,rows=1,**{name:value[mask] for name,value in err.items()})).groupby('game_id').sum();tables.append(games.reset_index().assign(scope=scope));pairs={}
        for base in ('prior_three','prior_two'):
            pairs['candidate_vs_'+base]=dict(**metrics.paired_game_bootstrap(err['candidate'][mask],err[base][mask],ids,2000,0),wins=int((games.candidate<games[base]).sum()))
        scopes[scope]=dict(rows=int(mask.sum()),games=len(games),rmse={name:metrics.pooled_rmse(value[mask]) for name,value in err.items()},pairs=pairs)
    rmse=scopes['all']['rmse'];check(abs(rmse['prior_three']-.4693532645213)<2e-6 and abs(rmse['prior_two']-.470690301)<2e-6 and abs(rmse['candidate']-.4680945764880564)<2e-6,'Native means did not reproduce')
    dest.mkdir(exist_ok=False);pd.concat(tables).to_csv(dest/'games.csv',index=False,float_format='%.17g');write(dest/'result.json',dict(scores=scopes,parity=deltas,prior_seal=PRIOR_SEAL,prior_acceptance=PRIOR_ACCEPT,
        export_seal=EXPORT_SEAL,raw=raw,seal=sha(out/'seal.json'),games=sha(dest/'games.csv'),source=sha(Path(__file__))))
    print(json.dumps(scopes['all'],indent=2))


def verify(out,dest):
    result=read(dest/'result.json');check(result['seal']==sha(out/'seal.json') and result['games']==sha(dest/'games.csv') and result['source']==sha(Path(__file__)),'Changed scores or evidence')
    def evidence(_):return predictions(out),result['scores'],pd.read_csv(dest/'games.csv'),sha(dest/'result.json')
    with patch.object(independent,'predictions',evidence):audit=independent.verify('route_clock_serving')
    check(audit['paired_intervals']==8,'Missing matched comparisons');record=dict(accepted=True,scope='original development serving replay, not a held-out generalization test',scores_verified=sum(len(scope['rmse']) for scope in result['scores'].values()),independent_source=sha(Path(independent.__file__)),**audit)
    path=dest/'acceptance.json'
    if path.exists():check(read(path)==record,'Acceptance changed')
    else:write(path,record)
    print(json.dumps(record,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['score','verify']);parser.add_argument('raw',type=Path);parser.add_argument('dest',type=Path);args=parser.parse_args()
    check(all(path.resolve().parent==HERE for path in (args.raw,args.dest)) and len(os.sched_getaffinity(0))<=12 and os.environ.get('CUDA_VISIBLE_DEVICES')=='','Local CPU-only study');{'score':score,'verify':verify}[args.action](args.raw,args.dest)
