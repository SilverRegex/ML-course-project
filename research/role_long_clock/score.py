"""Score the sealed member predictions; no code in this process fits weights."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from research.role_priority import diagnostics_routing as routing
from analyze_leading import KEYS,paired_game_bootstrap,pooled_rmse,squared_errors

PRIMARY='two_roles_with_gaussian_pair'
ARCHIVE=('91f8ea0dc5ae1ecf20ea584f08f0240ee3a804fc98fdb57287d6edafc56fa8da','6b8d5386c17d8a8bd286dabe6cbbb4d4085240a5f34c842f2673655172bea180')


def digest(path):
    with path.open('rb') as stream: return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path,expected=None):
    if expected: assert digest(path)==expected,path
    return json.loads(path.read_bytes())


def points(path,expected):
    assert digest(path)==expected,path
    table=pd.read_parquet(path).sort_values(KEYS,ignore_index=True)
    assert not table.duplicated(KEYS).any() and not table.isna().any().any()
    return table


def xy(table,prefix): return table[[prefix+'_x',prefix+'_y']].to_numpy(dtype=float)


def controls():
    folder=ROOT/'research/landmark_control_replay/raw';seal=read(folder/'seal.json','a38d05617af6b129c7ff68759dd1950ff419ae981d79c319538bc9408b4d2f06')
    gaussian=points(folder/'points.parquet',seal['points'])
    report=read(ROOT/'research/seed_objective_ensemble/raw_release.json','0ba7616cacb84a84847ef6dc7e1727b62e910f69ce3366d82de6a1a8a44c30cb');parts=[]
    for shard in report['shards']:
        part=ROOT/f'runtime/seed_objective_replay/w{shard["week"]}_{shard["part"]}';assert shard==read(part/'seal.json') and shard['landlock']>0
        parts.append(points(part/'points.parquet',shard['table']))
    roles=pd.concat(parts,ignore_index=True).sort_values(KEYS,ignore_index=True);keys=gaussian[KEYS+['week']]
    assert len(keys)==62758 and roles[KEYS+['week']].equals(keys) and np.max(np.abs(xy(gaussian,'integrated')-xy(roles,'role0')))<.0002
    result={}
    for seed in (0,1):
        folder=ROOT/f'runtime/role_corridor_confirmation/seed_{seed}';receipt=read(folder/'result.json',ARCHIVE[seed]);table=points(folder/'forecasts.parquet',receipt['artifact_hashes']['forecasts.parquet'])
        assert table[KEYS+['week']].equals(keys)
        for stage in ('role','moving'):result[f'{stage}{seed}']=xy(table,stage)
        result[f'energy{seed}']=xy(gaussian,'integrated') if seed==0 else xy(roles,'role1')
    return keys,result,xy(gaussian,'seed0'),xy(gaussian,'seed1')


def treatments(keys):
    release=digest(HERE/'release/seal.json');values={};receipts={}
    for seed in (0,1):
        folder=HERE/f'heads/seed{seed}';seal=read(folder/'release/seal.json');training=read(HERE/f'runs/full_cuda_{seed}/complete.json')
        assert seal['release']==training['release']==release and seal['role']==training['final_sha256'] and seal['seed']==seed and seal['restriction']['weeks']==[17,18]
        assert seal['implementation']==digest(HERE/'heads.py') and seal['rows']==62758 and seal['plays']==1559
        assert training['epoch']==120 and training['cumulative_updates']==23520 and not training['skipped']
        table=points(folder/'release/points.parquet',seal['points']);assert table[KEYS+['week']].equals(keys)
        for stage in ('role','moving','energy'):values[f'{stage}{seed}']=xy(table,stage)
        receipts[seed]=seal
    return values,receipts


def mix(members,gzero,gone):
    points=dict(members);gpair=.5*(gzero+gone);rolepair=.5*(members['energy0']+members['energy1'])
    for seed in (0,1):
        role=points[f'energy{seed}'];points[f'energy{seed}_with_gaussian0']=.5*(role+gzero);points[f'energy{seed}_with_gaussian_pair']=.5*(role+gpair)
    points.update(two_roles=rolepair,two_roles_with_gaussian0=.5*(rolepair+gzero));points[PRIMARY]=.5*(rolepair+gpair);return points


def compare(native,long,truth,mask):
    group=truth.game_id.to_numpy()[mask];result={};losses={}
    for name in native:
        base=native[name][mask];candidate=long[name][mask];interval=paired_game_bootstrap(candidate,base,group,2000,0)
        sums=pd.DataFrame(dict(game=group,native=base,long_clock=candidate)).groupby('game').sum();diff=sums.native-sums.long_clock
        result[name]=dict(native=pooled_rmse(base),long_clock=pooled_rmse(candidate),**interval,wins=int((diff>0).sum()),ties=int((diff==0).sum()),losses=int((diff<0).sum()))
        losses[name]=sums
    return result,losses


def main():
    from lock_readouts import check
    readout_binding=check()
    keys,members,gzero,gone=controls();long,receipts=treatments(keys);native=mix(members,gzero,gone);long=mix(long,gzero,gone)
    truth,raw=routing.read_truth(read(ROOT/routing.SNAPSHOT,routing.SNAPSHOT_HASH));assert truth[KEYS+['week']].equals(keys)
    target=truth[['x','y']].to_numpy();errors=lambda predictions:{name:squared_errors(value-target) for name,value in predictions.items()}
    nerr,lerr=errors(native),errors(long);masks=dict(pooled=np.ones(len(truth),dtype=bool),week17=truth.week.eq(17),week18=truth.week.eq(18),receiver=truth.player_role.eq('Targeted Receiver'),coverage=truth.player_role.eq('Defensive Coverage'),late_coverage=truth.player_role.eq('Defensive Coverage')&truth.frame_id.gt(10))
    report={};groups=None
    for slice_name,mask in masks.items():
        report[slice_name],game=compare(nerr,lerr,truth,mask)
        if slice_name=='pooled':groups=pd.concat(game,names=['comparison','game_id']).reset_index()
    pooled=report['pooled'];primary=pooled[PRIMARY];assert abs(pooled['energy0_with_gaussian_pair']['native']-.4693532645213)<1e-11
    gates=dict(practical_gain=primary['improvement_yards']>=.005,positive_lower_bound=primary['ci95_low_yards']>0,
               same_direction_both_seeds=all(pooled[f'energy{seed}_with_gaussian_pair']['improvement_yards']>0 for seed in (0,1)))
    result=dict(primary=PRIMARY,gates=gates,practical_success=all(gates.values()),absolute_goal_met=primary['long_clock']<=.45,full=report,
                counts={name:int(mask.sum()) for name,mask in masks.items()},fixed_gaussian_rmse={name:pooled_rmse(squared_errors(points-target)) for name,points in [('seed0',gzero),('seed1',gone),('pair',.5*(gzero+gone))]},
                seals=receipts,raw_csv_sha256=raw,protocol_sha256=digest(HERE/'release/protocol.md'),readout_binding=readout_binding,score_sha256=digest(Path(__file__)))
    folder=HERE/'scored';folder.mkdir(exist_ok=False);groups.to_csv(folder/'game_errors.csv',index=False)
    (folder/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(dict(primary=primary,gates=gates),indent=2),flush=True)


if __name__=='__main__':main()
