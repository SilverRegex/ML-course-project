import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pytest
from research.motion_frame_ops import compare,device_policy as policy,preflight


def test_overlapping_peer_reservations_and_exiting_trainer():
    all_devices=set(range(8));old=policy.blocked({3,4,5,6},{'old':'complete','last':'running'},{'old':5,'last':4},{'old'})
    later=policy.blocked(all_devices,{'a':'pending','b':'complete'},{'b':0},set())
    assert policy.FIXED-(old|later)==set()
    later=policy.blocked(all_devices,{'a':'running','b':'complete'},{'a':1,'b':0},set())
    assert policy.FIXED-(old|later)=={6}
    for states,slots,live in [({'a':'failed'},{'a':5},set()),({'a':'running'},{},set()),({'a':'complete'},{'a':9},set()),({'a':'pending'},{},{'orphan'})]:
        with pytest.raises(ValueError):policy.blocked(all_devices,states,slots,live)


def test_registry_and_measured_free_admission():
    plan=preflight.validated_plan();short=preflight.launcher.validate_jobs(preflight.preflight_plan(plan));job=short[0];assert len(short)==4 and job.min_free_mib==8192
    for item in short:
        assert 'src/nfl_motion_frame.py' in preflight.launcher.training_source_hashes(preflight.ROOT/'scripts/train_leading.py',jobs=[item])
    gpu=policy.launcher.GPU;devices=[gpu(5,'five',59000,100,22000,81000),gpu(6,'six',74000,67,7356,81000)]
    choose=lambda occupied:policy.launcher.job_gpu_candidates(job,devices,policy.FIXED,occupied,{},default_min_free_mib=2048,idle_seconds=0,now=0,utilization_limit=100)
    assert choose(set()).index==5 and choose({5}) is None


def test_archived_raw_comparison_and_blend():
    root=preflight.ROOT;runtime=root/'runtime/motion_frame_ops';runtime.mkdir(exist_ok=True);archive=root/'runtime/blend_capacity/replays/champion_gaussian';reference=archive/'final_predictions.parquet';report=json.loads((archive/'final_evaluation.json').read_bytes())
    with TemporaryDirectory(dir=runtime) as temp:
        ops=Path(temp);refs=ops/'references';refs.mkdir();os.link(reference,refs/'gaussian.parquet')
        for week in (17,18):
            name=f'output_2023_w{week}.csv';os.link(root/'data/raw/train'/name,refs/name)
        receipts={};base=pd.read_parquet(reference);truth=pd.concat([pd.read_csv(refs/f'output_2023_w{week}.csv',usecols=compare.KEY+['x','y']) for week in (17,18)]).sort_values(compare.KEY).reset_index(drop=True)
        base=base.sort_values(compare.KEY).reset_index(drop=True);coords=base[['pred_x','pred_y']].to_numpy();target=truth[['x','y']].to_numpy();assert abs(np.sqrt(((coords-target)**2).mean())-report['replay_rmse_yards'])<1e-12
        for index,row in enumerate(preflight.validated_plan()['jobs']):
            name=row['name'];folder=ops/'replay/full'/name/'evaluation';folder.mkdir(parents=True);path=folder/'final_predictions.parquet';pred=base[compare.KEY+['week','pred_x','pred_y']].copy();offset=.01*index;pred['pred_x']+=offset;pred.to_parquet(path,index=False)
            receipts[name]=dict(evaluation=dict(prediction_sha256=compare.digest(path)),rmse=float(np.sqrt(((pred[['pred_x','pred_y']].to_numpy()-target)**2).mean())))
        (ops/'full_acceptance.json').write_text(json.dumps(receipts));compare.compare(ops);out=ops/'comparison';result=json.loads((out/'result.json').read_bytes());points=pd.read_parquet(out/'forecasts.parquet');fixed=pd.read_parquet(root/'research/role_corridor_energy/means.parquet').sort_values(compare.KEY)
        assert len(points)==62758 and set(result['scores'])=={'all','week17','week18','late_defenders'} and len(result['scores']['all']['pairs'])==6
        for axes in ('motion','field'):
            average=(points[f'motion_{axes}_seed0_x']+points[f'motion_{axes}_seed1_x'])/2
            np.testing.assert_array_equal(average,points[f'{axes}_pair_x']);np.testing.assert_array_equal((average+fixed.player_energy_x.to_numpy())/2,points[f'{axes}_with_integrated_x'])
