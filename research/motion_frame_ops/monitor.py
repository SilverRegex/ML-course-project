"""Mirror fixed-pass artifacts and independently verify all score and bootstrap calculations."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from research.scene_relative_risk import monitor
from research.trajectory_verification import verify as auditor
from research.energy_seed_mean.evaluate import sha, read, dump, check


def sealed_points(study):
    folder=ROOT/'runtime'/study/'monitor/final';out=folder/'comparison';mapping=read(folder/'hashes.json')
    check(mapping==read(folder.parent/'status.json')['files'] and all(sha(folder/k)==v for k,v in mapping.items()),'Incomplete mirror')
    seal=read(out/'seal.json');check(seal['forecasts']==sha(out/'forecasts.parquet') and seal['acceptance']==sha(folder/'full_acceptance.json'),'Changed evidence')
    f=pd.read_parquet(out/'forecasts.parquet'); integrated_path=ROOT/'research/role_corridor_energy/means.parquet';check(sha(integrated_path)==seal['integrated'],'Wrong integrated member');fixed=pd.read_parquet(integrated_path).sort_values(auditor.KEY,ignore_index=True);check(f[auditor.KEY].equals(fixed[auditor.KEY]),'Member roster differs');integrated=auditor.xy(fixed,'player_energy')
    sources=read(folder/'full_acceptance.json');commit=read(ROOT/'research'/study/'verified_start.json')['start']['commit']
    for arm in ('motion','field'):
        seeds=[]
        for seed in (0,1):
            name=f'motion_{arm}_seed{seed}';e=sources[name]['evaluation'];check((e['training_commit'],e['model'],e['controls'],e['seed'],e['epoch'],e['selection'],e['model_kind'],e['training_backend'],e['raw_target_rows'],e['validation_plays'])==(commit,'discovery_motion_frame',{'axes':arm},seed,120,'fixed_final_pass','ema','cuda',62758,1559),'Wrong member identity');seeds.append(auditor.xy(f,name))
        m=(seeds[0]+seeds[1])*.5
        check(np.array_equal(m,auditor.xy(f,arm+'_pair')) and np.array_equal((m+integrated)*.5,auditor.xy(f,arm+'_with_integrated')),'Mixing differs')
    report=read(out/'result.json');check(sha(out/'games.csv')==report['games'],'Changed game sums');return f,report['scores'],pd.read_csv(out/'games.csv'),sha(out/'result.json')

if __name__=='__main__':
    name='motion_frame_ops';monitor.CAMPAIGNS[name]='motion-frame-';monitor.FILES+=('cpu_receipt.json','full_command.json','full/plan.json','preflight_command.json','preflight/plan.json');monitor.main(name)
    from unittest.mock import patch
    try:
        with patch.object(auditor,'predictions',sealed_points): result=auditor.verify(name)
        dump(monitor.OUT/'raw_verification.json',result);monitor.publish('verified',files=read(monitor.OUT/'final/hashes.json'),verification=sha(monitor.OUT/'raw_verification.json'),attention_required=False)
    except Exception as exc:
        monitor.publish('verification_failed',attention_required=True,error=repr(exc),files=read(monitor.OUT/'final/hashes.json'));raise
