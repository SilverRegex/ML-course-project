"""Run both seeds/axes on the release CPU; retain the original evidence."""
import math
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT/'research/pass_frame_registry'),str(ROOT/'scripts'),str(ROOT/'src')]
import cpu_preflight
import run_leading_experiments as launcher
from run_next_iteration_after_current import preflight_plan,load_training_state


def check(ok,msg):
    if not ok:raise ValueError(msg)


def validated_plan():
    plan=launcher.read_json(HERE/'training_plan.json');baseline=launcher.read_json(ROOT/'research/route_progress_clock/training_plan.json');axes={'progress':'motion','time':'field'}
    wanted=[dict(row,model='discovery_motion_frame',controls={'axes':axes[row['controls']['clock']]},name=f"motion_{axes[row['controls']['clock']]}_seed{row['seed']}") for row in baseline['jobs']]
    check(plan['jobs']==wanted and len(wanted)==4,'Budget, controls or seed pairs differ from the frozen design');return plan


def check_rows(rows,jobs,commit):
    check([row['job'] for row in rows]==[job.name for job in jobs],'CPU roster mismatch')
    for row,job in zip(rows,jobs,strict=True):
        ev=row['evaluation'];sources=launcher.training_source_hashes(ROOT/'scripts/train_leading.py',jobs=[job]);expected=dict(model=job.model,controls=job.controls,seed=job.seed,training_commit=commit,training_source_sha256=sources,training_backend='cpu',evaluation_backend='cpu',raw_target_rows=1205,validation_plays=32,epoch=2,selection='fixed_final_pass',model_kind='ema',batch_size=64,preflight=True)
        check(all(ev.get(key)==value for key,value in expected.items()) and 'src/nfl_motion_frame.py' in sources,'Wrong CPU replay/source identity')
        check(row['optimizer_updates']==row['ema_updates']==4 and row['train_plays']==128 and row['parameters']>0 and ev['absolute_difference_yards']<=2e-6,'Wrong CPU budget or replay')
        check(len(row['epochs'])==2 and all(epoch['pass']==index and epoch['evaluated_model']=='ema' and epoch['skipped_optimizer_steps']==0 and {'position_loss','motion_loss'}<=epoch['train_components'].keys() and all(math.isfinite(v) for v in [epoch['train_loss'],epoch['validation_rmse_yards'],*epoch['train_components'].values()]) for index,epoch in enumerate(row['epochs'],1)),'Nonfinite or incomplete CPU epoch')
    check(len({row['parameters'] for row in rows})==1 and len({row['evaluation']['run_split_sha256'] for row in rows})==1,'Unmatched CPU arms')


def cpu(dest,commit):
    from device_policy import p
    check(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU training requires CUDA hidden');jobs=launcher.validate_jobs(preflight_plan(validated_plan()));cache=ROOT/'data/cache/leading_reference';trainer=ROOT/'scripts/train_leading.py';check(launcher.validate_assets(jobs,cache,trainer)==p.CACHE,'Cache mismatch')
    dest.mkdir(parents=True,exist_ok=False);settings=dict(root=str(dest),cache=str(cache),trainer=str(trainer),python=sys.executable,batch_size=64,workers=0,threads=3);rows=[]
    for job in jobs:
        row=cpu_preflight.run_job(job,settings);run=dest/'runs'/job.name;cond=launcher.read_json(run/'conditions.json');state=load_training_state(run/'training_state/latest.json',cond['training_identity'])
        check(cond['git_commit']==commit and state['completed_pass']==2 and row['evaluation']['normalization_contract_sha256']==p.NORM and row['evaluation']['cache_sha256']==p.CACHE,'Wrong CPU provenance')
        row['ema_updates']=state['ema']['updates'];del state;rows.append(row);print('CPU gate',job.name,row['evaluation']['replay_rmse_yards'],flush=True)
    check_rows(rows,jobs,commit);return dict(commit=commit,plan_sha256=p.digest(HERE/'training_plan.json'),cache_sha256=p.CACHE,jobs=rows)
