"""Run the registered training, export and raw scoring commands for each arm on CPU."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT/'research/pass_frame_registry'), str(ROOT/'scripts'), str(ROOT/'src')]
import cpu_preflight
import run_leading_experiments as launcher
from run_next_iteration_after_current import preflight_plan


def check_rows(rows, jobs):
    if [r['job'] for r in rows] != [j.name for j in jobs]:
        raise ValueError('Incomplete CPU admission roster')
    for row,job in zip(rows,jobs,strict=True):
        e=row['evaluation']; sources=launcher.training_source_hashes(ROOT/'scripts/train_leading.py',jobs=[job]);expected=dict(model=job.model,controls=job.controls,seed=job.seed,training_source_sha256=sources,training_backend='cpu',evaluation_backend='cpu',raw_target_rows=1205,epoch=2,model_kind='ema')
        fractions=[a['train_components']['hidden_play_fraction'] for a in row['epochs']]
        if not all(v==0. if job.controls['landmarks']=='continuous' else .15<v<.85 for v in fractions):raise ValueError('Unexpected play masking')
        if any(e.get(k)!=v for k,v in expected.items()) or 'src/nfl_landmark_dropout.py' not in sources or row['optimizer_updates']!=4 or e['absolute_difference_yards']>2e-6 or not all({'position_loss','motion_loss','hidden_play_fraction'}<=a['train_components'].keys() for a in row['epochs']):raise ValueError('Failed real trainer or replay gate: '+job.name)
    if len({r['parameters'] for r in rows})!=1 or len({r['evaluation']['run_split_sha256'] for r in rows})!=1:raise ValueError('Unmatched controls')


def cpu(dest):
    if os.getenv('CUDA_VISIBLE_DEVICES')!='':raise ValueError('Local gate must have CUDA hidden')
    plan=HERE/'training_plan.json';jobs=launcher.validate_jobs(preflight_plan(launcher.read_json(plan)));tr=ROOT/'scripts/train_leading.py';cache=ROOT/'data/cache/leading_reference';data_sha=launcher.validate_assets(jobs,cache,tr);dest.mkdir(parents=True,exist_ok=False);settings=dict(root=str(dest),cache=str(cache),trainer=str(tr),python=sys.executable,batch_size=64,workers=0,threads=3);rows=[]
    for job in jobs:
        # Limit transient disk consumption. Keep predictions, inputs, commands and raw score receipt.
        r=cpu_preflight.run_job(job,settings);rows.append(r);d=dest/'runs'/job.name
        for n in ('training_state','best.pt','final.pt'):
            p=d/n
            if p.is_dir():shutil.rmtree(p)
            elif p.exists():p.unlink()
        print(job.name, r['evaluation']['raw_target_rows'],r['evaluation']['absolute_difference_yards'],flush=True)
    check_rows(rows,jobs);(dest/'receipt.json').write_text(json.dumps(dict(plan_sha256=launcher.digest(plan),cache_sha256=data_sha,jobs=rows),indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('out',type=Path);cpu(p.parse_args().out.resolve())
