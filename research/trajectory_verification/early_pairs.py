"""Score prespecified final candidate pairs while matched controls are still running."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shlex
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),str(ROOT/'src')]
from research.energy_seed_mean import evaluate as stats

SPEC={'landmark_dropout':('landmark_intermittent','discovery_landmark_dropout',{'landmarks':'intermittent'}),'temporal_error_sharing':('share_cumulative','discovery_temporal_sharing',{'basis':'cumulative'})}
SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8','t_a800'];PY='/AIRvePFS/dair/zcy-data/nfl-trajectory/envs/neural/bin/python'
REMOTE='''import hashlib,json,os,subprocess,sys
from pathlib import Path
ops=Path(sys.argv[1]);name=sys.argv[2];commit=sys.argv[3];root=ops.parents[2];run=ops/'full/runs'/name;read=lambda p:json.loads(p.read_bytes());start=read(ops/'start.json');owner=read(ops/'owner.json');assert start['commit']==commit and start['ops']==str(ops) and all(owner[k]==start[k] for k in ('pid','created','commit','command')); status=read(run/'status.json');assert status['state']=='complete' and status['pass']==120 and (run/'result.json').is_file()
raw=root.parent/'discovery-56f234f/out/neural/discovery_ops/final_scoring/raw';canonical=ops/'replay/full'/name; review=root.parent.parent/'reviews'/('complete_candidate_'+name+'_'+commit[:12]);dest=canonical if (canonical/'evaluation/final_evaluation.json').is_file() else review
if not (dest/'evaluation/final_evaluation.json').is_file():
 dest.mkdir(exist_ok=False);env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1','PYTHONPATH':str(root/'src'),'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'1'};commands=[[sys.executable,str(root/'scripts/export_discovery_final.py'),'--run',str(run),'--output',str(dest/'final.pt'),'--expected-passes','120'],[sys.executable,str(root/'scripts/evaluate_discovery_final.py'),'--checkpoint',str(dest/'final.pt'),'--run',str(run),'--release',str(root),'--raw-dir',str(raw),'--output-dir',str(dest/'evaluation'),'--threads','2']]
 with (dest/'commands.json').open('x') as f:json.dump(commands,f,indent=2)
 with (dest/'replay.log').open('x') as f:
  for c in commands:subprocess.run(c,stdout=f,stderr=subprocess.STDOUT,env=env,cwd=root,check=True)
p=dest/'evaluation/final_predictions.parquet';ev=read(dest/'evaluation/final_evaluation.json');assert ev['source_training_state_sha256']==read(run/'training_state/latest.json')['sha256'] and ev['training_commit']==commit and ev['prediction_sha256']==hashlib.sha256(p.read_bytes()).hexdigest();print(json.dumps({'file':str(p),'report':ev,'canonical':dest==canonical}))'''


def replay(args):
    campaign,seed,base=args;root=base/campaign/f'seed_{seed}';root.mkdir(parents=True,exist_ok=False);start=stats.read(ROOT/'research'/campaign/'verified_start.json')['start'];prefix,model,controls=SPEC[campaign];name=f'{prefix}_seed{seed}'
    r=subprocess.run(SSH+[shlex.join([PY,'-',start['ops'],name,start['commit']])],input=REMOTE,text=True,capture_output=True)
    if r.returncode:raise RuntimeError(f'{name}: {r.stderr[-1500:]}')
    binding=json.loads(r.stdout);ev=binding['report'];stats.check((ev['epoch'],ev['model_kind'],ev['selection'],ev['model'],ev['controls'],ev['seed'],ev['raw_target_rows'],ev['validation_plays'],ev['training_backend'],ev['evaluation_backend'],ev['preflight'])==(120,'ema','fixed_final_pass',model,controls,seed,62758,1559,'cuda','cpu',False),'Incorrect source member')
    path=root/'points.parquet'
    with path.open('xb') as f:subprocess.run(SSH+[shlex.join(['cat',binding['file']])],stdout=f,check=True)
    stats.check(stats.sha(path)==ev['prediction_sha256'],'Transfer checksum mismatch');stats.dump(root/'binding.json',binding);print(name,'fixed EMA',ev['replay_rmse_yards'],flush=True)


def score(base,campaign):
    inc=ROOT/'runtime/objective_transport/forecasts.parquet';stats.check(stats.sha(inc)=='a295a3b87514472cefb42855a58a21281d817b34a15865930f0cc1bf23731f60','Changed comparison');ref=pd.read_parquet(inc);key=stats.KEYS+['week'];truth,raw=stats.read_truth(json.loads(stats.checked_bytes(stats.SNAPSHOT,stats.SNAPSHOT_HASH)));stats.check(truth[key].equals(ref[key]),'Raw and archived keys differ');y=truth[['x','y']].to_numpy();points={'operating':stats.xy(ref,'direct_mean')};bindings=[]
    for seed in (0,1):
        folder=base/campaign/f'seed_{seed}';b=stats.read(folder/'binding.json');path=folder/'points.parquet';stats.check(stats.sha(path)==b['report']['prediction_sha256'],'Changed member');rows=pd.read_parquet(path).sort_values(stats.KEYS,ignore_index=True);stats.check(rows[key].equals(ref[key]) and np.array_equal(rows[['x','y']].to_numpy(),y),'Raw coordinate membership mismatch');v=stats.xy(rows,'pred');stats.check(abs(np.sqrt(np.mean((v-y)**2))-b['report']['replay_rmse_yards'])<1e-12,'Member score mismatch');points[f'seed_{seed}']=v;bindings.append(b)
    pair=(points['seed_0']+points['seed_1'])/2;points['pair']=pair;points['registered_blend']=(pair+stats.xy(ref,'integrated'))/2 if campaign=='landmark_dropout' else (2*pair+stats.xy(ref,'gaussian'))/3;errors={k:np.square(v-y).sum(1) for k,v in points.items()};scopes={};totals=[]
    for scope,m in dict(all=np.ones(len(y),bool),week17=ref.week==17,week18=ref.week==18,late_defenders=truth.player_role.eq('Defensive Coverage')&truth.frame_id.gt(10)).items():
        g=ref.game_id[m];ss=pd.DataFrame(dict(game_id=g.to_numpy(),rows=1,**{k:v[m] for k,v in errors.items()})).groupby('game_id').sum();totals.append(ss.reset_index().assign(scope=scope));scopes[scope]=dict(rows=int(m.sum()),rmse={k:stats.pooled_rmse(v[m]) for k,v in errors.items()},versus_operating={k:dict(**stats.paired_game_bootstrap(errors[k][m],errors['operating'][m],g,2000,0),wins=int((ss[k]<ss.operating).sum())) for k in ('pair','registered_blend')})
    dest=base/campaign/'fixed_final';dest.mkdir(exist_ok=False);games=dest/'games.csv';pd.concat(totals).to_csv(games,index=False,float_format='%.17g');rr=scopes['all']['rmse'];stats.dump(dest/'result.json',dict(campaign=campaign,source=stats.sha(Path(__file__)),raw=raw,bindings=bindings,scores=scopes,games=stats.sha(games),target_met=min(rr['pair'],rr['registered_blend'])<=.45));print(campaign,rr,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['run','score']);p.add_argument('directory',type=Path);a=p.parse_args();base=a.directory.resolve()
    if a.stage=='run':
        base.mkdir(parents=True,exist_ok=False)
        with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(replay,[(n,s,base) for n in SPEC for s in (0,1)]))
    for n in SPEC:score(base,n)
