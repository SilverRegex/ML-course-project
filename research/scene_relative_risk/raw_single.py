"""Replay an immutable scene-risk checkpoint one shuffled play at a time before opening labels."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from nfl_scene_risk import SceneRiskModel
from research.role_corridor_serving import predictor as serving
from research.objective_transport.raw_replay import RAW
from research.seed_objective_ensemble.replay import request, seal
from research.energy_seed_mean.evaluate import check, sha, read, dump

KEY=serving.KEYS
TRUTH={17:'7c9e00893a65633f31ea889433da1f0049505ec0aaf1b82d1e3f2351e37fa983',18:'f41227db6b7499044619acbc49d4018f81f2fdd3bb26d2f5216f226f84c3825d'}

def identity(run, risk, seed):
    receipt=read(run/'export.json')['export'];ck=serving.load_pinned(run/'final.pt',receipt['sha256']);conditions=ck['conditions'];args=conditions['arguments'];norm=conditions['normalization']
    check((ck['model'],ck['epoch'],ck['selection'],ck['model_kind'],args['seed'],ck['controls'])==('discovery_scene_risk',120,'fixed_final_pass','ema',seed,{'risk':risk}),'Wrong registered scene-risk member or final EMA')
    check(conditions['validation_target_rows']==62758 and conditions['training_plays']==12544 and norm['contract_sha256']==serving.NORM_SHA and ck['source_training_state_sha256']==receipt['source_training_state_sha256'] and ck['rmse_yards']==receipt['rmse_yards'],'Wrong split/normalization/state')
    for p in ('src/nfl_scene_risk.py','src/nfl_role_decomposition.py','src/nfl_champion.py','src/nfl_champion_context.py','src/nfl_exploration_common.py'):
        check(sha(ROOT/p)==conditions['training_identity']['source_sha256'][p],'Changed inference source '+p)
    return ck,norm,receipt

@torch.inference_mode()
def worker(run,w,part,risk,seed):
    ck,norm,receipt=identity(run,risk,seed);net=SceneRiskModel(hidden_dim=ck['hidden_dim'],**ck['controls']).eval();net.load_state_dict(ck['state_dict'],strict=True)
    history=ROOT/f'data/raw/train/input_2023_w{w}.csv';check(sha(history)==RAW[w],'Changed raw inputs');dest=run/f'w{w}_{part}';dest.mkdir(exist_ok=False);mu=np.array([norm['target_mean'][k] for k in ('dx','dy')]);sd=np.array([norm['target_std'][k] for k in ('dx','dy')]);rng=np.random.default_rng(341+w*10+part)
    abi=seal([history,dest,Path(sys.base_prefix),ROOT/'.venv-neural',Path('/usr/lib'),Path('/usr/share/zoneinfo'),Path('/sys/devices/system/cpu'),Path('/proc/cpuinfo')]);check(abi>0,'No file read isolation');
    for path in (ROOT/f'data/raw/train/output_2023_w{w}.csv',ROOT/'runtime/objective_transport/forecasts.parquet'):
        try:path.read_bytes()
        except PermissionError:continue
        raise ValueError('Unexpected label/comparison access')
    rows=[];calls=0
    for j,((g,k),obs) in enumerate(pd.read_csv(history,usecols=serving.HISTORY).groupby(KEY[:2],sort=True)):
        if j%2!=part:continue
        req,obs=request(g,k,obs,rng);play=serving.parse_play(req,obs);sample=serving.encode(play,norm);m=net(sample)['mean'][0,:play.targets,:play.horizon].double().numpy();xy=(play.release[:play.targets,None]+(-1 if play.left else 1)*(m*sd+mu)).reshape(-1,2)[play.take];check(np.isfinite(xy).all() and xy.shape==(len(req),2),'Invalid physical forecast');req[['pred_x','pred_y']]=xy;rows.append(req);calls+=1
    f=pd.concat(rows,ignore_index=True).sort_values(KEY,ignore_index=True);p=dest/'predictions.parquet';f.to_parquet(p,index=False);dump(dest/'seal.json',dict(weight=receipt['sha256'],raw=RAW[w],part=part,week=w,rows=len(f),plays=calls,table=sha(p),landlock=abi))


def audit(run,risk,seed):
    _,_,receipt=identity(run,risk,seed);tables=[];labels=[];seals=[]
    for w in (17,18):
        for part in (0,1):
            d=run/f'w{w}_{part}';s=read(d/'seal.json');p=d/'predictions.parquet';check((s['weight'],s['week'],s['part'],s['table'],s['raw'])==(receipt['sha256'],w,part,sha(p),RAW[w]) and s['landlock']>0,'Changed prediction shard');tables.append(pd.read_parquet(p));seals.append(s)
        p=ROOT/f'data/raw/train/output_2023_w{w}.csv';check(sha(p)==TRUTH[w],'Changed weekly targets');labels.append(pd.read_csv(p,usecols=KEY+['x','y']).assign(week=w))
    f=pd.concat(tables).sort_values(KEY,ignore_index=True);y=pd.concat(labels).sort_values(KEY,ignore_index=True);check(not f.duplicated(KEY).any() and f[KEY].equals(y[KEY]) and len(f)==62758 and f.game_id.nunique()==32 and f[KEY[:2]].drop_duplicates().shape[0]==1559 and sum(s['plays'] for s in seals)==1559,'Raw coverage failed');err=np.square(f[['pred_x','pred_y']].to_numpy()-y[['x','y']].to_numpy());rmse=float(np.sqrt(err.mean()));check(abs(rmse-receipt['rmse_yards'])<=2e-6,'Mismatch with fixed trainer EMA score')
    out=dict(model=f'scene_{risk}_seed{seed}',open_labels_after_prediction=True,protocol=sha(Path(__file__).with_name('protocol.md')),script=sha(Path(__file__)),trained_checkpoint=receipt,raw_inputs=RAW,raw_targets=TRUTH,seals=seals,rows=len(f),plays=1559,games=32,rmse_yards=rmse,recorded_difference=rmse-receipt['rmse_yards'],by_week={str(w):float(np.sqrt(err[y.week==w].mean())) for w in (17,18)},target_reached=rmse<=.45);dump(run/'raw_replay.json',out);print(json.dumps({k:out[k] for k in ('model','rows','rmse_yards','recorded_difference','target_reached')}))

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('phase',choices=['run','worker','audit']);ap.add_argument('folder',type=Path);ap.add_argument('--week',type=int,choices=(17,18));ap.add_argument('--part',type=int,choices=(0,1));ap.add_argument('--risk',choices=('split','ordinary'),default='split');ap.add_argument('--seed',type=int,choices=(0,1),default=0);a=ap.parse_args();check(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU replay only');torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if a.phase=='worker':worker(a.folder,a.week,a.part,a.risk,a.seed)
    elif a.phase=='audit':audit(a.folder,a.risk,a.seed)
    else:
        def invoke(pair):
            w,p=pair
            with (a.folder/f'w{w}_{p}.log').open('x') as f:subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),'worker',str(a.folder),'--week',str(w),'--part',str(p),'--risk',a.risk,'--seed',str(a.seed)],stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,check=True)
        with ThreadPoolExecutor(max_workers=4) as group:list(group.map(invoke,[(w,p) for w in (17,18) for p in (0,1)]))
        audit(a.folder,a.risk,a.seed)
