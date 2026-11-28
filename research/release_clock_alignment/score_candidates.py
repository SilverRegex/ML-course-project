"""Replay the two fixed release-clock seeds without waiting for the direct controls."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import numpy as np
import pandas as pd
import torch

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from nfl_release_clock import ReleaseClockModel
from research.objective_transport.raw_replay import RAW
from research.role_corridor_serving import predictor as serving
from research.energy_seed_mean import evaluate as metrics
from research.seed_objective_ensemble.replay import request,seal

KEY=metrics.KEYS;sha,check,read,dump=metrics.sha,metrics.check,metrics.read,metrics.dump
REF='a295a3b87514472cefb42855a58a21281d817b34a15865930f0cc1bf23731f60'


def model(run,seed):
    d=run/f'seed{seed}';rec=read(d/'export.json');ck=serving.load_pinned(d/'final.pt',rec['sha256']);c=ck['conditions'];binding=read(HERE/'verified_start.json')['start']
    check((ck['model'],ck['epoch'],ck['model_kind'],ck['selection'],ck['controls'],c['arguments']['seed'],c['git_commit'])==('discovery_release_clock',120,'ema','fixed_final_pass',{'clock':'release'},seed,binding['commit']),'Different training recipe');norm=c['normalization'];check(norm['contract_sha256']==serving.NORM_SHA and rec['source_training_state_sha256']==ck['source_training_state_sha256'] and c['validation_target_rows']==62758 and c['training_plays']==12544,'Wrong data or state')
    for name in ('nfl_release_clock','nfl_motion_goal','nfl_champion','nfl_champion_context','nfl_exploration_common'):
        rel='src/'+name+'.py';check(c['training_identity']['source_sha256'][rel]==sha(ROOT/rel),'Changed source: '+rel)
    net=ReleaseClockModel(hidden_dim=ck['hidden_dim'],clock='release').eval();net.load_state_dict(ck['state_dict']);return net,norm,rec


def fetch(run,seed):
    start=read(HERE/'verified_start.json')['start'];ops=Path(start['ops']);release=ops.parents[2];job=f'clock_release_seed{seed}';dest=release.parent.parent/'reviews'/('clock_candidate_'+job+'_'+start['commit'][:12]);exp=dest/'final.pt';cmd=[str(release/'.venv-neural/bin/python'),str(release/'scripts/export_discovery_final.py'),'--run',str(ops/'full/runs'/job),'--output',str(exp),'--expected-passes','120'];ssh=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8','t_a800'];program='''import json,os,sys,subprocess
from pathlib import Path
cmd=json.loads(sys.argv[1]);p=Path(cmd[cmd.index('--run')+1]);s=json.loads((p/'status.json').read_bytes());assert s['state']=='complete' and s['pass']==120 and (p/'result.json').is_file();f=Path(cmd[cmd.index('--output')+1]);f.parent.mkdir(exist_ok=False);r=subprocess.run(cmd,env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'},capture_output=True,text=True,check=True);print(r.stdout)''';local=run/f'seed{seed}';check(not local.exists(),'Export destination exists');resp=subprocess.run(ssh+[shlex.join([cmd[0],'-',json.dumps(cmd)])],input=program,capture_output=True,text=True);check(resp.returncode==0,'Remote export failed: '+resp.stderr[-1500:]);rec=json.loads(resp.stdout);local.mkdir(parents=True,exist_ok=False);dump(local/'export.json',dict(**rec,command=cmd));
    with (local/'final.pt').open('xb') as f:subprocess.run(ssh+[shlex.join(['cat',str(exp)])],stdout=f,timeout=160,check=True)
    model(run,seed);print('Verified export',seed,rec['rmse_yards'],flush=True)


@torch.inference_mode()
def worker(run,w,k):
    nets=[model(run,i) for i in (0,1)];norm=nets[0][1];check(norm==nets[1][1] and nets[0][2]['sha256']!=nets[1][2]['sha256'],'Mismatched scales or duplicate weights');mu,sd=[np.array([norm[z][c] for c in ('dx','dy')]) for z in ('target_mean','target_std')];cm=torch.tensor(mu,dtype=torch.float32);cs=torch.tensor(sd,dtype=torch.float32);src=ROOT/f'data/raw/train/input_2023_w{w}.csv';check(sha(src)==RAW[w],'Wrong raw inputs');dest=run/f'w{w}_{k}';dest.mkdir(exist_ok=False);code=sha(Path(__file__));abi=seal([src,dest,Path(sys.base_prefix),ROOT/'.venv-neural',Path('/usr/lib'),Path('/usr/share/zoneinfo'),Path('/sys/devices/system/cpu'),Path('/proc/cpuinfo')]);check(abi>0,'Missing read isolation');rng=np.random.default_rng(788+w+k);parts=[]
    for p in (ROOT/f'data/raw/train/output_2023_w{w}.csv',ROOT/'runtime/objective_transport/forecasts.parquet'):
        try:p.read_bytes()
        except PermissionError:continue
        raise ValueError('Unexpected access to labels or reference points')
    for j,((g,p),obs) in enumerate(pd.read_csv(src,usecols=serving.HISTORY).groupby(KEY[:2],sort=True)):
        if j%2!=k:continue
        req,obs=request(g,p,obs,rng);play=serving.parse_play(req,obs);b=serving.encode(play,norm);b.update(forecast_shift=torch.tensor([0]),target_mean=cm,target_std=cs)
        for seed,(net,_,_) in enumerate(nets):
            m=net(b)['mean'][0,:play.targets,:play.horizon].double().numpy();xy=(play.release[:play.targets,None]+(-1 if play.left else 1)*(m*sd+mu)).reshape(-1,2)[play.take];check(np.isfinite(xy).all() and xy.shape==(len(req),2),'Bad raw forecast');req[[f'seed{seed}_x',f'seed{seed}_y']]=xy
        parts.append(req.assign(week=w))
    f=pd.concat(parts).sort_values(KEY,ignore_index=True);p=dest/'points.parquet';f.to_parquet(p,index=False);dump(dest/'seal.json',dict(week=w,part=k,plays=len(parts),rows=len(f),guard=abi,source=code,raw=RAW[w],weights=[a[2]['sha256'] for a in nets],table=sha(p)))


def score(run):
    weights=[read(run/f'seed{i}/export.json') for i in (0,1)];parts=[];seals=[]
    for w in RAW:
        for k in (0,1):
            d=run/f'w{w}_{k}';r=read(d/'seal.json');p=d/'points.parquet';check((r['week'],r['part'],r['raw'],r['table'],r['source'],r['weights'])==(w,k,RAW[w],sha(p),sha(Path(__file__)),[z['sha256'] for z in weights]) and r['guard']>0,'Wrong shard');parts.append(pd.read_parquet(p));seals.append(r)
    f=pd.concat(parts).sort_values(KEY,ignore_index=True);ref=ROOT/'runtime/objective_transport/forecasts.parquet';check(sha(ref)==REF,'Wrong Gaussian comparator');original=pd.read_parquet(ref);check(f[KEY+['week']].equals(original[KEY+['week']]) and len(f)==62758 and sum(r['plays'] for r in seals)==1559,'Wrong inference roster');pts={a:metrics.xy(f,a) for a in ('seed0','seed1')};pts.update(release_pair=(pts['seed0']+pts['seed1'])/2,release_plus_gaussian=(pts['seed0']+pts['seed1']+metrics.xy(original,'gaussian'))/3,incumbent=metrics.xy(original,'direct_mean'));out=run/'result';out.mkdir(exist_ok=False);frame=f[KEY+['week']].copy()
    for a,z in pts.items():frame[[a+'_x',a+'_y']]=z
    table=out/'points.parquet';frame.to_parquet(table,index=False);dump(out/'seal.json',dict(points=sha(table),protocol=sha(HERE/'protocol.md'),weights=[r['sha256'] for r in weights],shards=seals,comparator=REF));truth,raw=metrics.read_truth(json.loads(metrics.checked_bytes(metrics.SNAPSHOT,metrics.SNAPSHOT_HASH)));check(f[KEY].equals(truth[KEY]) and f.game_id.nunique()==32 and not f.duplicated(KEY).any(),'Wrong truth keys');y=truth[['x','y']].to_numpy();e={a:np.square(v-y).sum(1) for a,v in pts.items()};stats={};games=[]
    for scope,mask in dict(all=np.ones(len(f),bool),week17=f.week==17,week18=f.week==18,late_defenders=truth.player_role.eq('Defensive Coverage')&(f.frame_id>10)).items():
        ids=f.game_id[mask];ss=pd.DataFrame(dict(game=ids.to_numpy(),rows=1,**{a:v[mask] for a,v in e.items()})).groupby('game').sum();games.append(ss.reset_index().assign(scope=scope));stats[scope]=dict(rows=int(mask.sum()),rmse={a:metrics.pooled_rmse(v[mask]) for a,v in e.items()},vs_incumbent={a:dict(**metrics.paired_game_bootstrap(e[a][mask],e['incumbent'][mask],ids,2000,0),wins=int((ss[a]<ss.incumbent).sum())) for a in ('release_pair','release_plus_gaussian')})
    check(max(abs(stats['all']['rmse']['seed'+str(i)]-weights[i]['rmse_yards']) for i in (0,1))<2e-6,'Independent raw score differs from trainer');pd.concat(games).to_csv(out/'games.csv',index=False,float_format='%.17g');dump(out/'result.json',dict(raw=raw,seal=sha(out/'seal.json'),scores=stats,weights=weights,game_sums=sha(out/'games.csv'),target=.45,primary_target=stats['all']['rmse']['release_pair']<=.45,secondary_target=stats['all']['rmse']['release_plus_gaussian']<=.45,matched_control_included=False));print(json.dumps(stats['all'],indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('stage',choices=('fetch','run','worker','score'));ap.add_argument('root',type=Path);ap.add_argument('--week',type=int,choices=(17,18));ap.add_argument('--part',type=int,choices=(0,1));a=ap.parse_args();check(os.getenv('CUDA_VISIBLE_DEVICES')=='','CPU only');torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if a.stage=='fetch':
        with ThreadPoolExecutor(max_workers=2) as ex:list(ex.map(lambda i:fetch(a.root,i),[0,1]))
    elif a.stage=='worker':worker(a.root,a.week,a.part)
    elif a.stage=='score':score(a.root)
    else:
        def shard(z):
            w,k=z
            with (a.root/f'w{w}_{k}.log').open('x') as f:subprocess.run([sys.executable,'-Bu',str(Path(__file__)), 'worker',str(a.root),'--week',str(w),'--part',str(k)],stdout=f,stderr=subprocess.STDOUT,check=True)
        with ThreadPoolExecutor(max_workers=4) as ex:list(ex.map(shard,[(w,k) for w in RAW for k in (0,1)]))
        score(a.root)
