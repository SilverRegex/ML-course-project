"""Fit two small movement corrections without training on any evaluated game."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import io
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from research.crossfit_champion import folds
from research.route_encounters.geometry import encounter_basis
from analyze_leading import paired_game_bootstrap, pooled_rmse

PROTO = 'a10c8f0ea63e666c0a85c0f48289cf6bf8150355b71fe567dd89b189b15b8448'
PLAN = ROOT / 'research/crossfit_champion/game_folds.json'
MERGE = ROOT / 'research/crossfit_champion/production_merge.json'
TEACHER = ROOT / 'runtime/crossfit_full_cpu/fb16361988e0af7ea97ee9762605780b62ce3df5/merged/teacher.parquet'
KEY = folds.KEYS
TRACK = KEY[:3]
ARMS = ('static', 'moving')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def week_basis(week, teachers, checksum):
    require(week in range(1,17), 'Weeks 1–16 only')
    data = (folds.RAW / f'input_2023_w{week:02}.csv').read_bytes()
    require(hashlib.sha256(data).hexdigest() == checksum, 'Changed tracking observations')
    columns = KEY + ['x','y','player_to_predict','num_frames_output','player_role']
    obs = pd.read_csv(io.BytesIO(data),usecols=columns,float_precision='round_trip').sort_values(KEY,ignore_index=True)
    groups = obs.groupby(KEY[:2],sort=False).indices
    nrows = len(teachers); design = np.zeros((2,nrows,2,8),np.float64)
    counts = np.zeros((2,2),int); is_def = np.zeros(nrows,bool); used = np.zeros(nrows,bool)
    forecasts = teachers[['pred_x','pred_y']].to_numpy(); targets = teachers.nfl_id.to_numpy(); frames = teachers.frame_id.to_numpy()
    for play,rows in teachers.groupby(KEY[:2],sort=False).indices.items():
        g=obs.iloc[groups[play]];ids=g.nfl_id.to_numpy();players=np.unique(ids);p=len(players);t=len(g)//p
        require(t>=2 and len(g)==p*t and np.array_equal(ids,np.repeat(players,t)), 'Irregular player roster')
        time=g.frame_id.to_numpy().reshape(p,t);role=g.player_role.to_numpy().reshape(p,t);flags=g.player_to_predict.to_numpy().reshape(p,t)
        require((time==time[0]).all() and (np.diff(time[0])==1).all() and (role==role[:,:1]).all() and (flags==flags[:,:1]).all() and g.num_frames_output.nunique()==1,'Inconsistent release clock or role')
        role=role[:,0];want=flags[:,0];h=int(g.num_frames_output.iat[0]);xy=g[['x','y']].to_numpy().reshape(p,t,2);pos=xy[:,-1];width=min(3,t-1);vel=(pos-xy[:,-1-width])/(.1*width)
        require(np.isin(role[want],['Defensive Coverage','Targeted Receiver']).all() and np.array_equal(targets[rows],np.repeat(players[want],h)) and np.array_equal(frames[rows],np.tile(np.arange(1,h+1),sum(want))) and np.isfinite(xy).all(),'Observed requests and forecast keys disagree')
        for s,trackrows in zip(np.flatnonzero(want),rows.reshape(-1,h),strict=True):
            used[trackrows]=True
            if role[s]!='Defensive Coverage':continue
            is_def[trackrows]=True; peers=np.isin(role,['Defensive Coverage','Other Route Runner']);peers[s]=False
            path=np.vstack((pos[s],forecasts[trackrows]));side=role[peers]=='Defensive Coverage'
            for arm,speed in enumerate((np.zeros_like(vel[peers]),vel[peers])):
                block,nn=encounter_basis(path,pos[peers],speed,side);counts[arm]+=nn;design[arm,trackrows]=block
    require(used.all(),'Omitted requested row');return week,is_def,design,counts


def run(out,workers):
    require(os.getenv('CUDA_VISIBLE_DEVICES')=='' and 1<=workers<=12 and folds.file_hash(HERE/'protocol.md')==PROTO,'Wrong device, worker count or protocol')
    out.mkdir(parents=True,exist_ok=False)
    manifest,roster=folds.inputs(); rec=json.loads(MERGE.read_bytes());plan=json.loads(PLAN.read_bytes());sha=folds.file_hash
    require(sha(MERGE)=='a9f686406eafc74c283803480114ba61e6ed07cec9746d14690dcf6d5a98428d' and sha(PLAN)=='a93ea6e07364c84bf9467e1031dcbca3880ec9779c293275068c5e4968d603d2' and sha(TEACHER)==rec['teacher_sha256'],'Unknown fit/hold assignments or teacher')
    f=pd.read_parquet(TEACHER).sort_values(KEY,ignore_index=True); checkn=len(f)
    require(checkn==498849 and f.game_id.nunique()==240 and f[KEY[:2]].drop_duplicates().shape[0]==12544 and not f.duplicated(KEY).any(),'Wrong training population')
    inputs={Path(r['path']).name:r['sha256'] for r in manifest['dataset_files']};gids=f.game_id.to_numpy();defense=np.zeros(checkn,bool);design=np.empty((2,checkn,2,8),np.float64);npeers=np.zeros((2,2),int)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(week_basis,w,f.iloc[ix].reset_index(drop=True),inputs[f'input_2023_w{w:02}.csv']):ix for w,ix in f.groupby('week').indices.items()}
        for future in as_completed(futures):
            wk,dd,block,nn=future.result();ix=futures[future];defense[ix]=dd;design[:,ix]=block;npeers+=nn;print('Built release-only bases, week',wk,'rows',len(ix),flush=True)
    truth=folds.raw_rows(roster,manifest,folds.RAW,coordinates=True);require(truth[KEY+['week']].equals(f[KEY+['week']]),'Missing raw target keys')
    y=truth[['x','y']].to_numpy();base=f[['pred_x','pred_y']].to_numpy();residual=y-base;points={arm:base.copy() for arm in ARMS};points['teacher']=base;seen=np.zeros(checkn,int);part=[]
    for parent in plan['folds']:
        n=parent['fold'];games=np.asarray(sorted(parent['held_out_games'])); require(len(games)==80 and not(set(games)&set(parent['training_games'])) and np.array_equal(np.isin(gids,games),f.fold.eq(n).to_numpy()),'Invalid backbone fold')
        for held in np.random.default_rng(8200+n).permutation(games).reshape(4,20):
            fitgames=np.setdiff1d(games,held);fit=np.isin(gids,fitgames)&defense;test=np.isin(gids,held);seen[test]+=1;pars={}
            for j,arm in enumerate(ARMS):
                a=design[j,fit].reshape(-1,8);sc=np.maximum((a*a).mean(0)**.5,.001);x=a/sc;target=residual[fit].ravel();coef=np.linalg.solve(x.T@x+(.03*len(x))*np.eye(8),x.T@target)/sc
                points[arm][test]+=design[j,test]@coef;pars[arm]=dict(scale=sc.tolist(),raw_coefficients=coef.tolist())
            part.append(dict(teacher=n,fit_games=fitgames.tolist(),held_games=sorted(held.tolist()),fit_defender_rows=int(fit.sum()),parameters=pars))
    require((seen==1).all() and all(np.isfinite(v).all() and np.array_equal(v[~defense],base[~defense]) for v in points.values()),'Missing or altered fallback')
    active=np.any(design[1]!=0,axis=(1,2));errors={k:np.square(v-y).sum(1) for k,v in points.items()}; masks=dict(all=np.ones(checkn,bool),late_defenders=defense&(f.frame_id.to_numpy()>10),receivers=~defense,moving_support=active,**{f'teacher_{n}':f.fold.eq(n).to_numpy() for n in (1,2,3)})
    scores={};tables=[]
    for name,m in masks.items():
        gs=pd.DataFrame(dict(game_id=gids[m],rows=1,**{k:v[m] for k,v in errors.items()})).groupby('game_id').sum();tables.append(gs.reset_index().assign(scope=name))
        scores[name]=dict(rows=int(m.sum()),games=len(gs),rmse={k:pooled_rmse(v[m]) for k,v in errors.items()},pairs={b:dict(**paired_game_bootstrap(errors['moving'][m],errors[b][m],gids[m],2000,0),wins=int((gs.moving<gs[b]).sum())) for b in ('static','teacher')})
    require(masks['late_defenders'].sum()==93563 and all(abs(scores[f"teacher_{r['fold']}"]['rmse']['teacher']-r['raw_rmse_yards'])<1e-12 for r in rec['fold_receipts']),'Teacher scores or late population differ')
    f=f[KEY+['fold','week']].copy();f['defender']=defense;f['moving_support']=active
    for n,v in points.items():f[[n+'_x',n+'_y']]=v
    dest=out/'forecasts.parquet';f.to_parquet(dest,index=False);gamefile=out/'games.csv';pd.concat(tables).to_csv(gamefile,index=False,float_format='%.17g');need=scores['all']['pairs'];gate=need['teacher']['improvement_yards']>=.003 and need['static']['ci95_low_yards']>0 and all(scores[f'teacher_{n}']['pairs']['teacher']['improvement_yards']>0 for n in (1,2,3))
    result=dict(protocol=PROTO,source={k:sha(HERE/k) for k in ('screen.py','geometry.py')},teacher_sha256=sha(TEACHER),raw={r['path']:r['sha256'] for r in manifest['dataset_files'] if '/train/' in r['path'] and r['path'].endswith('.csv') and int(r['path'].split('_w')[-1][:2])<=16},splits=part,scores=scores,eligible_peer_events={n:dict(alternative_runners=int(nn[0]),teammates=int(nn[1])) for n,nn in zip(ARMS,npeers,strict=True)},forecast_sha256=sha(dest),game_sha256=sha(gamefile),advance=bool(gate),temporal_development_examined=False)
    (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(scores['all']), 'advance',gate,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('out',type=Path);p.add_argument('--workers',type=int,default=8);a=p.parse_args();run(a.out,a.workers)
