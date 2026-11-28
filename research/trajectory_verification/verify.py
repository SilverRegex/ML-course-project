"""Recompute development scores and intervals from sealed forecasts and raw CSVs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
KEY = ['game_id','play_id','nfl_id','frame_id']
SCENE = 'scene_relative_risk'
GOAL = 'motion_goal_factorization'
PEER = 'defender_peer_distillation'
CLOCK = 'release_clock_alignment'
FAMILIES = {SCENE: ('scene', ('ordinary','split')), GOAL: ('goal', ('direct','residual')), CLOCK: ('clock', ('origin','release'))}

def sha(path):
    with path.open('rb') as stream: return hashlib.file_digest(stream,'sha256').hexdigest()

def read(path): return json.loads(path.read_bytes())
def check(ok,msg):
    if not ok: raise ValueError(msg)
def xy(frame,name): return frame[[name+'_x',name+'_y']].to_numpy(np.float64)


def predictions(study):
    base=ROOT/'runtime'/study
    if study in FAMILIES:
        run=base/'monitor/final'; out=run/'comparison'; hashes=read(run/'hashes.json'); receipt=read(out/'seal.json'); status=read(base/'monitor/status.json')
        check(status['stage']=='complete' and status['files']==hashes and all(sha(run/k)==v for k,v in hashes.items()),'Incomplete or changed remote artifacts')
        check(receipt['acceptance']==sha(run/'full_acceptance.json') and receipt['forecasts']==sha(out/'forecasts.parquet'),'Prediction seal mismatch')
        frame=pd.read_parquet(out/'forecasts.parquet'); r=read(out/'result.json'); ev=read(run/'full_acceptance.json'); start=read(ROOT/'research'/study/'verified_start.json')['start'];prefix,groups=FAMILIES[study]
        gp=ROOT/'runtime/discovery_final_bound/replays/champion_gaussian/final_predictions.parquet'; check(sha(gp)==receipt['gaussian'],'Wrong Gaussian reference');g=pd.read_parquet(gp).sort_values(KEY,ignore_index=True);check(frame[KEY].equals(g[KEY]),'Reference keys differ'); g=xy(g,'pred')
        for group in groups:
            seeds=[]
            for s in (0,1):
                n=f'{prefix}_{group}_seed{s}'; e=ev[n]['evaluation'];check((e['training_commit'],e['epoch'],e['model_kind'],e['selection'],e['raw_target_rows'],e['validation_plays'],e['training_backend'],e['preflight'],e['seed'])==(start['commit'],120,'ema','fixed_final_pass',62758,1559,'cuda',False,s),'Wrong trained model identity'); seeds.append(xy(frame,n))
            check(np.array_equal((seeds[0]+seeds[1])/2,xy(frame,group+'_pair')) and np.array_equal((seeds[0]+seeds[1]+g)/3,xy(frame,group+'_plus_gaussian')),'Ensemble coordinates differ')
        result=r['scores']
    else:
        run=base/'fixed'; out=run/'scored'; r=read(out/'result.json'); receipt=read(run/'seal.json'); fit=read(run/'fit.json');frame=pd.read_parquet(run/'members.parquet');check(sha(run/'fit.json')==receipt['fit'] and sha(run/'members.parquet')==receipt['points'] and receipt==r['seal'],'Student seal mismatch');inc=ROOT/'runtime/objective_transport/forecasts.parquet';check(sha(inc)==r['archive'],'Changed parent points');fixed=pd.read_parquet(inc);check(frame[KEY].equals(fixed[KEY]),'Parent roster differs')
        for a in ('requested','unrequested'):
            check(sha(run/(a+'.pt'))==fit['arms'][a]['weights'] and fit['arms'][a]['epochs']==[dict(real=498849,pseudo=289379,steps=196)]*2,'Changed student fit or exposure')
        for a in ('original','requested','unrequested'):frame[['pair_'+a+'_x','pair_'+a+'_y']]=(xy(frame,a)+xy(fixed,'integrated'))/2
        result=r['scopes']
    check(sha(out/'games.csv')==r['games'],'Game table changed');return frame,result,pd.read_csv(out/'games.csv'),sha(out/'result.json')


def verify(study):
    table,scores,games,digest=predictions(study);raw=[]; manifest={v['path']:v['sha256'] for v in read(ROOT/'data/source_manifest.json')['verified_files']}
    for week in (17,18):
        def csv(k,cols):
            p=f'data/raw/train/{k}_2023_w{week}.csv';check(sha(ROOT/p)==manifest[p],'Wrong raw tracking file');return pd.read_csv(ROOT/p,usecols=cols,float_precision='round_trip')
        labels=csv('output',KEY+['x','y']); roles=csv('input',KEY[:3]+['player_to_predict','player_role']);roles=roles.loc[roles.player_to_predict,KEY[:3]+['player_role']].drop_duplicates();raw.append(labels.merge(roles,on=KEY[:3],how='left',validate='many_to_one').assign(week=week))
    truth=pd.concat(raw).set_index(KEY,verify_integrity=True).sort_index();table=table.set_index(KEY,verify_integrity=True).sort_index();check(table.index.equals(truth.index) and np.array_equal(table.week,truth.week) and truth.player_role.notna().all(),'Wrong coverage'); gids=truth.index.get_level_values('game_id').to_numpy();y=truth[['x','y']].to_numpy();check((len(y),len(set(gids)),len(truth.index.droplevel(['nfl_id','frame_id']).unique()))==(62758,32,1559),'Wrong evaluation cohort');
    if 'player_role' in table:check(np.array_equal(table.player_role,truth.player_role),'Incorrect role stratification')
    masks=dict(all=np.ones(len(y),bool),week17=truth.week==17,week18=truth.week==18,receivers=truth.player_role=='Targeted Receiver',late_defenders=(truth.player_role=='Defensive Coverage')&(truth.index.get_level_values('frame_id')>10));errs=[];max_game=0.;nci=0
    for scope,r in scores.items():
        mask=np.asarray(masks[scope]); ids,inv,counts=np.unique(gids[mask],return_inverse=True,return_counts=True); check(int(mask.sum())==r['rows'],'Wrong subset count'); sse={}; gs=games[games.scope==scope].set_index('game_id').loc[ids];check(np.array_equal(gs.rows,counts),'Bad game counts')
        for n,expected in r['rmse'].items():
            delta=xy(table,n)[mask]-y[mask];sq=(delta*delta).sum(axis=1);sse[n]=np.array([sq[inv==j].sum() for j in range(len(ids))]);errs.append(abs(expected-np.sqrt(sq.sum()/(2*mask.sum()))));max_game=max(max_game,float(abs(gs[n]-sse[n]).max()))
        draws=np.random.default_rng(0).choice(len(ids),size=(2000,len(ids)),replace=True);den=2*counts[draws].sum(1)
        for pair,s in r['pairs'].items():
            a,b=pair.split('_vs_');d=np.sqrt(sse[b][draws].sum(1)/den)-np.sqrt(sse[a][draws].sum(1)/den);ends=np.quantile(d,[.025,.975]);errs.extend(abs(ends-[s['ci95_low_yards'],s['ci95_high_yards']]));errs.append(abs(s['improvement_yards']-(r['rmse'][b]-r['rmse'][a])));check((sse[a]<sse[b]).sum()==s.get('wins',s.get('games_won')),'Game win discrepancy');nci+=1
    check(max(errs)<1e-11 and max_game<1e-8,'Score or interval differs');return dict(study=study,result_sha256=digest,keys=62758,plays=1559,games=32,paired_intervals=nci,max_score_difference_yards=float(max(errs)),max_game_sse_difference_yards2=max_game)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('study',choices=(*FAMILIES,PEER));args=ap.parse_args();print(json.dumps(verify(args.study),indent=2))
