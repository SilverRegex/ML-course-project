"""Pool the fixed two seeds, preserve costs, and verify original weekly coordinate keys."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT/'scripts'))
from analyze_leading import paired_game_bootstrap,pooled_rmse,squared_errors
from run_leading_experiments import digest

KEY=['game_id','play_id','nfl_id','frame_id']; G='8702a217465b87b11c6af2e21cf60dd883b328b5e1b31cb30a2a016a1b61ce61'
I='30f8507cfcdc3ac2294c6a6881787efab5704d298e99d43146237f9f7adfe41b'; RAW={17:'7c9e00893a65633f31ea889433da1f0049505ec0aaf1b82d1e3f2351e37fa983',18:'f41227db6b7499044619acbc49d4018f81f2fdd3bb26d2f5216f226f84c3825d'}

def check(ok,message):
    if not ok:raise ValueError(message)


def compare(ops):
    reports=json.loads((ops/'full_acceptance.json').read_bytes());out=ops/'comparison';out.mkdir(exist_ok=False)
    refs=ops/'references'; p=ROOT/'research/role_corridor_energy/means.parquet';check(digest(p)==I,'Changed integrated member');f=pd.read_parquet(p,columns=KEY+['week','player_role','player_energy_x','player_energy_y']).sort_values(KEY,ignore_index=True);meta=f[KEY+['week','player_role']];i=f[['player_energy_x','player_energy_y']].to_numpy(); p=refs/'gaussian.parquet';check(digest(p)==G,'Changed Gaussian reference')
    def member(path):
        m=pd.read_parquet(path,columns=KEY+['week','pred_x','pred_y']).sort_values(KEY,ignore_index=True);check(m[KEY+['week']].equals(meta[KEY+['week']]),'Different forecast roster');v=m[['pred_x','pred_y']].to_numpy();check(np.isfinite(v).all(),'Invalid coordinates');return v
    g=member(p);pts={'incumbent':(i+g)/2}; pairs=[]
    for risk in ('continuous','intermittent'):
        for s in (0,1):
            n=f'landmark_{risk}_seed{s}';p=ops/'replay/full'/n/'evaluation/final_predictions.parquet';check(digest(p)==reports[n]['evaluation']['prediction_sha256'],'Changed export '+n);pts[n]=member(p)
        m=(pts[f'landmark_{risk}_seed0']+pts[f'landmark_{risk}_seed1'])/2;pts[risk+'_pair']=m;pts[risk+'_with_integrated']=(m+i)/2
    pairs=[('intermittent_pair','continuous_pair'),('intermittent_with_integrated','continuous_with_integrated'),('intermittent_with_integrated','incumbent'),('intermittent_pair','incumbent'),*[(f'landmark_intermittent_seed{s}',f'landmark_continuous_seed{s}') for s in (0,1)]]
    table=meta.copy();
    for n,v in pts.items():table[[n+'_x',n+'_y']]=v
    path=out/'forecasts.parquet';table.to_parquet(path,index=False);(out/'seal.json').write_text(json.dumps(dict(forecasts=digest(path),acceptance=digest(ops/'full_acceptance.json'),gaussian=G,integrated=I),indent=2)+'\n')
    truth=[]
    for w,ex in RAW.items():
        path=refs/f'output_2023_w{w}.csv';check(digest(path)==ex,'Changed raw weekly targets');truth.append(pd.read_csv(path,usecols=KEY+['x','y']).assign(week=w))
    truth=pd.concat(truth).sort_values(KEY,ignore_index=True);check(len(f)==62758 and not f.duplicated(KEY).any() and f.game_id.nunique()==32 and len(f[KEY[:2]].drop_duplicates())==1559 and meta[KEY+['week']].equals(truth[KEY+['week']]),'Bad original keys'); y=truth[['x','y']].to_numpy();err={n:squared_errors(v-y) for n,v in pts.items()}
    for n,r in reports.items():check(abs(pooled_rmse(err[n])-r['rmse'])<1e-12,'CPU replay score differs')
    check(abs(pooled_rmse(err['incumbent'])-.4706903013433474)<2e-6,'Known baseline did not reproduce');all_scores={};tables=[]
    for scope,mask in dict(all=np.ones(len(y),bool),week17=f.week.eq(17),week18=f.week.eq(18),late_defenders=f.player_role.eq('Defensive Coverage')&f.frame_id.gt(10)).items():
        games=f.game_id[mask];ss=pd.DataFrame(dict(game_id=games.to_numpy(),rows=1,**{n:e[mask] for n,e in err.items()})).groupby('game_id').sum();tables.append(ss.reset_index().assign(scope=scope));all_scores[scope]=dict(rows=int(mask.sum()),rmse={n:pooled_rmse(e[mask]) for n,e in err.items()},pairs={a+'_vs_'+b:dict(**paired_game_bootstrap(err[a][mask],err[b][mask],games,2000,0),games_won=int((ss[a]<ss[b]).sum())) for a,b in pairs})
    pd.concat(tables).to_csv(out/'games.csv',index=False,float_format='%.17g');(out/'result.json').write_text(json.dumps(dict(scores=all_scores,paired_seeds=[0,1],target=.45,primary_meets_target=all_scores['all']['rmse']['intermittent_pair']<=.45,secondary_meets_target=all_scores['all']['rmse']['intermittent_with_integrated']<=.45,raw=RAW,seal=digest(out/'seal.json'),games=digest(out/'games.csv')),indent=2,allow_nan=False)+'\n')
