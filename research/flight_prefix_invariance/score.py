"""Check complete held-game coverage and score only after all observation-only shards seal."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT))
from research.flight_prefix_invariance.predict import TEACHERS, KEY, PROTOCOL, rd, read, sha, check, dump
from research.defender_mark_reference.predict import MERGE, PLAN
from research.energy_seed_mean import evaluate as metric


def score(run):
    roster,hashes=rd.roster('training');tables=[];seals=[]
    for w,g in roster.groupby('week'):
        d=run/f'week_{w:02}';receipt=read(d/'seal.json');path=d/'points.parquet'
        check((receipt['source'],receipt['protocol'],receipt['points'],receipt['input'],receipt['week'],receipt['plays'])==(sha(HERE/'predict.py'),PROTOCOL,sha(path),hashes[f'data/raw/train/input_2023_w{w:02}.csv'],w,len(g)) and receipt['landlock']>0,'Wrong sealed source or sample')
        t=pd.read_parquet(path);check(len(t)==receipt['rows'] and t.week.eq(w).all(),'Incomplete shard');tables.append(t);seals.append(receipt)
    f=pd.concat(tables).sort_values(KEY,ignore_index=True);truth=pd.concat([rd.raw_table('output',w,g,hashes).assign(week=w) for w,g in roster.groupby('week')]).sort_values(KEY,ignore_index=True)
    tp=TEACHERS/'merged/teacher.parquet';check(sha(tp)==read(MERGE)['teacher_sha256'],'Wrong baseline');teacher=pd.read_parquet(tp).sort_values(KEY,ignore_index=True)
    check(f[KEY+['fold','week']].equals(teacher[KEY+['fold','week']]) and f[KEY+['week']].equals(truth[KEY+['week']]) and (len(f),f.game_id.nunique(),f.groupby(KEY[:2]).ngroups)==(498849,240,12544) and not f.duplicated(KEY).any(),'Raw cohort mismatch')
    y=truth[['x','y']].to_numpy();pts={a:metric.xy(f,a) for a in ('native','flight','deadline')};ok=f.eligible.to_numpy();check((~ok|f.defender.to_numpy()).all() and all(np.array_equal(v[~ok],pts['native'][~ok]) for v in pts.values()),'Ineligible coordinates changed');old=teacher[['pred_x','pred_y']].to_numpy();parity=float(np.abs(old-pts['native']).max());score_delta=float(abs(np.sqrt(np.mean((old-y)**2))-np.sqrt(np.mean((pts['native']-y)**2))));check(parity<.0002 and score_delta<.000002,'Baseline disagreement')
    for a in ('flight','deadline'):pts['half_'+a]=(pts[a]+pts['native'])/2
    errors={a:np.square(v-y).sum(1) for a,v in pts.items()};results={};frames=[];masks=dict(all=np.ones(len(f),bool),eligible_defenders=ok,late_defenders=f.defender & f.frame_id.gt(10),terminal_defenders=f.defender & f.frame_id.eq(f.horizon),**{f'fold_{n}':f.fold.eq(n) for n in (1,2,3)})
    for scope,mask in masks.items():
        gids=f.game_id[mask];ss=pd.DataFrame(dict(game_id=gids.to_numpy(),rows=1,**{a:v[mask] for a,v in errors.items()})).groupby('game_id').sum();frames.append(ss.reset_index().assign(scope=scope));pairs={a:dict(**metric.paired_game_bootstrap(errors['half_flight'][mask],errors[a][mask],gids,2000,0),wins=int((ss.half_flight<ss[a]).sum())) for a in ('native','half_deadline')};results[scope]=dict(rows=int(mask.sum()),games=len(ss),rmse={a:metric.pooled_rmse(v[mask]) for a,v in errors.items()},gain_over=pairs)
    allr=results['all']['gain_over'];advance=allr['native']['improvement_yards']>=.003 and all(results[f'fold_{i}']['gain_over']['native']['improvement_yards']>0 for i in (1,2,3)) and allr['half_deadline']['improvement_yards']>0
    dest=run/'fixed_final';dest.mkdir(exist_ok=False);p=dest/'games.csv';pd.concat(frames).to_csv(p,index=False,float_format='%.17g');dump(dest/'result.json',dict(scores=results,seals=seals,eligible_plays=f.loc[ok,KEY[:2]].drop_duplicates().shape[0],eligible_rows=int(ok.sum()),total_model_views=sum(r['views'] for r in seals),scorer=sha(Path(__file__)),game_totals=sha(p),source_folds=sha(PLAN),native_coordinate_max_difference=parity,native_rmse_difference=score_delta,advance_to_development=bool(advance),development_examined=False));print(results['all'],advance)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);score(p.parse_args().run)
