"""Test the frozen receiver-reference rule against all game-excluded training targets."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/'src'),str(ROOT/'scripts')]
from research.defender_mark_reference.predict import PLAN, MERGE, TEACHERS, PROTOCOL, KEY, rd, sha, read, dump, check
from research.energy_seed_mean.evaluate import xy, paired_game_bootstrap, pooled_rmse


def score(run):
    parts, seals = [], []
    roster, hashes = rd.roster('training')
    for week in range(1,17):
        folder = run/f'week_{week:02}'; s = read(folder/'seal.json'); path = folder/'points.parquet'
        check((s['week'],s['source'],s['protocol'],s['points'],s['observations']) == (week,sha(HERE/'predict.py'),PROTOCOL,sha(path),hashes[f'data/raw/train/input_2023_w{week:02}.csv']) and s['landlock']>0, 'Wrong release shard')
        f = pd.read_parquet(path); check(len(f) == s['rows'] and f.week.eq(week).all(), 'Incorrect release table')
        parts.append(f); seals.append(s)
    f = pd.concat(parts,ignore_index=True).sort_values(KEY,ignore_index=True)
    check((len(f),f.game_id.nunique(),f[KEY[:2]].drop_duplicates().shape[0]) == (498849,240,12544) and not f.duplicated(KEY).any(),'Wrong complete training cohort')
    ydf = pd.concat([rd.raw_table('output',w,g,hashes).assign(week=w) for w,g in roster.groupby('week')]).sort_values(KEY,ignore_index=True)
    teacher = TEACHERS/'merged/teacher.parquet'; check(sha(teacher) == read(MERGE)['teacher_sha256'],'Wrong archived teacher')
    old = pd.read_parquet(teacher).sort_values(KEY,ignore_index=True); check(f[KEY+['fold','week']].equals(old[KEY+['fold','week']]) and f[KEY+['week']].equals(ydf[KEY+['week']]),'Missing or extra raw label or wrong fold')
    truth = ydf[['x','y']].to_numpy(); base=xy(f,'native'); marked=xy(f,'marked'); control=xy(f,'control'); orig=old[['pred_x','pred_y']].to_numpy()
    delta_max=float(np.abs(base-orig).max()); delta_score=float(abs(np.sqrt(np.mean((base-truth)**2))-np.sqrt(np.mean((orig-truth)**2))))
    check(delta_max<=.0002 and delta_score<=.000002, f'Native replay differs: max {delta_max}, score {delta_score}')
    ok=f.eligible.to_numpy();check((~ok|f.defender.to_numpy()).all() and np.array_equal(base[~ok],marked[~ok]) and np.array_equal(base[~ok],control[~ok]),'Ineligible forecast changed')
    groups=f.groupby(KEY[:3],sort=False).ngroup().to_numpy();d=marked-base;t=truth-base
    numer=np.bincount(groups, weights=np.einsum('ij,ij->i',d,t));den=np.bincount(groups,weights=np.einsum('ij,ij->i',d,d));omega=np.clip(np.divide(numer,den,out=np.zeros_like(numer),where=den>0),0,1)
    pts={'native':base,'half_marked':.5*(base+marked),'half_control':.5*(base+control),'marked_only':marked,'hindsight_only':base+omega[groups,None]*d}
    errs={k:np.square(v-truth).sum(1) for k,v in pts.items()}; check(errs['hindsight_only'].sum()<=errs['half_marked'].sum()+1e-8,'Oracle lost to feasible midpoint')
    subsets=dict(all=np.ones(len(f),bool),eligible=ok,ineligible=~ok,late_defenders=f.defender & (f.frame_id>10),**{f'fold_{i}':f.fold==i for i in (1,2,3)})
    tables=[]; reports={}
    for name, mask in subsets.items():
        ids=f.game_id[mask].to_numpy(); sums=pd.DataFrame(dict(game_id=ids,rows=1,**{k:e[mask] for k,e in errs.items()})).groupby('game_id').sum();tables.append(sums.reset_index().assign(scope=name))
        pairs={b:dict(**paired_game_bootstrap(errs['half_marked'][mask],errs[b][mask],ids,2000,0),wins=int((sums.half_marked<sums[b]).sum())) for b in ('native','half_control')}
        reports[name]=dict(rows=int(np.sum(mask)),games=len(sums),rmse={k:pooled_rmse(e[mask]) for k,e in errs.items()},comparisons=pairs)
    pooled=reports['all']; advance=(pooled['comparisons']['native']['improvement_yards']>=.003 and all(reports[f'fold_{i}']['comparisons']['native']['improvement_yards']>0 for i in (1,2,3)) and pooled['comparisons']['half_control']['improvement_yards']>0)
    out=run/'fixed_final';out.mkdir(exist_ok=False);games=out/'games.csv';pd.concat(tables).to_csv(games,index=False,float_format='%.17g')
    result=dict(protocol=PROTOCOL, implementation=sha(HERE/'predict.py'),scorer=sha(Path(__file__)),folds=sha(PLAN),source=sha(MERGE),teacher=sha(teacher),seals=seals,raw_target_sha256={k:v for k,v in hashes.items() if '/output_' in k and int(k.split('_w')[1][:2])<=16},games_sha256=sha(games),native_max_delta=delta_max,native_rmse_delta=delta_score,eligible_tracks=int(f.loc[ok,KEY[:3]].drop_duplicates().shape[0]),tested_views=sum(s['views'] for s in seals),scopes=reports,advance_to_development=bool(advance),development_evaluated=False)
    dump(out/'result.json', result); print('Full training-game screen:',pooled,'Advance:',bool(advance),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('run',type=Path);score(parser.parse_args().run)
