"""Compare the sealed release-only energy forecasts with the matched champion and a fixed RMSE target."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
KEYS = ['game_id', 'play_id', 'nfl_id', 'frame_id']
SOURCES = {
    'research/role_corridor_energy/means.parquet': '30f8507cfcdc3ac2294c6a6881787efab5704d298e99d43146237f9f7adfe41b',
    'research/role_corridor/forecasts.parquet': 'bd82a23d764fbefe7cc958518309128a4af44d2d381fea4412ba27f37c0ac1d0',
    'data/raw/train/output_2023_w17.csv': '7c9e00893a65633f31ea889433da1f0049505ec0aaf1b82d1e3f2351e37fa983',
    'data/raw/train/output_2023_w18.csv': 'f41227db6b7499044619acbc49d4018f81f2fdd3bb26d2f5216f226f84c3825d',
}
TARGET = .45


def compare():
    files = [ROOT/name for name in SOURCES]
    for path, expected in zip(files, SOURCES.values(), strict=True):
        with path.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
                raise ValueError(f'Changed input: {path.name}')
    x, base = (pd.read_parquet(p).set_index(KEYS, verify_integrity=True).sort_index() for p in files[:2])
    y = pd.concat([pd.read_csv(p).assign(week=w) for w,p in zip((17,18),files[2:],strict=True)]).set_index(KEYS,verify_integrity=True).sort_index()
    for frame in (x,base):
        pd.testing.assert_frame_equal(frame[['week']],y[['week']],check_exact=True)
    pd.testing.assert_frame_equal(base[['horizon','player_role']],x[['horizon','player_role']],check_exact=True)
    if len(x)!=62758 or len(set(x.index.get_level_values('game_id')))!=32 or x.index.droplevel(['nfl_id','frame_id']).nunique()!=1559:
        raise ValueError('Unexpected raw development population')
    truth=y[['x','y']].to_numpy()
    candidate=((x[['player_energy_x','player_energy_y']].to_numpy()-truth)**2).sum(axis=1)
    champion=((base[['original_champion_x','original_champion_y']].to_numpy()-truth)**2).sum(axis=1)
    if not np.isfinite(candidate+champion).all(): raise ValueError('Nonfinite coordinate error')
    n=2*len(x); total=candidate.sum(); budget=total-n*TARGET**2
    role=x.player_role; late=x.index.get_level_values('frame_id')>10
    receiver=role.eq('Targeted Receiver'); defender=role.eq('Defensive Coverage')
    if not (defender|receiver).all() or budget<=0: raise ValueError('Unexpected role or target budget')
    bins={'all':np.ones(len(x),bool),'receivers':receiver,'defenders':defender,'early_defenders':defender&~late,'late_defenders':defender&late,
          'week17':x.week==17,'week18':x.week==18}
    groups={}
    for label,mask in bins.items():
        count=int(mask.sum()); err=float(candidate[mask].sum()); left=err-budget
        groups[label]={'rows':count,'candidate_rmse':float(np.sqrt(err/(2*count))), 'champion_rmse':float(np.sqrt(champion[mask].mean()/2)),
                       'fraction_of_candidate_sse':float(err/total),'fraction_of_slice_sse_needed':float(budget/err),
                       'required_slice_rmse_if_only_this_slice_changes':float(np.sqrt(left/(2*count))) if left>=0 else None,
                       'pooled_floor_if_slice_perfect':float(np.sqrt(max(0,total-err)/n))}
    games=pd.DataFrame({'coordinates':2,'candidate_sse':candidate,'champion_sse':champion},index=x.index).groupby(level='game_id').sum()
    q=np.random.default_rng(0).integers(0,len(games),size=(2000,len(games))); denom=games.coordinates.to_numpy()[q].sum(1)
    def draws(name): return np.sqrt(games[name+'_sse'].to_numpy()[q].sum(1)/denom)
    delta=groups['all']['champion_rmse']-groups['all']['candidate_rmse']
    full=dict(target_yards=TARGET,rows=len(x),games=len(games),coordinate_sse_reduction_needed=float(budget),
              fraction_total_sse_needed=float(budget/total),slices=groups,source_sha256=SOURCES,
              candidate_vs_champion={'gain_yards':delta,'paired_game_ci95_yards':np.quantile(draws('champion')-draws('candidate'),[.025,.975]).tolist(),
                                     'wins':int((games.candidate_sse<games.champion_sse).sum()),'draws':len(q),'seed':0})
    return full,games


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output',type=Path);args=parser.parse_args()
    result,games=compare();args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');games.to_csv(args.output/'games.csv')
    print(json.dumps({k:result[k] for k in ('fraction_total_sse_needed','candidate_vs_champion','slices')},indent=2))
