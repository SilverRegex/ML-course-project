"""Independently read raw training labels, project along each track, and repool games."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]; KEY=['game_id','play_id','nfl_id','frame_id']


def verify(run):
    out=run/'fixed_final';result=json.loads((out/'result.json').read_bytes());sets=[];truth=[]
    folds=json.loads((ROOT/'research/crossfit_champion/game_folds.json').read_bytes())['folds'];assign={g:r['fold'] for r in folds for g in r['held_out_games']}
    roster=pd.DataFrame(json.loads((ROOT/'data/cache/leading_reference/split.json').read_bytes())['training']).astype({'game_id':'int64','play_id':'int64'})
    for w in range(1,17):
        p=ROOT/f'data/raw/train/output_2023_w{w:02}.csv'; expected=result['raw_target_sha256'][str(p.relative_to(ROOT))];assert hashlib.sha256(p.read_bytes()).hexdigest()==expected
        group=roster.loc[roster.week==w,KEY[:2]];truth.append(pd.read_csv(p,usecols=KEY+['x','y'],float_precision='round_trip').merge(group,on=KEY[:2],validate='many_to_one'))
        sets.append(pd.read_parquet(run/f'week_{w:02}/points.parquet'))
    f=pd.concat(sets).set_index(KEY,verify_integrity=True).sort_index();y=pd.concat(truth).set_index(KEY,verify_integrity=True).sort_index(); assert f.index.equals(y.index) and len(y)==498849
    ids=f.index.get_level_values(0).to_numpy();assert (pd.Series(ids).map(assign).to_numpy()==f.fold.to_numpy()).all(); y=y.to_numpy()
    def coords(n):return f[[n+'_x',n+'_y']].to_numpy()
    base,alt,other=map(coords,['native','marked','control']); v=alt-base; r=y-base
    terms=pd.DataFrame(dict(vv=(v*v).sum(1),vr=(v*r).sum(1)),index=f.index);s=terms.groupby(level=KEY[:3]).transform('sum');q=s.vr.div(s.vv.replace(0,1)).clip(0,1).to_numpy();pts=dict(native=base,marked_only=alt,half_marked=base+v/2,half_control=base+(other-base)/2,hindsight_only=base+q[:,None]*v)
    e=pd.DataFrame({n:((p-y)**2).sum(1) for n,p in pts.items()});reference=pd.read_csv(out/'games.csv',float_precision='round_trip');errors=[];intervals=0
    for scope,keep in dict(all=np.ones(len(f),bool),eligible=f.eligible,ineligible=~f.eligible,late_defenders=f.defender & (f.index.get_level_values('frame_id')>10),**{f'fold_{i}':f.fold==i for i in (1,2,3)}).items():
        keep=np.asarray(keep);g=e.loc[keep].assign(rows=1).groupby(ids[keep]).sum();expected=reference[reference.scope==scope].set_index('game_id').loc[g.index,g.columns];np.testing.assert_allclose(g,expected,rtol=1e-12,atol=1e-9)
        report=result['scopes'][scope];scores=np.sqrt(g[list(pts)].sum()/(2*g.rows.sum()));errors.extend(abs(scores[n]-report['rmse'][n]) for n in pts)
        ix=np.random.default_rng(0).choice(len(g),(2000,len(g)),replace=True);den=2*g.rows.to_numpy()[ix].sum(1)
        for n,b in report['comparisons'].items():
            a='half_marked';dist=lambda k:np.sqrt(g[k].to_numpy()[ix].sum(1)/den);bounds=np.percentile(dist(n)-dist(a),[2.5,97.5]);errors.extend(abs(bounds-[b['ci95_low_yards'],b['ci95_high_yards']]));assert int((g[a]<g[n]).sum())==b['wins'];intervals+=1
    assert max(errors)<1e-11
    print(json.dumps(dict(raw_keys=len(y),games=len(assign),paired_intervals=intervals,max_difference_yards=float(max(errors)),result_sha256=hashlib.sha256((out/'result.json').read_bytes()).hexdigest()),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);verify(p.parse_args().run)
