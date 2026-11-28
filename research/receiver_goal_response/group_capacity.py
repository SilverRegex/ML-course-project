"""Hindsight capacity of convex combinations shared across entire tracks or plays."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT))
from research.energy_seed_mean import evaluate as stats
from research.receiver_goal_response.score import constrained_reference


def closest(y, a, b, c):
    """Least squared distance to a triangle in any trajectory dimension."""
    x=(y-a).ravel(); u=(b-a).ravel(); v=(c-a).ravel()
    def segment(z,w):
        length=w@w; weight=np.clip(w@z/length,0,1) if length else 0.
        error=z-weight*w; return error@error
    best=min(segment(x,u),segment(x,v),segment(x-u,v-u))
    E=np.stack([u,v],axis=1); weights,_,rank,_=np.linalg.lstsq(E,x,rcond=None)
    if rank==2 and min(weights)>=0 and weights.sum()<=1:
        e=x-E@weights; best=min(best,e@e)
    return float(best)


def study(run):
    rec=stats.read(run/'fixed_final/result.json');parts=[]
    for s in rec['seals']:
        path=run/f"w{s['week']}_{s['part']}"/'points.parquet';stats.check(stats.sha(path)==s['points'],'Changed sealed views');parts.append(pd.read_parquet(path))
    f=pd.concat(parts).sort_values(stats.KEYS,ignore_index=True); import json
    truth,_=stats.read_truth(json.loads(stats.checked_bytes(stats.SNAPSHOT,stats.SNAPSHOT_HASH)));stats.check(f[stats.KEYS].equals(truth[stats.KEYS]),'Unmatched targets')
    y=truth[['x','y']].to_numpy(); a,b,c=[stats.xy(f,name) for name in ('native','plus','minus')];h=f.groupby(stats.KEYS[:3],sort=False).frame_id.transform('max');f['second_half']=2*f.frame_id>h
    groups={'all_plays':[np.arange(len(f))], 'play':f.groupby(stats.KEYS[:2],sort=False).indices.values(), 'player_trajectory':f.groupby(stats.KEYS[:3],sort=False).indices.values(),'player_trajectory_halves':f.groupby(stats.KEYS[:3]+['second_half'],sort=False).indices.values()}
    floors={};errors=[];rng=np.random.default_rng(318);n=len(f)
    for name,ixs in groups.items():
        chosen=set(rng.choice(len(ixs),min(48,len(ixs)),replace=False));ss=0.;count=0
        for j,ix in enumerate(ixs):
            args=[z[ix].ravel() for z in (y,a,b,c)]; val=closest(*args);ss+=val;count+=len(ix)
            if j in chosen: errors.append(abs(val-constrained_reference(*args)))
        stats.check(count==n,'Incomplete grouped oracle');floors[name]=dict(groups=len(ixs),rmse=float(np.sqrt(ss/(2*n))))
    floors['player_frame']=dict(groups=n,rmse=rec['scopes']['all']['hindsight_triangle_rmse']);bins=[z['rmse'] for z in floors.values()];stats.check(np.all(np.diff(bins)<=1e-12) and max(errors)<1e-7,'Grouped feasibility or optimizer mismatch')
    base=rec['scopes']['all']['rmse']['native'];out=dict(exploratory_hindsight_only=True,releases_unchanged=True,no_oracle_weights_published=True,source=stats.sha(Path(__file__)),input_result=stats.sha(run/'fixed_final/result.json'),rows=n,games=int(f.game_id.nunique()),plays=len(groups['play']),floors=floors,independent_solves=len(errors),max_total_sse_disagreement_yd2=max(errors),fraction_of_frame_oracle_improvement_required=(base**2-.45**2)/(base**2-bins[-1]**2));stats.dump(run/'group_capacity.json',out);print(json.dumps(out,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);study(p.parse_args().run)
