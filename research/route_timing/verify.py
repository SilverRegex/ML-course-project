"""Audit saved training-only rows and the bounded oracle using an independent interpolator."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]; OUT=ROOT/'runtime/route_timing'
KEY=['game_id','play_id','nfl_id','frame_id']
ARMS=('identity','learned','shuffled','oracle','oracle_clamped','oracle_fixed_endpoint')


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def scalar_candidate(p, a, b, extend):
    H=len(p); t=np.arange(11,H+1); s=t-10; mid=(H-10)/2
    new=t+np.clip(np.minimum(s,mid)*a+np.maximum(s-mid,0)*b,-3,3)
    assert np.all(np.diff(np.r_[10,new])>=.65-1e-12) and np.all(np.diff(np.r_[10,new])<=1.35+1e-12)
    assert np.max(np.abs(t-new))<=3.+1e-12
    coord=np.column_stack([np.interp(new,np.arange(1,H+1),p[:,axis]) for axis in (0,1)])
    if extend:
        i=max(10,H-3);v=(p[-1]-p[i-1])/(H-i);speed=np.linalg.norm(v)
        tangent=v if speed<=1 else v/speed
        coord+=np.maximum(new-H,0)[:,None]*tangent
        assert np.all(np.linalg.norm(coord[new>H]-p[-1],axis=1)<=3+1e-12)
    return coord


def main():
    assert os.getenv('CUDA_VISIBLE_DEVICES')=='' and len(os.sched_getaffinity(0))<=4
    r=json.loads((HERE/'training_result.json').read_text());grid=np.array(r['grid_pairs'])
    assert sha(HERE/'protocol.md')==r['protocol_sha256'] and not r['prospective_gate']
    assert sha(OUT/'training_rows.parquet')==r['rows_sha256'];f=pd.read_parquet(OUT/'training_rows.parquet').sort_values(KEY,ignore_index=True)
    assert len(f)==498849 and not f.duplicated(KEY).any();assert set(p.name for p in OUT.glob('development*'))==set()
    # Re-read the retained chronological raw cohort without any development files.
    roster=pd.DataFrame(json.loads((ROOT/'data/cache/leading_reference/split.json').read_text())['training']).astype({'game_id':'int64','play_id':'int64'})
    raw=pd.concat([pd.read_csv(ROOT/f'data/raw/train/output_2023_w{week:02d}.csv',usecols=KEY+['x','y']).merge(plays[KEY[:2]],on=KEY[:2],validate='many_to_one') for week,plays in roster.groupby('week')]).sort_values(KEY,ignore_index=True)
    assert all(pd.api.types.is_integer_dtype(frame[k]) for frame in (raw,f) for k in KEY)
    assert np.array_equal(raw[KEY].to_numpy(np.int64),f[KEY].to_numpy(np.int64)) and np.array_equal(raw[['x','y']],f[['x','y']]);target=raw[['x','y']].to_numpy();base=f[['identity_x','identity_y']].to_numpy()
    d=f.defender.to_numpy();t=f.frame_id.to_numpy();h=f.horizon.to_numpy();late=d&(t>10);ep=t==h
    errors={'identity':np.square(base-target).sum(1)}
    for arm in ARMS[1:]:
        xy=f[[arm+'_x',arm+'_y']].to_numpy(copy=True);assert np.isnan(xy[~late]).all() and np.isfinite(xy[late]).all();xy[~late]=base[~late];errors[arm]=np.square(xy-target).sum(1)
    masks={'all':np.ones(len(f),bool),'late_defenders':late,'all_endpoints':ep,'eligible_defender_endpoints':late&ep};eps=0.;pairs=0
    for subset,mask in masks.items():
        g,ix=np.unique(f.game_id[mask],return_inverse=True);draw=np.random.default_rng(0).integers(len(g),size=(2000,len(g)));n=2*np.bincount(ix);boots={}
        for arm,err in errors.items():
            ss=np.bincount(ix,weights=err[mask]);boots[arm]=np.sqrt(ss[draw].sum(1)/n[draw].sum(1))
            eps=max(eps,abs(np.sqrt(err[mask].mean()/2)-r['scores'][subset]['rmse_yards'][arm]))
        for key,v in r['scores'][subset]['paired'].items():
            arm,ref=key.split('_over_');ci=np.quantile(boots[ref]-boots[arm],[.025,.975]);np.testing.assert_allclose(ci,[v['ci95_low_yards'],v['ci95_high_yards']],rtol=0,atol=1e-12);pairs+=1
    assert eps<1e-12
    held={int(g):i['fold'] for i in r['folders'] for g in i['held_games']};assert len(held)==240 and np.array_equal(f.held_fold,f.game_id.map(held))
    check_choices=pd.read_parquet(OUT/'training_choices.parquet').set_index(KEY[:3]);groups=f.groupby(KEY[:3],sort=False).indices
    # Check 100 tracks spanning durations, including shortest and longest.
    pick=check_choices.reset_index().sort_values(['horizon',*KEY[:3]]);sample=pick.iloc[np.linspace(0,len(pick)-1,100,dtype=int)]
    residual=0.
    for row in sample.itertuples(index=False):
        ids=groups[row.game_id,row.play_id,row.nfl_id];path=base[ids];observed=target[ids[10:]]
        costs={}
        for extend in (False,True):
            costs[extend]=np.array([np.square(scalar_candidate(path,a,b,extend)-observed).sum() for a,b in grid]);
        for arm in ARMS[1:]:
            k=int(getattr(row,arm));a,b=grid[k];out=scalar_candidate(path,a,b,arm!='oracle_clamped')
            residual=max(residual,np.max(np.abs(out-f.iloc[ids[10:]][[arm+'_x',arm+'_y']].to_numpy())))
            if arm.startswith('oracle'):
                cc=costs[arm!='oracle_clamped']; ids_allowed=(np.abs(grid.sum(1))<1e-12) if arm=='oracle_fixed_endpoint' else np.ones(len(grid),bool)
                assert cc[k] <= cc[ids_allowed].min()+1e-9
        assert np.array_equal(scalar_candidate(path,0,0,True),path[10:])
    assert residual<1e-11
    baseline=errors['identity'].sum();margin=2*len(f)*.45**2-baseline;assert margin>0
    obj={'training_rows':len(f),'training_games':len(held),'fallback_rows':int((~late).sum()),'score_checks':len(masks)*len(errors),'paired_interval_checks':pairs,
         'max_rmse_delta_yards':eps,'oracle_optimality_tracks_checked':len(sample),'max_interpolation_delta_yards':residual,'training_sse_headroom_to_045':margin,
         'training_result_sha256':sha(HERE/'training_result.json'),'dev_evaluated':False,'size_bytes_excluding_verification':sum(p.stat().st_size for d in (HERE,OUT) for p in d.rglob('*') if p.is_file() and p!=HERE/'verification.json')}
    assert obj['size_bytes_excluding_verification']+4096<85_000_000
    (HERE/'verification.json').write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');print(json.dumps(obj))

if __name__=='__main__':main()
