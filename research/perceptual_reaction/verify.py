"""Recompute raw-key results, whole-game intervals and base identity from sealed files."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from data import HERE, OUT, ROOT, KEY, REG, guard, sha, dump


def verify():
    guard()
    result=json.loads((HERE/'result.json').read_bytes())
    lock=json.loads((HERE/'forecast_lock.json').read_bytes())
    p=OUT/'forecasts.parquet'
    if sha(p)!=lock['forecast_sha256'] or sha(p)!=result['forecast_sha256'] or lock['protocol_sha256']!=REG:
        raise ValueError('Forecast freeze mismatch')
    f=pd.read_parquet(p).sort_values(KEY).reset_index(drop=True);raw=[]
    for name,digest in result['raw_target_sha256'].items():
        path=ROOT/'data/raw/train'/name
        if sha(path)!=digest:raise ValueError('Wrong raw target file')
        raw.append(pd.read_csv(path,usecols=KEY+['x','y']).assign(week=int(name[-6:-4])))
    raw=pd.concat(raw).sort_values(KEY).reset_index(drop=True)
    pd.testing.assert_frame_equal(f[KEY+['week']],raw[KEY+['week']],check_exact=True)
    if len(f)!=62758 or f.duplicated(KEY).any():raise ValueError('Incomplete keys')
    archived=ROOT/'research/role_corridor/forecasts.parquet'
    upstream=json.loads((ROOT/'research/role_corridor/result.json').read_bytes())
    if sha(archived)!=upstream['predictions_sha256']:raise ValueError('Original integrated archive changed')
    original=pd.read_parquet(archived,columns=KEY+['horizon','player_role','moving_x','moving_y']).sort_values(KEY).reset_index(drop=True)
    pd.testing.assert_frame_equal(f[KEY+['horizon','player_role']],original[KEY+['horizon','player_role']],check_exact=True)
    base=f[['base_x','base_y']].to_numpy();archive_xy=original[['moving_x','moving_y']].to_numpy()
    max_base_delta=float(abs(base-archive_xy).max());np.testing.assert_allclose(base,archive_xy,atol=2e-7,rtol=0)
    d=f.player_role.eq('Defensive Coverage'); unchanged=(~d | f.frame_id.le(2)).to_numpy()
    errors={}
    for arm in ('base','control','view'):
        xy=f[[arm+'_x',arm+'_y']].to_numpy()
        np.testing.assert_array_equal(xy[unchanged],base[unchanged])
        errors[arm]=np.square(xy-raw[['x','y']].to_numpy()).sum(1)
    if sha(HERE/'games.csv')!=result['game_sums_sha256']:raise ValueError('Game table changed')
    saved=pd.read_csv(HERE/'games.csv');largest=0.
    for scope,mask in [('all',f.frame_id>0),('long_defender',d&f.horizon.ge(15))]:
        part=pd.DataFrame({k:e[mask] for k,e in errors.items()}).assign(game_id=f.game_id.to_numpy()[mask],week=f.week.to_numpy()[mask],coordinate_count=2)
        totals=part.groupby(['game_id','week']).sum(); old=saved.loc[saved.scope==scope].set_index(['game_id','week']).sort_index()
        pd.testing.assert_index_equal(totals.index,old.index)
        np.testing.assert_allclose(old[totals.columns].to_numpy(),totals.to_numpy(),rtol=1e-13,atol=1e-13)
        n=totals.coordinate_count.to_numpy();draw=np.random.default_rng(0).choice(len(n),(2000,len(n)),replace=True)
        metrics=result['scores'][scope]; scores={k:float(np.sqrt(v[mask].sum()/n.sum())) for k,v in errors.items()}
        for a,b in [('view','control'),('view','base'),('control','base')]:
            rng_gain=np.sqrt(totals[b].to_numpy()[draw].sum(1)/n[draw].sum(1))-np.sqrt(totals[a].to_numpy()[draw].sum(1)/n[draw].sum(1))
            ci=metrics['paired'][a+'_vs_'+b];bounds=np.percentile(rng_gain,[2.5,97.5]);stored=np.array([ci['ci95_low_yards'],ci['ci95_high_yards']]);largest=max(largest,float(abs(bounds-stored).max()),abs(scores[a]-metrics['rmse_yards'][a]),abs(scores[b]-metrics['rmse_yards'][b]))
            if ci['wins']!=int((totals[a]<totals[b]).sum()) or ci['ties']!=int((totals[a]==totals[b]).sum()):raise ValueError('Incorrect paired game counts')
    if largest>1e-12:raise ValueError('Score or paired interval mismatch')
    disk=sum(p.stat().st_size for d in [HERE,OUT] for p in d.rglob('*') if p.is_file())
    if disk>=85_000_000:raise ValueError('Storage budget exceeded')
    dump(HERE/'verification.json',dict(forecasts_sha256=sha(p),result_sha256=sha(HERE/'result.json'),rows=len(raw),games=raw.game_id.nunique(),
        scopes_verified=['all','long_defender'],max_score_or_interval_difference_yards=largest,max_dev_baseline_difference_yards=max_base_delta,
        unchanged_receiver_or_first_two_frame_rows=int(unchanged.sum()),cpu_affinity=sorted(os.sched_getaffinity(0)),bytes_at_check=disk,
        tests=(OUT/'tests.log').read_text().strip().splitlines()[-1],verification_source_sha256=sha(Path(__file__))))

if __name__=='__main__':verify()
