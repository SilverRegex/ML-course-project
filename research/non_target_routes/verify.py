"""Recompute scores and paired intervals from locked rows using the two raw weekly files."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from data import HERE, OUT, ROOT, KEY, BASE, dump, sha


def verify():
    result=json.loads((HERE/'result.json').read_bytes());lock=json.loads((HERE/'forecast_lock.json').read_bytes())
    path=OUT/'forecasts.parquet'
    if lock['sha256']!=sha(path) or result['forecast_sha256']!=sha(path):raise ValueError('Sealed forecast hash changed')
    forecasts=pd.read_parquet(path).sort_values(KEY).reset_index(drop=True);truth=[]
    for name,digest in result['raw_target_sha256'].items():
        file=ROOT/'data/raw/train'/name
        if sha(file)!=digest:raise ValueError('Raw targets changed')
        truth.append(pd.read_csv(file,usecols=KEY+['x','y']).assign(week=int(name[-6:-4])))
    raw=pd.concat(truth).sort_values(KEY).reset_index(drop=True)
    pd.testing.assert_frame_equal(raw[KEY+['week']],forecasts[KEY+['week']],check_exact=True)
    if len(raw)!=62758 or raw.duplicated(KEY).any():raise ValueError('Incomplete raw keys')
    role_receipt=json.loads((ROOT/'research/role_corridor/proposals.json').read_bytes())
    basepath=ROOT/'runtime/role_corridor/dev_features.parquet'
    if role_receipt['checkpoint_sha256']!=BASE or sha(basepath)!=role_receipt['splits']['dev']['sha256']:raise ValueError('Wrong role proposals')
    parent=pd.read_parquet(basepath,columns=KEY+['pred_x','pred_y']).sort_values(KEY).reset_index(drop=True)
    pd.testing.assert_frame_equal(parent[KEY],raw[KEY],check_exact=True)
    base=parent[['pred_x','pred_y']].to_numpy();np.testing.assert_array_equal(base,forecasts[['role_x','role_y']].to_numpy())
    games=pd.DataFrame({'game_id':raw.game_id,'week':raw.week,'rows':1}); scores={}; unchanged=forecasts.other_runner_id.eq(-1)
    for arm in ('role','constant','learned'):
        xy=forecasts[[arm+'_x',arm+'_y']].to_numpy();np.testing.assert_array_equal(xy[unchanged],base[unchanged]);err=xy-raw[['x','y']].to_numpy()
        scores[arm]=float((err**2).mean()**.5);games[arm]=(err**2).sum(1)
        np.testing.assert_allclose(scores[arm],result['scores']['all']['rmse_yards'][arm],rtol=0,atol=1e-12)
    g=games.groupby(['game_id','week']).sum(); stored=pd.read_csv(HERE/'games.csv').set_index(['game_id','week']);np.testing.assert_allclose(g[stored.columns],stored,rtol=1e-12,atol=1e-12)
    draw=np.random.default_rng(0).choice(len(g),(2000,len(g)),replace=True);n=2*g.rows.to_numpy()[draw].sum(1)
    for a,b in [('learned','constant'),('learned','role'),('constant','role')]:
        gain=np.sqrt(g[b].to_numpy()[draw].sum(1)/n)-np.sqrt(g[a].to_numpy()[draw].sum(1)/n);ci=result['scores']['all']['paired'][a+'_vs_'+b]
        np.testing.assert_allclose(np.percentile(gain,[2.5,97.5]),[ci['ci95_low_yards'],ci['ci95_high_yards']],rtol=0,atol=1e-12)
        if int((g[a]<g[b]).sum())!=ci['games_won']:raise ValueError('Incorrect game wins')
    disk=sum(p.stat().st_size for folder in (OUT,HERE) for p in folder.rglob('*') if p.is_file())
    if disk>=150_000_000:raise ValueError('Disk budget exceeded')
    dump(HERE/'verification.json',dict(full_raw_rows=len(raw),games=len(g),scores=scores,point_and_interval_tolerance_yards=1e-12,
        unchanged_unassigned_or_receiver_rows=int(unchanged.sum()),upstream_role_sha256=BASE,locked_forecasts_sha256=lock['sha256'],
        test_outcome=(OUT/'tests.log').read_text().strip().splitlines()[-1],working_bytes_at_check=disk,source_sha256=sha(Path(__file__))))

if __name__=='__main__':verify()
