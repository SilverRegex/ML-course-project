"""Audit the keyed forecast artifact and re-pool the paired intervals independently."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
RUN=ROOT/'runtime/anchored_receiver_response'


def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def verify():
    r=json.loads((HERE/'result.json').read_text());pred=RUN/'forecasts.parquet'
    if sha(pred)!=r['forecasts_sha256']:raise ValueError('Prediction artifact differs')
    parts=[]
    for name,digest in r['raw_target_hashes'].items():
        path=ROOT/'data/raw/train'/name
        if sha(path)!=digest: raise ValueError('Weekly output hash differs')
        cols=['game_id','play_id','nfl_id','frame_id','x','y'];parts.append(pd.read_csv(path,usecols=cols)[cols].assign(week=int(name[-6:-4])))
    keys=cols[:4];truth=pd.concat(parts).sort_values(keys).reset_index(drop=True);frame=pd.read_parquet(pred)
    pd.testing.assert_frame_equal(truth[cols+['week']],frame[cols+['week']],check_exact=True)
    if len(frame)!=62758 or frame.duplicated(keys).any():raise ValueError('Incomplete key coverage')
    all_scores=r['scores']['all']; err={};full=pd.DataFrame({'game':frame.game_id,'rows':1})
    for arm,score in all_scores['rmse_yards'].items():
        diff=frame[[arm+'_x',arm+'_y']].to_numpy()-truth[['x','y']].to_numpy();err[arm]=diff
        if abs((diff**2).mean()**.5-score)>1e-12:raise ValueError('RMSE differs')
        full[arm]=(diff**2).sum(1)
    sums=full.groupby('game',sort=True).sum();original=pd.read_csv(HERE/'games.csv').sort_values('game_id')
    for n in ['rows',*err]:np.testing.assert_allclose(sums[n],original[n],rtol=1e-14,atol=1e-12)
    rng=np.random.default_rng(0);boost=rng.integers(0,len(sums),size=(2000,len(sums)))
    for a,b in [('alternatives','mean_only'),('alternatives','champion'),('mean_only','champion')]:
        pair=all_scores['paired'][a+'_vs_'+b]; count=2*sums.rows.to_numpy()[boost].sum(1)
        gain=(sums[b].to_numpy()[boost].sum(1)/count)**.5-(sums[a].to_numpy()[boost].sum(1)/count)**.5
        np.testing.assert_allclose(np.percentile(gain,[2.5,97.5]),[pair['ci95_low_yards'],pair['ci95_high_yards']],atol=1e-12,rtol=0)
    rec=frame.player_role.eq('Targeted Receiver').to_numpy()
    for arm in ('alternatives','mean_only'):np.testing.assert_array_equal(err[arm][rec],err['champion'][rec])
    out=dict(verified_rows=len(frame),verified_games=len(sums),verified_receiver_rows=int(rec.sum()),
             all_reloaded_scores_and_intervals_verified=True,tests=(RUN/'tests.log').read_text().strip().splitlines()[-1],
             result_sha256=sha(HERE/'result.json'),verification_code_sha256=sha(HERE/'verify.py'))
    (HERE/'verification.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps(out))


if __name__=='__main__':verify()
