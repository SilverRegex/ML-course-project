"""Independent label/SSE replay and descriptive occlusion-proxy checks on training rows."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'runtime/tracking_quality_ceiling'
KEY=['game_id','play_id','nfl_id','frame_id']


def main():
    result=json.loads((HERE/'result.json').read_text());split=json.loads((ROOT/'data/cache/leading_reference/split.json').read_text())
    roster=pd.DataFrame(split['training']).astype({'game_id':'int64','play_id':'int64'});raw=[]
    for week,plays in roster.groupby('week'):
        d=pd.read_csv(ROOT/f'data/raw/train/output_2023_w{week:02d}.csv',float_precision='round_trip')
        raw.append(d.merge(plays[KEY[:2]],on=KEY[:2],how='inner',validate='many_to_one'))
    truth=pd.concat(raw).set_index(KEY,verify_integrity=True).sort_index()
    proposal=pd.read_parquet(ROOT/'runtime/origin_innovation/extraction/train_features.parquet',columns=KEY+['release_x','release_y','pred_x','pred_y']).set_index(KEY,verify_integrity=True).sort_index()
    flags=pd.read_parquet(OUT/'keyed_errors.parquet').set_index(KEY,verify_integrity=True).sort_index();pd.testing.assert_index_equal(truth.index,proposal.index);pd.testing.assert_index_equal(truth.index,flags.index)
    err=(truth[['x','y']].to_numpy()-proposal[['pred_x','pred_y']].to_numpy())**2;sse=err.sum(1); np.testing.assert_allclose(sse,flags.sse,rtol=0,atol=0)
    basermse=np.sqrt(err.mean());checks={}
    for col,reported in [('own_hard_track','all_own_tracks'),('affected_play','all_affected_plays'),('loose_track','loose_12yds_track_sensitivity')]:
        delta=err.copy();delta[flags[col]]=0.;gain=float(basermse-np.sqrt(delta.mean()));np.testing.assert_allclose(gain,result['oracle_budgets'][reported]['pooled_rmse_gain_if_perfect'],atol=1e-14,rtol=0);checks[col]=gain
    # Direct within-track x/y differencing, including the release-to-frame-1 interval.
    diff=truth[['x','y']].groupby(level=KEY[:3]).diff().to_numpy();first=truth.index.get_level_values('frame_id')==1
    diff[first]=truth[['x','y']].to_numpy()[first]-proposal[['release_x','release_y']].to_numpy()[first]
    jumps=(diff**2).sum(1)>1.5**2; np.testing.assert_array_equal(jumps,flags.hard.to_numpy());assert int(jumps.sum())==5
    motion=pd.concat([pd.read_parquet(OUT/f'rows_{w}.parquet',columns=KEY+['player_role','flat','repeated','nearest_release','num_frames_output']) for w in range(1,17)]).set_index(KEY,verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(motion.index,truth.index)
    late=flags.late_def; high=late&(sse>=25); repeated=motion.repeated.ge(4); frozen=motion.flat.ge(3)
    # Enlarge descriptive interpolation/stall proxies to the full track when checking overlap.
    proxy_track=(repeated|frozen).groupby(level=KEY[:3]).transform('any');prox=motion.nearest_release.le(1)
    def sample(m):
        m=np.asarray(m);return dict(rows=int(m.sum()),tracks=len(truth.index[m].droplevel('frame_id').unique()),sse_yards2=float(sse[m].sum()))
    # Check for a simultaneous multi-player discontinuity by examining all five flagged raw steps.
    examples=flags[jumps].reset_index(); group_counts=examples.groupby(['game_id','play_id','frame_id']).size()
    result2=dict(baseline_rmse=float(basermse),verified_rows=len(truth),verified_ceiling_gains=checks,
                 five_hard_future_jumps_reproduced=True,max_simultaneous_jumps=int(group_counts.max()),
                 descriptive_proxies={'late_ge5_close_at_release':sample(high&prox),'late_ge5_exact_repeat_or_freeze_on_track':sample(high&proxy_track),
                     'late_all_exact_repeat_or_freeze_on_track':sample(late&proxy_track),'late_ge5_four_repeated_steps_same_row':sample(high&repeated),
                     'late_ge5_three_frozen_steps_same_row':sample(high&frozen)},
                 artifact_sha256=hashlib.sha256((HERE/'result.json').read_bytes()).hexdigest())
    (HERE/'verification.json').write_text(json.dumps(result2,indent=2)+'\n');print(json.dumps(result2,indent=2))


if __name__=='__main__':main()
