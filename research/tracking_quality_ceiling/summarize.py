"""Pair direct forecasts and raw tracking diagnostics on the exact training keys."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from audit import HERE, OUT, ROOT, FRAME, KEY, PROPOSAL, PROTOCOL, checked, quant


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    assert sha(HERE/'protocol.md')==PROTOCOL
    b=pd.concat([pd.read_parquet(OUT/f'rows_{w}.parquet') for w in range(1,17)],ignore_index=True).sort_values(FRAME,ignore_index=True)
    fp=ROOT/'runtime/origin_innovation/extraction/train_features.parquet';assert sha(fp)==PROPOSAL
    f=pd.read_parquet(fp,columns=FRAME+['week','player_role','play_direction','horizon','release_x','release_y','pred_x','pred_y']).sort_values(FRAME,ignore_index=True)
    assert len(f)==len(b)==498849 and b[FRAME+['week','player_role','play_direction']].equals(f[FRAME+['week','player_role','play_direction']]) and np.array_equal(b.num_frames_output,f.horizon) and not f.duplicated(FRAME).any()
    np.testing.assert_array_equal(b[['release_x','release_y']],f[['release_x','release_y']]);b['pred_x']=f.pred_x;b['pred_y']=f.pred_y
    err=b[['x','y']].to_numpy()-f[['pred_x','pred_y']].to_numpy();assert np.isfinite(err).all()
    b['sse']=(err**2).sum(1);b['radial_error']=np.sqrt(b.sse); b['late_def']=b.player_role.eq('Defensive Coverage')&b.frame_id.gt(10)
    b['loose_step']=b.speed.gt(1.2);b['moving_outside']=(b.x.lt(0)|b.x.gt(120)|b.y.lt(0)|b.y.gt(53.333333));b['high_error']=b.radial_error.ge(5)
    b['boundary_jump']=b.frame_id.eq(1)&b.hard;b['future_jump']=b.frame_id.gt(1)&b.hard
    track=b.groupby(KEY,sort=False);play=b.groupby(KEY[:2],sort=False)
    b['future_hard_track']=track.hard.transform('any');b['own_hard_track']=b.future_hard_track|b.hard_history|b.scene_clock
    b['affected_play']=play.own_hard_track.transform('any')|b.scene_hist_hard
    b['loose_track']=track.loose_step.transform('any')|b.loose_history|b.own_hard_track
    b['smooth3']=track.smooth.transform(lambda s:s.rolling(3,min_periods=3).sum().eq(3))
    late=b[b.late_def].copy();base=np.sqrt(b.sse.mean()/2);total=b.sse.sum(); n=len(b)
    required=2*n*(base**2-(base-.005)**2)
    def budget(which):
        z=b.loc[which]; saved=float(z.sse.sum());return dict(rows=len(z),tracks=len(z[KEY].drop_duplicates()),plays=len(z[KEY[:2]].drop_duplicates()),games=int(z.game_id.nunique()),sse_yards2=saved,all_sse_share=saved/total,pooled_rmse_gain_if_perfect=float(base-math.sqrt((total-saved)/(2*n))))
    budgets={k:budget(c) for k,c in dict(direct_future_hard=b.hard,own_history=b.hard_history,future_hard_track=b.future_hard_track,all_own_tracks=b.own_hard_track,all_affected_plays=b.affected_play,
             late_defender_own_tracks=b.late_def & b.own_hard_track,late_defender_affected_plays=b.late_def & b.affected_play,
             loose_12yds_track_sensitivity=b.loose_track,late_defender_loose_sensitivity=b.late_def & b.loose_track,
             late_defender_all=b.late_def,late_defender_5yd=b.late_def&b.high_error,
             late_defender_5yd_smooth3=b.late_def&b.high_error&b.smooth3,
             late_defender_oob=b.late_def&b.moving_outside).items()}
    tr=late.groupby(KEY,sort=False).agg(h=('num_frames_output','first'),late_sse=('sse','sum'),max_error=('radial_error','max'),late_rows=('sse','size'),max_late_step=('speed','max'),
                future_hard=('future_hard_track','first'),hard_at_release=('hard_history','first'),hard_in_scene_at_release=('scene_hist_hard','first'),
                speed_disagrees=('late_speed_disagreement','first'),heading_disagrees=('late_heading_disagreement','first'),nearest=('nearest_release','first'),history=('full_history','first'),
                max_flat=('flat','max'),max_repeated=('repeated','max'),min_effective_dt=('effective_dt','first')).reset_index()
    cat=tr.max_error.ge(5)
    def signature(m):
        sub=tr[m];a=int((cat&m).sum()); d=int((tr.future_hard&m).sum());return dict(tracks=len(sub),share=len(sub)/len(tr),catastrophic=a,fraction_catastrophic=a/len(sub) if len(sub) else None,
             recall_catastrophic=a/int(cat.sum()) if cat.any() else None,hard_future=d,hard_future_recall=d/int(tr.future_hard.sum()) if tr.future_hard.any() else None,
             late_sse_share=float(sub.late_sse.sum()/tr.late_sse.sum()))
    signatures={k:signature(v) for k,v in dict(all=tr.h.ge(0),own_hard_at_release=tr.hard_at_release,scene_hard_at_release=tr.hard_in_scene_at_release,
                   speed_difference_over_3=tr.speed_disagrees,heading_difference_over_60=tr.heading_disagrees,
                   nearest_player_within_1yard=tr.nearest.le(1),history_shorter_than_20=tr.history.lt(20),requested_at_least_20=tr.h.ge(20),requested_at_least_30=tr.h.ge(30)).items()}
    def concentrated(data):
        order=np.sort(np.asarray(data))[::-1];return {str(frac):dict(count=(count:=math.ceil(len(order)*frac)),sse_share=float(order[:count].sum()/order.sum())) for frac in [.001,.01,.05,.10]}
    late_bands={}
    for lo,hi in [(11,15),(16,20),(21,30),(31,48)]:
        sub=late[late.frame_id.between(lo,hi)];late_bands[f'{lo}-{hi}']=dict(rows=len(sub),tracks=len(sub[KEY].drop_duplicates()),rmse_yards=float(np.sqrt(sub.sse.mean()/2)),
                                                             sse_share_in_late=float(sub.sse.sum()/late.sse.sum()),peak_radial=float(sub.radial_error.max()),smooth3_share=float(sub.smooth3.mean()))
    top=late.loc[late.groupby(KEY).radial_error.idxmax()].nlargest(12,'radial_error');top_cols=FRAME+['week','num_frames_output','radial_error','speed','change','turn','smooth3','own_hard_track','affected_play','nearest_release','full_history','x','y','pred_x','pred_y']
    top[top_cols].to_csv(HERE/'largest_late_errors.csv',index=False,float_format='%.8g')
    b[b.hard][FRAME+['week','player_role','speed','change','turn','flat','radial_error','hard_history','smooth']].to_csv(HERE/'hard_future_steps.csv',index=False,float_format='%.8g')
    # Compact keyed replay of every error/flag maintains the common denominator without a copied raw cache.
    b[FRAME+['week','sse','player_role','hard','own_hard_track','affected_play','loose_track','hard_history','scene_clock','scene_hist_hard','late_def','smooth3']].to_parquet(OUT/'keyed_errors.parquet',index=False,compression='zstd')
    tr.to_parquet(OUT/'late_defender_tracks.parquet',index=False,compression='zstd')
    motion=pd.concat([pd.read_parquet(OUT/f'motion_{w}.parquet') for w in range(1,17)],ignore_index=True)
    extraction=json.loads((OUT/'extraction.json').read_text());unique=b.drop_duplicates(KEY);scenes=unique.drop_duplicates(KEY[:2]);affected=b[b.affected_play].drop_duplicates(KEY[:2])
    hard_targets_per_play=unique.groupby(KEY[:2]).own_hard_track.sum()
    high=late[late.high_error]
    out=dict(protocol_sha256=PROTOCOL,proposal_sha256=PROPOSAL,champion_source_sha256='940b9bc75f61819462a847648acb86b6cf967d907684b1cc17dc2b50a82ebd2c',
             source='in-sample pass-120 temporal-Huber EMA true-release direct predictions, seed 0; raw 2023 training weeks 1–16',train=dict(plays=len(scenes),tracks=len(unique),games=b.game_id.nunique(),weeks=sorted(b.week.unique().tolist()),rows=n,sse_yards2=total,pooled_rmse_yards=base,needed_sse_for_005=required),
             measured_input=dict(window='last 20 observed frames on every context and requested player',rows=len(motion),consecutive_steps=int(motion.step_speed.notna().sum()),angular_comparison_steps=int(motion.heading_err.notna().sum()),
                            reported_vs_measured={col:quant(motion[col]) for col in motion},tracks=sum(r['input_tracks'] for r in extraction['weeks']),
                            hard_tracks=sum(r['input_hard'] for r in extraction['weeks']),flags={k:sum(r['history_flags'][k] for r in extraction['weeks']) for k in extraction['weeks'][0]['history_flags']}),
             frame_integrity=dict(input_output_gaps_or_duplicate_keys=0,nonfinite_xy=0,release_coordinates_match_forecast_anchor=True,requested_horizons_verified=True,
                            max_future_step_yards=float(b.speed.max()),max_future_flat_intervals=int(b.flat.max()),max_future_equal_step_intervals=int(b.repeated.max()),
                            jump_intervals=int(b.jump.sum()),two_step_returns=int(b.reversal.sum()),restart_intervals=int(b.restart.sum()),release_to_first_frame_flags=int(b.boundary_jump.sum()),
                            identifiable_common_clock_plays=int(scenes.scene_clock_testable.sum()),flagged_common_clock_plays=int(scenes.scene_clock.sum()),fast_tracks=int(unique.clock_eligible.sum()),effective_dt_seconds=quant(unique.effective_dt),
                            max_targets_hard_on_one_play=int(hard_targets_per_play.max()),max_hard_inputs_on_one_play=int(scenes.n_scene_hist_hard.max()),
                            max_future_horizon=int(b.frame_id.max()),future_step_yards=quant(b.speed),affected_play_ids=affected[KEY[:2]].astype(int).values.tolist()),
             oracle_budgets=budgets,release_signatures_late_defender_tracks=signatures,
             late_error_distribution=dict(rows=len(late),tracks=len(tr),radial_error_yards=quant(late.radial_error),track_max_error_yards=quant(tr.max_error),track_late_sse_yards2=quant(tr.late_sse),
                   horizon=quant(tr.h),horizon_bands=late_bands,row_sse_concentration=concentrated(late.sse),track_sse_concentration=concentrated(tr.late_sse),
                   radial_ge5=dict(rows=len(high),tracks=int(cat.sum()),on_hard_own=int(high.own_hard_track.sum()),on_affected_play=int(high.affected_play.sum()),
                       smooth_step_share=float(high.smooth.mean()),smooth3_share=float(high.smooth3.mean()),smooth3_sse_share=float(high.loc[high.smooth3,'sse'].sum()/high.sse.sum()),
                       max_12_distinct_track_errors_smooth3=int(top.smooth3.sum())),longest_track_horizon_sse=tr.groupby('h').agg(tracks=('h','size'),late_sse=('late_sse','sum'),peak_error=('max_error','max')).reset_index().tail(10).to_dict('records')),
             decision=dict(practical_threshold_yards=.005,track_ceiling_clears=budgets['all_own_tracks']['pooled_rmse_gain_if_perfect']>=.005,play_ceiling_clears=budgets['all_affected_plays']['pooled_rmse_gain_if_perfect']>=.005),
             checked_files_sha256={p.name:sha(p) for p in [HERE/'audit.py',Path(__file__),OUT/'extraction.json',OUT/'keyed_errors.parquet',OUT/'late_defender_tracks.parquet',HERE/'hard_future_steps.csv',HERE/'largest_late_errors.csv']})
    (HERE/'result.json').write_text(json.dumps(out,indent=2,allow_nan=False,default=lambda v:v.item())+'\n');print(json.dumps({k:out[k] for k in ['train','oracle_budgets','decision']},indent=2,default=lambda v:v.item()))

if __name__=='__main__':main()
