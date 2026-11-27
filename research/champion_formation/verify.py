"""Independently replay the serialized residual head and raw-label, game-clustered scores."""
import json
import time
import joblib
import numpy as np
import pandas as pd

from extract import HERE,RUN,ROOT,FROZEN,pinned,sha,write_json
from serving import KEY,predict_play


def verify():
    start=time.monotonic(); receipt=json.loads((HERE/'fit_receipt.json').read_bytes()); source=json.loads((HERE/'formation_inputs.json').read_bytes())
    pinned(RUN/'formation_head.joblib',receipt['head_sha256']);pinned(RUN/'forecasts.parquet',receipt['forecasts_sha256']);pinned(RUN/'dev_release.parquet',source['dev_release_sha256'])
    fitted=joblib.load(RUN/'formation_head.joblib');assert fitted['protocol_sha256']==FROZEN
    frame=pd.read_parquet(RUN/'forecasts.parquet').sort_values(KEY).reset_index(drop=True)
    release=pd.read_parquet(RUN/'dev_release.parquet');groups=release.groupby(KEY[:2],sort=False).indices
    parts=[]
    for ident,group in frame.groupby(KEY[:2],sort=False):
        given=group[KEY+['champion_x','champion_y']].rename(columns={'champion_x':'pred_x','champion_y':'pred_y'})
        pred=predict_play(release.iloc[groups[ident]],given,fitted['models']);parts.append(pred)
    pred=pd.concat(parts).sort_values(KEY).reset_index(drop=True);pd.testing.assert_frame_equal(pred[KEY],frame[KEY])
    delta=(pred[['pred_x','pred_y']].to_numpy()-frame[['formation_x','formation_y']].to_numpy());max_diff=float(np.max(np.abs(delta)))
    if max_diff>1e-10: raise ValueError(f'Standalone serving replay discrepancy: {max_diff}, {int(np.count_nonzero(abs(delta)>1e-10))} coordinates')
    runtime=time.monotonic()-start
    result=json.loads((HERE/'result.json').read_bytes());truth=[]
    for week in (17,18):
        name=f'output_2023_w{week:02d}.csv';p=ROOT/'data/raw/train'/name;pinned(p,result['source_sha256']['raw_targets'][name]);truth.append(pd.read_csv(p,float_precision='round_trip').assign(week=week))
    labels=pd.concat(truth).sort_values(KEY).reset_index(drop=True);pd.testing.assert_frame_equal(frame[KEY],labels[KEY]);verified={}
    comparison=result['scores']['all'];xy=labels[['x','y']].to_numpy()
    for arm in ('champion','ordinary','formation'):
        ss=((frame[[arm+'_x',arm+'_y']].to_numpy()-xy)**2).mean(axis=1);frame[arm]=ss;verified[arm]=float(np.sqrt(ss.mean()))
        np.testing.assert_allclose(verified[arm],comparison['rmse_yards'][arm],atol=1e-14,rtol=0)
    g=frame.groupby('game_id');n=g.size().to_numpy();counts=np.random.default_rng(0).integers(0,len(n),size=(2000,len(n)))
    mult=np.stack([np.bincount(draw,minlength=len(n)) for draw in counts]);rm={arm:np.sqrt((mult@g[arm].sum().to_numpy())/(mult@n)) for arm in verified}
    for pair,values in comparison['pairs'].items():
        candidate,baseline=pair.split('_vs_');interval=np.percentile(rm[baseline]-rm[candidate],[2.5,97.5]);np.testing.assert_allclose(interval,[values['ci95_low_yards'],values['ci95_high_yards']],atol=1e-13,rtol=0)
    write_json(HERE/'verification.json',dict(raw_rows=len(labels),original_yard_rmse=verified,pooled_game_intervals_reproduced=True,
            serving_replayed_plays=len(groups),maximum_standalone_vs_batched_forecast_difference_yards=max_diff,
            differing_serve_coordinates=int(np.count_nonzero(delta)),standalone_wall_seconds=runtime,seconds_per_play=runtime/len(groups),
            head_sha256=receipt['head_sha256'],serving_sha256=sha(HERE/'serving.py'),verification_source_sha256=sha(HERE/'verify.py'),result_sha256=sha(HERE/'result.json')))
    print(f'Replayed {len(groups)} plays and {len(labels)} original rows. Maximum serving difference {max_diff:.3g} yards.',flush=True)


if __name__=='__main__':verify()
