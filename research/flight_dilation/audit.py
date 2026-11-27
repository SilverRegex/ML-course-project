"""Replay the supplemental sample schedule and invariants for every eligible real pass."""
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np

from transform import dilate,eligible,new_horizon,design,digest

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];RUN=ROOT/'runtime/flight_dilation'


def audit():
    p=ROOT/'data/cache/leading_reference/data.pkl'
    expected='755699f90f1b62e38429cbd6e354b739fcdd47ce311af89062318cfce372b5dd'
    with p.open('rb') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest()!=expected:raise ValueError('Unexpected cache')
        stream.seek(0);c=pickle.load(stream)
    tr=c['training'];store=c['data'];pool=eligible(tr,store);counts={};spec={};dropped=[]
    for k in tr.game_play_id:
        item=store[k];h=item['o_data'].shape[1]
        if h>=15 and new_horizon(h)>48:dropped.append(h)
    for k in tr.game_play_id.iloc[pool]:
        src=store[k];out=dilate(src);q,h,_=src['o_data'].shape;hp=new_horizon(h);r=hp/h
        np.testing.assert_array_equal(out['i_data'][:,-1,:2],src['i_data'][:,-1,:2]);np.testing.assert_array_equal(out['o_data'][:,-1],src['o_data'][:,-1]);np.testing.assert_array_equal(out['ball_land_xy'],src['ball_land_xy'])
        raw=['original_x','original_y','x_last','y_last','x','y'];np.testing.assert_array_equal(out['o_df'][raw].iloc[hp-1::hp],src['o_df'][raw].iloc[h-1::h])
        np.testing.assert_allclose(out['i_data'][:,-1,2:4],src['i_data'][:,-1,2:4]/np.array([r,r*r]),atol=2e-6,rtol=0)
        np.testing.assert_array_equal(out['i_data'][:,-1,4:],src['i_data'][:,-1,4:]);assert out['i_info_df'].equals(src['i_info_df'])
        spec[k]=(q,h,hp);counts[h]=counts.get(h,0)+1
    epochs=[]
    for epoch in (121,122,123):
        idx=design(epoch,pool,3136);keys=tr.game_play_id.iloc[idx].tolist();recipe=[[k,*spec[k][1:]] for k in keys]
        epochs.append(dict(epoch=epoch,extra_design=digest(recipe),supplemental_draws=len(keys),unique_supplemental_plays=len(set(keys)),
                           real_rows=sum(spec[k][0]*spec[k][1] for k in keys),dilated_rows=sum(spec[k][0]*spec[k][2] for k in keys)))
    ratio=[v[2]/v[1] for v in spec.values()]
    out=dict(cache_sha256=expected,eligible=len(pool),eligible_play_digest=digest(tr.game_play_id.iloc[pool].tolist()),real_games=int(tr.game_id.nunique()),
             eligible_games=int(tr.iloc[pool].game_id.nunique()),eligible_training_weeks=sorted(map(int,tr.iloc[pool].week.unique())),
             original_horizon_counts=dict(sorted(counts.items())),excluded_long_horizons=dropped,effective_ratio_range=[min(ratio),max(ratio)],
             raw_endpoints_release_positions_landing_roles_and_kinematic_scaling_verified=True,scheduled=epochs)
    (HERE/'audit.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))


if __name__=='__main__':audit()
