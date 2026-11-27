import json
import numpy as np
import pandas as pd
import torch
from common import ROOT,historical,prefix_inputs,native_sample


def test_suffix_cannot_change_observations_and_all_roles_are_supervised():
    c=json.loads((ROOT/'research/discovery_20261127_normalization.json').read_bytes())
    rng=np.random.default_rng(23); h=rng.normal(size=(3,23,6)).astype('float32');ids=[8,1,6]
    info=pd.DataFrame({'nfl_id':ids,'player_role':['Passer','Targeted Receiver','Other Route Runner']})
    item=dict(i_data=h,i_info_df=info,o_data=object(),receiver_xy=object(),ball_land_xy=object())
    old=historical(item,12,7,c);poison=h.copy();poison[:,12:]+=1000
    new=historical(dict(item,i_data=poison,i_info_df=info.assign(player_role='REDACTED')),12,7,c)
    for k in ('dynamic','static','player_mask','requested_player_mask','target_mask'):
        torch.testing.assert_close(new[k],old[k],rtol=0,atol=0)
    assert not torch.equal(old['target'],new['target']) and old['target_mask'].sum()==21
    scale=torch.tensor([c['target_std'][k] for k in ('dx','dy')]);center=torch.tensor([c['target_mean'][k] for k in ('dx','dy')])
    expected=torch.tensor((h[:,12:19,:2]-h[:,11:12,:2])[np.argsort(ids)])
    torch.testing.assert_close(old['target'][:3,:7]*scale+center,expected,atol=1e-6,rtol=1e-5)
    assert not old['dynamic'][...,[4,5,6,7]].count_nonzero() and not old['static'][:,:4].count_nonzero()
    assert not old['static'][:,6:10].count_nonzero()
    assert old['static'][0,4].item()==np.float32((7-c['feature_mean']['num_frame_output'])/c['feature_std']['num_frame_output'])


def test_slot_order_and_unused_tail_cannot_change_example():
    c=json.loads((ROOT/'research/discovery_20261127_normalization.json').read_bytes())
    h=np.random.default_rng(13).normal(size=(2,30,6)).astype('float32');i=pd.DataFrame({'nfl_id':[17,4]})
    old=historical(dict(i_data=h,i_info_df=i),21,5,c)
    h[:,26:]=np.nan
    new=historical(dict(i_data=h[::-1],i_info_df=i.iloc[::-1]),21,5,c)
    for k in old:torch.testing.assert_close(old[k],new[k],atol=0,rtol=0)


def test_masked_control_and_history_use_same_observation_encoding_on_real_inputs():
    from common import inputs,native
    _,cache,c=inputs()
    frame=cache['training'].head(12)
    dataset=native(frame,cache,c)
    for i,key in enumerate(frame.game_play_id):
        item=cache['data'][key]; sample=dataset[i]; horizon=int(sample['forecast_horizon'])
        sort=np.argsort(item['i_info_df'].nfl_id.astype('int64').to_numpy())
        masked=native_sample(sample,item,True,c)
        replay=prefix_inputs(item['i_data'][sort],horizon,c)
        for field in ('dynamic','static','player_mask'):
            torch.testing.assert_close(replay[field],masked[field],rtol=0,atol=0)
