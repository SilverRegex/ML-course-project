"""CPU tests of observed-route construction and the actual archived numerical encoder."""

import numpy as np
import pandas as pd
import pytest

from nfl_reference_predict import SOURCE, _load_reference
from research.hindsight_routes.data import make_virtual


class ObservationsOnly(dict):
    def __getitem__(self, key):
        assert key in ('i_data', 'i_info_df'), f'Original future or real-pass context accessed: {key}'
        return super().__getitem__(key)


@pytest.fixture
def source_item():
    ids = ['80', '10', '90', '20', '2', '3', '1']
    roles = ['Targeted Receiver', 'Defensive Coverage', 'Passer', 'Other Route Runner',
             'Defensive Coverage', 'Defensive Coverage', 'Other Route Runner']
    info = pd.DataFrame(dict(nfl_id=ids, player_role=roles, player_to_predict=[True, False, False, False, True, False, False]),
                        index=[100, 2, 5, 31, 4, 18, 7])
    tracks = np.arange(7*12*6, dtype=np.float32).reshape(7, 12, 6)/16
    # The release is input index 4. ID 2 beats ID 10 on the distance tie.
    tracks[:,4,:2] = [[4,4],[2,0],[-8,0],[0,0],[-2,0],[5,0],[.2,.2]]
    tracks[5,5:8,:2] = 0   # This defender is close during the suffix only.
    return ObservationsOnly(i_data=tracks,i_info_df=info)


def test_keyed_reorder_copy_and_exclusive_clock(source_item):
    history, info = source_item['i_data'].copy(), source_item['i_info_df'].copy(deep=True)
    out = make_virtual(source_item, 3, 20, 8, [-3, .25])
    order = [3, 4, 1, 0, 2, 5, 6]
    meta = out['i_info_df']
    assert list(meta.index) == list(range(7))
    assert meta.nfl_id.tolist() == ['20','2','10','80','90','3','1']
    assert meta.player_role.tolist() == ['Targeted Receiver','Defensive Coverage','Defensive Coverage','Other Route Runner',
                                         'Passer','Defensive Coverage','Other Route Runner']
    assert meta.player_to_predict.tolist() == [True,True,True,False,False,False,False]
    np.testing.assert_array_equal(out['i_data'], history[order,:5])
    np.testing.assert_array_equal(out['receiver_xy'], history[3,:5,:2])
    np.testing.assert_array_equal(out['passer_xy'], history[2,:5,:2])
    np.testing.assert_array_equal(out['o_data'], history[order[:3],5:8,:2])
    np.testing.assert_array_equal(out['ball_land_xy'], history[3,7,:2]+[-3,.25])
    rows = out['o_df']
    assert rows.nfl_id.tolist() == ['20']*3+['2']*3+['10']*3
    assert rows.frame_id.tolist() == [1,2,3]*3
    np.testing.assert_array_equal(rows[['x','y']],out['o_data'].reshape(-1,2))
    np.testing.assert_array_equal(rows[['x_last','y_last']],np.repeat(history[order[:3],4,:2],3,axis=0))
    assert not rows.duplicated(['nfl_id','frame_id']).any()
    for k in ('i_data','o_data','receiver_xy','passer_xy','ball_land_xy'):
        assert out[k].dtype == np.float32 and not np.shares_memory(out[k],source_item['i_data'])
        out[k].fill(0)
    meta.loc[0,'player_role'] = 'Passer'
    np.testing.assert_array_equal(source_item['i_data'],history)
    pd.testing.assert_frame_equal(source_item['i_info_df'],info)


def test_suffix_is_supervision_and_post_end_is_unused(source_item):
    args = (3, '20', 8, (1., -.25))
    original = make_virtual(source_item,*args)
    history = source_item['i_data']
    history[:,8:] = np.nan
    history[5,5:8] = np.nan  # unrequested player's suffix
    history[4,5:8,:2] += 123  # selected defender's suffix
    changed = make_virtual(source_item,*args)
    for k in ('i_data','receiver_xy','passer_xy','ball_land_xy'):
        np.testing.assert_array_equal(changed[k],original[k])
    pd.testing.assert_frame_equal(original['i_info_df'],changed['i_info_df'])
    np.testing.assert_array_equal(changed['o_data'][1],original['o_data'][1]+123)
    np.testing.assert_array_equal(changed['o_data'][[0,2]],original['o_data'][[0,2]])


def test_archived_role_channels_mask_and_scaled_outputs(source_item):
    reference, config = _load_reference(SOURCE)
    out = make_virtual(source_item, np.int64(3), '20', np.int64(8), (-1., 2.))
    dataset = reference['TrainDataset'](pd.DataFrame({'game_play_id':['virtual']}), {'virtual':out}, config, is_train=False)
    encoded = dataset[0]
    assert encoded['num_player_input'].item() == 7 and encoded['num_player_output'].item() == 3
    assert encoded['num_frame_output'].item() == 3
    static = encoded['static_feat'].numpy()
    role_indices = [reference['player_role_to_idx'][k] for k in out['i_info_df'].player_role]
    np.testing.assert_array_equal(static[:7,:4], np.eye(4)[role_indices])
    assert np.count_nonzero(static[7:,:4]) == 0
    np.testing.assert_allclose(static[:,8:10]*dataset.ball_land_xy_std+dataset.ball_land_xy_mean,
                               np.tile(out['ball_land_xy'],(22,1)), rtol=0, atol=4e-6)
    mask = encoded['target_mask'].numpy()
    expected_mask = np.zeros((2,22,48),np.float32)
    expected_mask[:,:3,:3] = 1
    np.testing.assert_array_equal(mask,expected_mask)
    xy = encoded['target_xy'].numpy()[:,:3,:3].transpose(1,2,0)*dataset.target_std+dataset.target_mean
    np.testing.assert_allclose(xy+out['i_data'][:3,-1:,:2],out['o_data'],rtol=0,atol=3e-6)
    v = np.diff(np.concatenate((out['i_data'][:3,-2:,:2],out['o_data']),axis=1),axis=1)
    aux = encoded['target_sa'].numpy()[:,:3,:3].transpose(1,2,0)*dataset.target_sa_std+dataset.target_sa_mean
    np.testing.assert_allclose(aux,np.concatenate((v[:,1:],np.diff(v,axis=1)),axis=-1), rtol=0, atol=3e-6)


@pytest.mark.parametrize(('horizon','runner','end','offset'), [
    (0,20,8,[0,0]),(49,20,100,[0,0]),(3,20,7,[0,0]),(3,20,13,[0,0]),(3.5,20,8,[0,0]),(3,20,True,[0,0]),
    (3,80,8,[0,0]),(3,'404',8,[0,0]),(3,True,8,[0,0]),(3,20,8,[0]),(3,20,8,[np.inf,0]),
])
def test_rejects_ineligible_request(source_item,horizon,runner,end,offset):
    with pytest.raises(ValueError):
        make_virtual(source_item,horizon,runner,end,offset)


@pytest.mark.parametrize('condition',['no_passer','second_receiver','one_defender','duplicate_id','nonfinite_input','nonfinite_target'])
def test_rejects_ineligible_item(source_item,condition):
    info = source_item['i_info_df']
    if condition == 'no_passer':
        info.loc[info.player_role.eq('Passer'),'player_role'] = 'Other Route Runner'
    elif condition == 'second_receiver':
        info.loc[info.nfl_id.eq('1'),'player_role'] = 'Targeted Receiver'
    elif condition == 'one_defender':
        info.loc[info.nfl_id.isin(['10','3']),'player_role'] = 'Other Route Runner'
    elif condition == 'duplicate_id':
        info.loc[info.nfl_id.eq('3'),'nfl_id'] = '002'
    elif condition == 'nonfinite_input':
        source_item['i_data'][0,2,3] = np.nan
    else:
        source_item['i_data'][4,6,0] = np.nan
    with pytest.raises(ValueError):
        make_virtual(source_item,3,20,8,[0,0])
