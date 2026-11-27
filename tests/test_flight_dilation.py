import numpy as np
import pandas as pd
import pytest

from research.flight_dilation.transform import design, dilate, new_horizon
from nfl_reference_predict import _load_reference, SOURCE


def example(direction='right', horizon=4, history_length=7):
    n=3;roles=['Defensive Coverage','Targeted Receiver','Passer'];ids=['11','22','33']
    info=pd.DataFrame(dict(nfl_id=ids,player_role=roles,player_to_predict=[True,True,False]))
    tm=(np.arange(history_length)-(history_length-1))*.1; offset=np.array([[30,10],[35,16],[20,30]],dtype=float)
    xy=offset[:,None,:]+tm[None,:,None]*np.array([4.,2.]);hist=np.empty((n,history_length,6),dtype=np.float32)
    hist[:,:,:2]=xy;hist[:,:,2]=4.;hist[:,:,3]=1.25;hist[:,:,4]=np.mod(350.+np.arange(history_length)*8,360);hist[:,:,5]=np.mod(7.-np.arange(history_length)*4,360)
    y=offset[:2,None,:]+np.arange(1,horizon+1)[None,:,None]*np.array([.40,.20]);raw=y if direction=='right' else np.array([120.,53.3])-y
    rows=pd.DataFrame(dict(game_id='10',play_id='2',game_play_id='10_2',week=2,play_direction=direction,
                       nfl_id=np.repeat(ids[:2],horizon),frame_id=np.tile(np.arange(1,horizon+1),2),
                       x=y[:,:,0].ravel(),y=y[:,:,1].ravel(),x_last=np.repeat(offset[:2,0],horizon),y_last=np.repeat(offset[:2,1],horizon),
                       original_x=raw[:,:,0].ravel(),original_y=raw[:,:,1].ravel()))
    return dict(i_data=hist,i_info_df=info,receiver_xy=hist[1,:,:2],passer_xy=hist[2,:,:2],ball_land_xy=np.array([42.,18.],np.float32),o_data=y.astype(np.float32),o_df=rows)


@pytest.mark.parametrize('direction',['left','right'])
@pytest.mark.parametrize('horizon',[4,15,18,38])
def test_both_anchors_clocks_roles_and_physical_rates(direction,horizon):
    src=example(direction,horizon);out=dilate(src);v=out['i_data']; y=out['o_data'];hp=new_horizon(horizon);r=hp/horizon
    np.testing.assert_array_equal(v[:,-1,:2],src['i_data'][:,-1,:2]);np.testing.assert_array_equal(y[:,-1],src['o_data'][:,-1])
    np.testing.assert_equal(len(v[0]),1+6*hp//horizon);assert y.shape==(2,hp,2)
    np.testing.assert_allclose(v[...,2],4/r,atol=1e-6);np.testing.assert_allclose(v[...,3],1.25/r**2,atol=1e-6)
    np.testing.assert_allclose(np.diff(v[0,:,:2],axis=0),np.tile([.4/r,.2/r],(v.shape[1]-1,1)),atol=4e-6)
    np.testing.assert_allclose(np.diff(np.concatenate((v[0,-1:,:2],y[0])),axis=0),np.tile([.4/r,.2/r],(hp,1)),atol=5e-6)
    pd.testing.assert_frame_equal(src['i_info_df'],out['i_info_df']); np.testing.assert_array_equal(out['ball_land_xy'],src['ball_land_xy'])
    np.testing.assert_array_equal(out['receiver_xy'],v[1,:,:2]); np.testing.assert_array_equal(out['passer_xy'],v[2,:,:2]); assert not np.shares_memory(v,src['i_data'])
    pd.testing.assert_frame_equal(src['o_df'].iloc[horizon-1::horizon].drop(columns='frame_id').reset_index(drop=True),out['o_df'].iloc[hp-1::hp].drop(columns='frame_id').reset_index(drop=True))
    for name,step,base in [(4,8.,350.),(5,-4.,7.)]:
        t=6+np.arange(-(v.shape[1]-1),1)/r
        np.testing.assert_allclose((v[0,:,name]-(base+step*t)+180)%360-180,0.,atol=2e-5)


def test_future_changes_never_enter_history_or_landing():
    src=example();prior=dilate(src);src['o_data'][:,:-1]+=8;after=dilate(src)
    np.testing.assert_array_equal(prior['i_data'],after['i_data']);np.testing.assert_array_equal(prior['ball_land_xy'],after['ball_land_xy']);assert not np.array_equal(prior['o_data'],after['o_data'])


def test_original_dataset_consumes_dilated_horizon_and_target_displacements():
    source=example('left',15); out=dilate(source);ref,cfg=_load_reference(SOURCE)
    ds=ref['TrainDataset'](pd.DataFrame({'game_play_id':['10_2']}),{'10_2':out},cfg,is_train=False);sample=ds[0]
    h=19;assert sample['num_frame_output'].item()==h
    assert sample['target_mask'].sum().item()==2*2*h
    xy=sample['target_xy'].numpy()[:,:2,:h].transpose(1,2,0)*ds.target_std+ds.target_mean+out['i_data'][:2,-1:,:2]
    np.testing.assert_allclose(xy,out['o_data'],atol=2e-6)


def test_long_pool_repeat_cycles_and_matched_deterministic_order():
    pool=list(range(11));a=design(121,pool,31);b=design(121,pool,31)
    np.testing.assert_array_equal(a,b);assert set(a[:11])==set(a[11:22])==set(pool) and len(set(a[22:]))==9
    assert not np.array_equal(a,design(122,pool,31));assert new_horizon(38)==48
    with pytest.raises(ValueError,match='unsupported'):dilate(example(horizon=39))
