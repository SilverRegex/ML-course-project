import pytest
import torch
from nfl_motion_goal import MotionGoalModel
from nfl_exploration_common import request_mask


def example():
    torch.manual_seed(41);active=torch.tensor([[1,1,1,1,0],[1,1,1,0,0]],dtype=torch.bool);hist=torch.arange(20)[None]>=torch.tensor([[3],[7]]);s=torch.randn(2,5,12);s[:,:,:4]=torch.nn.functional.one_hot(torch.tensor([[0,1,2,3,0],[0,1,2,0,0]]),4).float();d=dict(dynamic=torch.randn(2,5,20,10),static=s,player_mask=active,history_mask=hist,requested_player_mask=torch.tensor([[1,1,0,0,0],[1,1,0,0,0]],dtype=torch.bool),forecast_horizon=torch.tensor([5,3]),target_mean=torch.tensor([1.,-.6]),target_std=torch.tensor([3.,1.7]));d['target_mask']=request_mask(d,5);d['target']=torch.randn(2,5,5,2).masked_fill(~d['target_mask'][...,None],torch.nan);return d


def model(form,learned=False):
    torch.manual_seed(11);m=MotionGoalModel(hidden_dim=16,horizon=5,feature_multiplier=2,decoder_dim=4,layers=1,heads=2,dropout=0,form=form).eval()
    if learned:
        for head in (m.goal,m.prior):torch.nn.init.normal_(head.readout[0].weight,std=.25)
    return m


def test_identical_initialization_and_objectives():
    x=example();a,b=model('residual'),model('direct');assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items());assert torch.equal(a(x)['mean'],b(x)['mean']);assert torch.equal(a.training_objective(x)['loss'],b.training_objective(x)['loss'])


def test_goal_and_receiver_do_not_leak_into_motion_prior():
    x=example();a=model('residual',True);xp={**x,'static':x['static'].clone(),'dynamic':x['dynamic'].clone(),'target':object(),'target_mask':object()};xp['dynamic'][...,4:8]+=10;xp['static'][...,8:10]-=7;xp['static'][0,1,:4],xp['static'][0,3,:4]=x['static'][0,3,:4],x['static'][0,1,:4];y=a(x);z=a(xp);assert torch.equal(y['motion_mean'],z['motion_mean']);assert (y['mean']-z['mean']).abs().max()>1e-5


def test_branch_gradients_match_registered_stop():
    x=example();a=model('residual',True);out=a(x);w=a.prior.readout[0].weight;assert torch.autograd.grad(out['mean'].sum(),w,allow_unused=True,retain_graph=True)[0] is None;assert torch.autograd.grad(out['mean'].sum(),a.motion_attention.layers[0].linear2.weight)[0].abs().sum()>0;loss=a.training_objective(x);loss['loss'].backward();assert w.grad.abs().sum()>0 and a.goal_history.stem.weight.grad.abs().sum()>0


def test_permutation_nan_padding_and_bad_mask():
    a=model('direct',True);x=example();y=a(x)['mean'];ix=torch.tensor([3,1,2,4,0]);active=x['player_mask'];other={**x,'dynamic':x['dynamic'].masked_fill(~(active[:,:,None]&x['history_mask'][:,None,:])[...,None],torch.inf),'static':x['static'].masked_fill(~active[...,None],torch.nan)};assert torch.equal(a(other)['mean'],y);other={k:(v[:,ix] if k in ('dynamic','static','player_mask','requested_player_mask') else v) for k,v in other.items()};torch.testing.assert_close(a(other)['mean'],y[:,ix],atol=2e-6,rtol=2e-5)
    x['target_mask'][0,3,0]=True
    with pytest.raises(ValueError,match='requested'):a.training_objective(x)


def test_fixed_allocation_cannot_reuse_active_or_completed_peer_cards():
    from campaign import remaining_devices
    ids={i:f'physical_{i}' for i in range(8)}; rows=[(i,ids[i],'running' if i%2 else 'complete') for i in (0,1,2,7)]
    assert remaining_devices(ids,rows)==[3,4,5,6]
    for invalid in (rows[:-1], rows[:-1]+[(7,ids[7],'pending')],rows[:-1]+[(7,ids[3],'running')],rows[:-1]+[rows[0]]):
        with pytest.raises(ValueError):remaining_devices(ids,invalid)
