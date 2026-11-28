import pytest
import torch
from nfl_temporal_sharing import temporal_map,chord_per_frame,TemporalSharingModel
from research.motion_goal_factorization.test_model import example


def test_row_norm_kernel_and_causality():
    h=7;z=torch.randn(h,1,dtype=torch.float64,requires_grad=True);k=torch.autograd.functional.jacobian(lambda x:temporal_map(x,True),z)[:,0,:,0]
    f=torch.arange(1,h+1,dtype=z.dtype);torch.testing.assert_close(k@k.T,torch.sqrt(torch.minimum(f[:,None],f)/torch.maximum(f[:,None],f)))
    assert k.triu(1).eq(0).all() and torch.linalg.matrix_rank(k)==h
    dz=torch.randn_like(z);y=temporal_map(dz,True)*f.sqrt()[:,None];torch.testing.assert_close(torch.diff(y,dim=0,prepend=torch.zeros_like(y[:1])),dz)


def test_short_history_masks_and_native_clock():
    b=example();active=b['player_mask'];hist=torch.arange(20)[None,:]>=torch.tensor([[18],[7]]);b['history_mask']=hist
    step=torch.tensor([.3,-.7]);b['positions']=(torch.arange(20.)[:,None]*step).expand(2,5,20,2).clone().masked_fill(~(active[:,:,None]&hist[:,None,:])[...,None],float('nan'));b['forecast_shift']=torch.tensor([2,0]);b['target_mask'][0,0,0]=True
    a=chord_per_frame(b['positions'],hist,active);torch.testing.assert_close(a[active],step.expand(active.sum(),-1));assert a[~active].eq(0).all()
    def make(form):
        torch.manual_seed(4);return TemporalSharingModel(hidden_dim=16,horizon=5,basis=form,feature_multiplier=2,decoder_dim=4,layers=1,heads=2,dropout=0.).eval()
    m=make('direct');n=make('cumulative');assert all(torch.equal(v,n.state_dict()[k]) for k,v in m.state_dict().items());out=n(dict(b,target=object(),target_mask=object()))['mean'];assert torch.equal(out,m(b)['mean']);truth=step*torch.arange(1,6)[:,None];r=b['target_mask'];torch.testing.assert_close((out*b['target_std']+b['target_mean'])[r],truth.expand(2,5,-1,-1)[r]);assert out[~r].eq(0).all()
    n.training_objective(b)['loss'].backward();assert n.backbone.head.head_mu[0].weight.grad.abs().sum()>0
    with pytest.raises(ValueError,match='consecutive'):chord_per_frame(b['positions'],hist.roll(1,1),active)
