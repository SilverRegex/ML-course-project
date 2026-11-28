import pytest
import torch
from nfl_release_clock import compose,ReleaseClockModel
from research.motion_goal_factorization.test_model import example


def test_clock_composition_and_anchor_gradients():
    p=torch.tensor([2.,3.,5.,8.,13.]).view(1,1,5,1).repeat(1,1,1,2).requires_grad_();a=torch.tensor([1.,4.,9.,16.,25.]).view(1,1,5,1).repeat(1,1,1,2).requires_grad_();s=torch.tensor([2]);x=compose(p,a,s,True);z=compose(p,a,s,False);assert x[0,0,:,0].tolist()==[2,3,4,7,12] and z[0,0,:,0].tolist()==[2,3,12,19,28]
    x.sum().backward();assert p.grad[0,0,:,0].tolist()==[1,4,0,0,0] and a.grad[0,0,:,1].tolist()==[1,1,1,0,0]
    for clock in (True,False):assert torch.equal(compose(p,a,torch.tensor([0]),clock),a)
    for wrong in (torch.tensor([-1]),torch.tensor([5]),torch.tensor([2.])):
        with pytest.raises(ValueError):compose(p,a,wrong,True)


def test_shared_weights_real_release_mask_and_labels():
    def new(clock):
        torch.manual_seed(9);return ReleaseClockModel(16,horizon=5,decoder_dim=4,feature_multiplier=2,layers=1,heads=2,dropout=0.,clock=clock).eval()
    m,n=new('release'),new('origin'); d=example();d['forecast_shift']=torch.tensor([0,0]);k=d['target_mask'];assert all(torch.equal(v,n.state_dict()[name]) for name,v in m.state_dict().items());torch.testing.assert_close((m(d)['mean']*d['target_std']+d['target_mean'])[k],torch.zeros(k.sum(),2));
    for head in [m.prefix,m.flight]:torch.nn.init.normal_(head.readout[0].weight,std=.1)
    n.load_state_dict(m.state_dict());assert torch.equal(m(d)['mean'],n(d)['mean']);out=m(dict(d,target=object(),target_mask=object()))['mean'];assert torch.equal(m(d)['mean'],out)
    d['forecast_shift']=torch.tensor([2,1]);assert not torch.equal(m(d)['mean'][k],n(d)['mean'][k]);m.training_objective(d)['loss'].backward();assert all(h.readout[0].weight.grad.abs().sum()>0 for h in (m.flight,m.prefix))
    d['target_mask']=k.clone();d['target_mask'][0,0,0]=False
    with pytest.raises(ValueError,match='requests'):m.training_objective(d)
