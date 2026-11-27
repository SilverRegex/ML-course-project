import torch
from nfl_scene_risk import SceneRiskModel, scene_huber
from nfl_robust_losses import temporal_huber_loss


def test_quadratic_identity_and_masked_gradient():
    rng=torch.Generator().manual_seed(52); e=torch.randn((4,6,7,2),generator=rng,dtype=torch.double)*.04
    valid=torch.rand((4,6,7),generator=rng)>.35;valid[0,:,3]=False; valid[1]=False
    e=e.masked_fill(~valid[...,None],float('nan')).requires_grad_(); y=torch.zeros_like(e).masked_fill(~valid[...,None],float('inf'))
    mu=torch.tensor([.3,.1],dtype=torch.double); sd=torch.tensor([1.2,1.7],dtype=torch.double)
    a=scene_huber(e,y,valid,mu,sd); b=temporal_huber_loss(e,y,valid,mu,sd,delta_yards=.5,time_decay=.03)
    ga,=torch.autograd.grad(a,e,retain_graph=True);gb,=torch.autograd.grad(b,e)
    torch.testing.assert_close(a,b,rtol=1e-12,atol=1e-15);torch.testing.assert_close(ga,gb,rtol=1e-12,atol=1e-15)
    assert torch.isfinite(ga).all() and not ga[~valid].any()


def test_common_movement_singletons_and_relative_cuts():
    e=torch.tensor([[[[3.,0.]],[[0.,0.]],[[0.,0.]]]],dtype=torch.double);y=torch.zeros_like(e); v=torch.ones(e.shape[:-1],dtype=torch.bool);mu=torch.zeros(2);sd=torch.ones(2)
    loss=lambda x,mask:scene_huber(x,torch.zeros_like(x),mask,mu,sd)
    hub=lambda x,mask:temporal_huber_loss(x,torch.zeros_like(x),mask,mu,sd,delta_yards=.5,time_decay=.03)
    manual=(3*.375+.875+2*.375)/6
    assert loss(e,v).item()==manual and loss(e,v)>hub(e,v)
    assert loss(e[:,:1],v[:,:1]).item()==hub(e[:,:1],v[:,:1]).item()
    assert loss(e[:,[2,0,1]],v)==loss(e,v)
    cohort=e[:,:1].expand_as(e);assert loss(cohort,v)==hub(cohort,v)
    torch.testing.assert_close(loss(torch.cat([cohort,e]),v.repeat(2,1,1)),(loss(cohort,v)+loss(e,v))/2)


def test_identical_initialization_and_inference():
    from research.scene_relative_risk.fixtures import tiny_batch
    kw=dict(hidden_dim=8,adapter_dim=4,feature_multiplier=2,decoder_dim=4,layers=1,heads=2,dropout=0)
    torch.manual_seed(3);a=SceneRiskModel(risk='split',**kw).eval();torch.manual_seed(3);b=SceneRiskModel(risk='ordinary',**kw).eval()
    t=tiny_batch();assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items());assert torch.equal(a(t)['mean'],b(t)['mean'])
