"""Counterexamples for centering, velocity integration, scoring and the native serving path."""
from pathlib import Path
import os
import sys

allowed=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,allowed[-4:])
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pytest
import torch
from torch import nn

from model import PathHead,RolePathModel,integrate,objective,player_energy


@pytest.fixture
def example():
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(17)
        inputs=dict(dynamic=torch.randn(2,3,20,10),static=torch.randn(2,3,12),
                    player_mask=torch.tensor([[True,True,False],[True,True,True]]),
                    history_mask=torch.ones(2,20,dtype=torch.bool),requested_player_mask=torch.tensor([[True,True,False],[False,True,False]]),
                    forecast_horizon=torch.tensor([3,1]),target_mean=torch.tensor([.35,-.1]),target_std=torch.tensor([1.6,2.8]))
        mean=torch.randn(2,3,5,2,requires_grad=True)
    return inputs,mean


def test_integrated_velocity_units_origin_endpoint_and_derivative():
    v=torch.tensor([[[[1.,-.5],[2.,1.],[3.,0.],[-1.,2.]]]],dtype=torch.double)
    h=torch.tensor([20]);endpoint=integrate(v,h,torch.tensor([0,20,21]))
    torch.testing.assert_close(endpoint[:,:,0],torch.zeros_like(endpoint[:,:,0]))
    torch.testing.assert_close(endpoint[:,:,1],2*v.mean(2))
    torch.testing.assert_close(endpoint[:,:,1],endpoint[:,:,2])
    # Differentiate in seconds at the requested horizon's midpoint.
    f=torch.tensor([10.-1e-4,10.+1e-4],dtype=torch.double)
    actual=(integrate(v,h,f)[:,:,1]-integrate(v,h,f)[:,:,0])/(2e-5)
    expected=(v*torch.tensor([1,3,3,1],dtype=torch.double)[None,None,:,None]/8).sum(2)
    torch.testing.assert_close(actual,expected,rtol=1e-9,atol=1e-9)


def test_initial_diversity_and_nonuniform_probabilities_still_center(example):
    obs,mean=example;head=PathHead();initial=head(mean,obs)
    assert initial.paths[0,:,0].unique(dim=0).shape[0]==4
    torch.testing.assert_close(initial.probabilities,torch.full_like(initial.probabilities,.25))
    with torch.no_grad():
        head.logits.bias.copy_(torch.tensor([-3.,-1.,.4,2.]));head.logits.weight[:,0]=torch.tensor([1.,2.,-1.,-.3])
        head.velocities.weight.fill_(.23)
    out=head(mean,obs);p=out.probabilities
    assert not torch.equal(p[0],p[1]) and p[0,-1]>.5
    # Merely subtracting the uniform mean would give the wrong served forecast.
    assert out.offsets.mean(1).abs().max()>.01
    torch.testing.assert_close((p[:,:,None,None]*out.velocity).sum(1),torch.zeros_like(out.velocity[:,0]),atol=1e-12,rtol=0)
    torch.testing.assert_close((p[:,:,None,None]*out.paths).sum(1),out.center,atol=1e-12,rtol=0)
    assert out.velocity.abs().max()<=8 and torch.count_nonzero(out.offsets.masked_select(~out.mask[:,None,:,None]))==0


def test_exact_energy_with_unequal_horizons_and_padding():
    p=torch.tensor([[.2,.1,.3,.4],[.9,.05,.03,.02]],dtype=torch.double)
    y=torch.tensor([[[2.,0.],[float('nan'),float('inf')]],[[1.,-1.],[2.,3.]]],dtype=torch.double)
    m=torch.tensor([[True,False],[True,True]])
    paths=torch.arange(32,dtype=torch.double).reshape(2,4,2,2)/5
    paths=paths.masked_fill(~m[:,None,:,None],float('nan')).requires_grad_();l=p.log().requires_grad_()
    expected=[]
    for i in range(2):
        v=paths.detach()[i,:,m[i]].reshape(4,-1);t=y[i,m[i]].flatten();dist=lambda a,b:torch.linalg.vector_norm(a-b)/t.numel()**.5
        fit=sum(p[i,k]*dist(v[k],t) for k in range(4))
        diversity=sum(p[i,k]*p[i,j]*dist(v[k],v[j]) for k in range(4) for j in range(k))
        expected.append(fit-diversity)
    energy=player_energy(paths,l,y,m);torch.testing.assert_close(energy,(expected[0]+2*expected[1])/3)
    assert not torch.isclose(energy,torch.stack(expected).mean())
    pg,lg=torch.autograd.grad(energy,(paths,l));assert torch.isfinite(pg).all() and torch.isfinite(lg).all()
    assert not pg.masked_select(~m[:,None,:,None]).any() and lg.abs().sum()>0
    broken=y.clone();broken[0,0,0]=torch.nan
    with pytest.raises(ValueError,match='Nonfinite'):player_energy(paths,l,broken,m)


def test_degenerate_distribution_has_finite_gradients_and_diversity_changes_score():
    y=torch.tensor([[[1.,0.]],[[-1.,0.]]],dtype=torch.double);mask=torch.ones(2,1,dtype=torch.bool)
    logits=torch.zeros(2,4,dtype=torch.double,requires_grad=True)
    collapsed=torch.zeros(2,4,1,2,dtype=torch.double,requires_grad=True)
    split=collapsed.detach().clone();split[:,:2,:,0]=1;split[:,2:,:,0]=-1;split.requires_grad_()
    assert torch.equal(split.mean(1),collapsed.mean(1))
    a=player_energy(collapsed,logits,y,mask);b=player_energy(split,logits,y,mask)
    assert b<a
    for value,x in [(a,collapsed),(b,split)]:
        grads=torch.autograd.grad(value,(x,logits));assert all(g.isfinite().all() for g in grads)
    zero=player_energy(collapsed,logits,torch.zeros_like(y),mask)
    assert zero==0 and all(g.isfinite().all() for g in torch.autograd.grad(zero,(collapsed,logits)))


def test_mask_poison_and_native_vs_energy_gradient_routing(example):
    obs,mean=example;head=PathHead();mask=obs['requested_player_mask'][...,None] & (torch.arange(5)<obs['forecast_horizon'][:,None,None])
    poisoned=mean.detach().masked_fill(~mask[...,None],float('nan')).requires_grad_();obs['static'][~obs['requested_player_mask']]=torch.nan
    out=head(poisoned,obs);target=torch.full_like(mean,3.).masked_fill(~mask[...,None],torch.nan)
    a=objective(out,target,mask,'energy_end_to_end');g=torch.autograd.grad(a,(poisoned,head.logits.bias,head.velocities.bias),retain_graph=True)
    assert all(v.isfinite().all() and v.abs().sum()>0 for v in g) and not g[0].masked_select(~mask[...,None]).any()
    mse=objective(out,target,mask,'mean_mse');m=torch.autograd.grad(mse,(poisoned,head.logits.bias),allow_unused=True)
    assert m[0].isfinite().all() and m[0].abs().sum()>0 and m[1] is None
    mismatch=mask.clone();mismatch[0,0,0]=False
    with pytest.raises(ValueError,match='support'):objective(out,target,mismatch,'energy_end_to_end')


def test_native_entry_point_skips_distribution_and_reads_only_observations(example):
    obs,mean=example
    class Role(nn.Module):
        def __init__(self):super().__init__();self.calls=0
        def forward(self,data):
            self.calls+=1;assert 'target' not in data and 'target_mask' not in data
            return {'mean':mean}
    model=RolePathModel(Role());calls=[];hook=model.head.register_forward_hook(lambda *_:calls.append(1))
    point=model(obs)['mean'];assert model.role.calls==1 and not calls and torch.equal(point,mean)
    out=model.distribution(obs);hook.remove();assert model.role.calls==2 and calls==[1]
    yard_mean=(point.double()*obs['target_std']+obs['target_mean'])[out.requested]
    torch.testing.assert_close(out.center[out.mask],yard_mean[out.mask],atol=0,rtol=0)


def test_global_atom_relabel_and_translation_invariance(example):
    obs,mean=example;head=PathHead();d=head(mean,obs);p=d.paths.detach();l=d.logits.detach();y=d.center.detach()+.7
    baseline=player_energy(p,l,y,d.mask);perm=[2,0,3,1];shift=torch.tensor([-50.,91.],dtype=torch.double)
    other=player_energy(p[:,perm]+shift,l[:,perm],y+shift,d.mask)
    torch.testing.assert_close(other,baseline,rtol=1e-12,atol=1e-12)
