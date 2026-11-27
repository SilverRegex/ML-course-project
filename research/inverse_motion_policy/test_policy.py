"""Analytic state-filter and rollout fixtures. These use no development labels."""
import math
import torch
from policy import Policies, pool_runners


def test_masked_pool_is_equivariant_in_defenders_and_invariant_in_runners():
    g=torch.Generator().manual_seed(14)
    defenders=torch.randn(4,5,2,generator=g,dtype=torch.float64)
    r=torch.randn(3,5,2,generator=g,dtype=torch.float64); v=torch.randn(3,5,2,generator=g,dtype=torch.float64)
    mask=torch.ones(3,5,dtype=torch.bool); mask[:,2]=False; mask[0,0]=False
    ordered=pool_runners(defenders,r,v,mask); perm=[2,0,1]; agents=[3,2,0,1]
    r[~mask]=torch.nan;v[~mask]=torch.inf
    actual=pool_runners(defenders[agents],r[perm],v[perm],mask[perm]);
    for a,b in zip(actual,ordered,strict=True):
        torch.testing.assert_close(a,b[agents]); assert not a[:,2].any()


def test_one_observation_matches_bayes_and_skipped_ticks_have_no_gradient():
    model=Policies().double();gen=torch.Generator().manual_seed(11)
    context=torch.randn(1,3,4,2,dtype=torch.float64,generator=gen,requires_grad=True)
    action=torch.randn(1,3,2,dtype=torch.float64,generator=gen,requires_grad=True)
    mask=torch.tensor([[False,True,False]])
    out=model.filter(context.masked_fill(~mask[...,None,None],torch.nan),action.masked_fill(~mask[...,None],torch.nan),mask)
    mu=model.actions(*context[0,1].unbind(0)); sig=model.gains()[-1]
    expected=torch.softmax(-(action[0,1]-mu).square().sum(-1)/(2*sig**2),0)
    torch.testing.assert_close(out['logp'][0].exp(),expected);assert not out['nll'][~mask].any()
    torch.testing.assert_close(out['before'][0,2],.92*expected+.08/3)
    out['nll'].sum().backward()
    assert not context.grad[~mask].any() and not action.grad[~mask].any()
    assert torch.isfinite(model.raw.grad).all() and model.raw.grad.abs().min()>0


def test_predictive_probabilities_use_no_current_or_later_observation():
    m=Policies().double();g=torch.Generator().manual_seed(33)
    c=torch.randn(2,6,4,2,dtype=torch.float64,generator=g); a=torch.randn(2,6,2,dtype=torch.float64,generator=g)
    mask=torch.ones(2,6,dtype=torch.bool);one=m.filter(c,a,mask);a[:,3:]+=25
    other=m.filter(c,a,mask)
    assert torch.equal(one['before'][:,:4],other['before'][:,:4]);assert not torch.allclose(one['logp'],other['logp'])
    blank=m.filter(c,a,~mask);torch.testing.assert_close(blank['logp'],torch.full((2,3),-math.log(3),dtype=torch.float64))


def test_receiver_motion_after_release_affects_only_delayed_pursuit():
    m=Policies().double(); z=torch.zeros(1,2,dtype=torch.float64); past=z.new_zeros(1,2,4,2)
    present=torch.ones(1,2,dtype=torch.bool);p=z.new_zeros(1,8,2);r=z.new_zeros(1,9,2);v=r.clone()
    baseline=m.rollout(z,z,z,past,present,r,v,p);r[:,1:,0]=12.;v[:,1:,0]=3.
    changed=m.rollout(z,z,z,past,present,r,v,p)
    assert torch.equal(baseline[:,:,:3],changed[:,:,:3]);assert torch.equal(baseline[:,[0,2]],changed[:,[0,2]])
    assert changed[0,1,3,0]>0 and changed.norm(dim=-1).max()<1.2
