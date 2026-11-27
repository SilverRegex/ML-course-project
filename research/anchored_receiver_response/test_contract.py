"""Observation-only role selection, physical origin and identity after transplant."""
import pytest
import torch
from experiment import ResponseHead, release
from score import apply_delta


def fixture():
    roles=torch.tensor([[0,3,1],[3,0,2]])
    sta=torch.zeros(2,3,12);sta[...,:4]=torch.nn.functional.one_hot(roles,4)
    hist=torch.zeros(2,20,dtype=torch.bool); hist[:,[4,8]]=True
    xy=torch.full((2,3,20,2),torch.nan); vel=xy.clone()
    xy[:,:,4]=100.; vel[:,:,4]=12.
    xy[:,:,8]=torch.tensor([[4.,7.],[8.,12.],[2.,60.]])
    vel[:,:,8]=torch.tensor([[1.,-.5],[1.,-.25],[3.,-2.]])
    obs=dict(static=sta,positions=xy,velocities=vel,ball=torch.tensor([[5.,65.],[10.,20.]]),
             history_mask=hist,player_mask=torch.ones(2,3,dtype=torch.bool),
             requested_player_mask=torch.tensor([[True,False,True],[False,True,False]]),
             forecast_horizon=torch.tensor([7,1]),target_mean=torch.tensor([1.3,-2.4]),target_std=torch.tensor([2.,.75]))
    proposal=torch.randn(2,3,48,2,generator=torch.Generator().manual_seed(24))
    return obs,proposal


def test_trained_response_units_role_lookup_padding_missing_receiver_and_requests():
    obs,mu=fixture(); x=release(dict(obs,target=object(),target_mask=object()),mu)
    assert x['ri'].tolist()==[2,0] and x['present'].tolist()==[True,False]
    assert (x['di'].tolist(),x['dp'].tolist())==([0],[0])
    torch.testing.assert_close(x['gap'],torch.tensor([[-2.,53.]]))
    torch.testing.assert_close(x['relative_v'],torch.tensor([[2.,-1.5]]))
    head=ResponseHead('alternatives').eval()
    with torch.no_grad():
        head.response[-1].bias.copy_(torch.tensor([.25,-.5]).atanh())
        out=head(x); pred=apply_delta(mu,x,out['delta'],obs['target_std'])
    phys=(pred-mu)*obs['target_std']; expected=torch.zeros_like(phys)
    expected[0,0,:7]=torch.arange(1,8)[:,None]*.1*torch.tensor([.5,-1.])
    torch.testing.assert_close(phys,expected,atol=1e-6,rtol=1e-5)
    assert torch.equal(pred[1],mu[1]) and torch.equal(pred[0,2],mu[0,2]); assert torch.equal(pred[0,0,7:],mu[0,0,7:])
    # Repeat with every scene missing its receiver. The empty packed defender
    # batch must still produce exact identity, including the nonzero learned bias.
    obs['static'][0,2,:4]=0
    empty=release(obs,mu);z=head(empty)['delta'];assert z.numel()==0
    assert torch.equal(apply_delta(mu,empty,z,obs['target_std']),mu)


def test_anchor_centering_and_collapsed_route_response_equivalence():
    obs,mu=fixture();x=release(obs,mu);head=ResponseHead('alternatives').eval()
    h=torch.tensor([7]); t=torch.arange(8).float()*.1; base=t[None,:,None]*torch.tensor([[[2.,-1.]]])
    with torch.no_grad():
        paths,_,_,weights=head._receiver_paths(base,torch.ones(1,2),torch.ones(1,2),h,t)
        assert torch.equal(paths[:,:,0],torch.zeros_like(paths[:,:,0]))
        torch.testing.assert_close((weights[:,:,None,None]*paths).sum(1),base)
        head.response[-1].bias.fill_(.5)
        corr=head._defender_response(paths,base[:,None],torch.zeros(1,1,2),torch.ones(1,1,2),t)
        assert torch.count_nonzero(corr[...,0,:])==0
        head.route_velocity.weight.zero_();head.route_velocity.bias.zero_()
        torch.testing.assert_close(head(x)['delta'],head(x,collapse=True)['delta'],atol=2e-6,rtol=1e-5)


def test_ambiguous_and_invalid_requests_fail():
    obs,mu=fixture()
    with pytest.raises(ValueError): release(dict(obs,forecast_horizon=torch.tensor([0,49])),mu)
    obs['static'][0,1,1]=1
    with pytest.raises(ValueError,match='Ambiguous'): release(obs,mu)
