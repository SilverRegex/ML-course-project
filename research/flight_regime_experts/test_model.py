"""Check factual duration under shifted origins and routing over the complete play."""
import pytest
import torch

from nfl_flight_regime import FlightRegimeExperts, flight_weight


def test_factual_duration_is_shift_invariant():
    duration=torch.tensor([1,8,15,24,40]); shift=torch.tensor([0,6,4,3,8]); moved=duration+shift
    expected=flight_weight(duration,torch.zeros_like(duration),True)
    torch.testing.assert_close(flight_weight(moved,shift,True),expected,rtol=0,atol=0)
    assert torch.all(expected[1:]>expected[:-1]) and expected[2]==.5
    torch.testing.assert_close(flight_weight(moved,shift,False),torch.full((5,),.5))


@pytest.mark.parametrize('horizon,shift',[(0,0),(4,4),(1,-1),(49,1)])
def test_invalid_release_clock_is_rejected(horizon,shift):
    with pytest.raises(ValueError): flight_weight(torch.tensor([horizon]),torch.tensor([shift]),True)


@pytest.mark.parametrize('routed',[True,False])
def test_shared_gate_over_all_players_channels_and_frames(routed):
    torch.manual_seed(21); module=FlightRegimeExperts(routed)
    states=torch.randn(3,4,32,48); horizon=torch.tensor([8,17,38]); shift=torch.tensor([0,2,7]);
    torch.testing.assert_close(module(states,horizon,shift),states,rtol=0,atol=0)
    with torch.no_grad():
        module.experts[0][-1].bias.fill_(-2.);module.experts[1][-1].bias.fill_(3.)
    weight=flight_weight(horizon,shift,routed)[:,None,None,None]
    result=module(states,horizon,shift); torch.testing.assert_close(result,states+(5.*weight-2.))
    result.sum().backward()
    for expert in module.experts: assert (expert[-1].bias.grad>0).all()
