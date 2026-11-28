"""Counterexamples for units, rotation, padding, and exact unmodified champion control."""
import math

import pytest
import torch
from torch.nn import functional as F

from nfl_champion import ChampionModel
from nfl_leading_objectives import leading_objective
from nfl_motion_frame import MotionFrameModel, directional_nll, release_direction


@pytest.mark.parametrize('dims', (2, 4))
def test_full_physical_gaussian_and_parameter_gradients(dims):
    torch.manual_seed(73)
    m, r = [torch.randn(1, 2, 3, dims, requires_grad=True) for _ in range(2)]
    y = torch.randn_like(m)
    u = torch.tensor([[[.8, .6], [-.6, .8]]])
    scales = torch.tensor([2.7, 1.3, .041, .087])[:dims]
    mask = torch.tensor([[[True, False, True], [False, True, True]]])
    y[~mask] = torch.nan
    val = directional_nll(m, y, r, mask, u, scales)
    terms = []
    for b, p, t in mask.nonzero():
        c, s = u[b, p].double()
        q = torch.stack((torch.stack((c,s)), torch.stack((-s,c))))
        for k in range(0, dims, 2):
            ix = slice(k, k+2)
            sd = scales[ix].double()
            e = (m[b,p,t,ix].double() - y[b,p,t,ix].double()) * sd
            var = F.softplus(r[b,p,t,ix].double()) + .001
            cov = q.T @ torch.diag(sd.square()*var) @ q
            dist = torch.distributions.MultivariateNormal(torch.zeros(2,dtype=torch.double), cov)
            terms.append(-dist.log_prob(e)-math.log(2*math.pi)-sd.log().sum())
    expected = torch.stack(terms).mean() / 2
    torch.testing.assert_close(val.double(), expected, rtol=1e-6, atol=2e-7)
    g = torch.autograd.grad(val, (m,r)); ref = torch.autograd.grad(expected, (m,r))
    for x, z in zip(g,ref,strict=True):
        torch.testing.assert_close(x, z); assert torch.count_nonzero(x[~mask]) == 0


def test_threshold_padding_and_actual_origin_only():
    v = torch.full((1,4,20,2),torch.nan);active = torch.tensor([[True,True,True,False]])
    v[0,:3,-1] = torch.tensor([[0.,.999],[0.,1.],[-3.,4.]])
    direction = release_direction(v, active)
    torch.testing.assert_close(direction, torch.tensor([[[1.,0.],[0.,1.],[-.6,.8],[1.,0.]]]))
    v[0,1,-1,1] = torch.nan
    with pytest.raises(ValueError, match='Nonfinite'):
        release_direction(v,active)


def test_field_control_matches_native_weights_forecast_loss_and_gradient():
    torch.manual_seed(74)
    opts = dict(hidden_dim=16,feature_multiplier=4,decoder_dim=4,heads=2,layers=1,horizon=5)
    ref = ChampionModel(**opts).eval(); control = MotionFrameModel(axes='field', **opts).eval()
    control.load_state_dict(ref.state_dict(), strict=True)
    m = torch.tensor([[True,True,False],[True,False,False]])
    batch = dict(dynamic=torch.randn(2,3,20,10),static=torch.randn(2,3,12),player_mask=m,
                 target_std=torch.tensor([4.,3.]),auxiliary_std=torch.tensor([.3,.4,.02,.03]),
                 target=torch.randn(2,3,5,2),auxiliary_target=torch.randn(2,3,5,4),
                 target_mask=m[:,:,None].expand(-1,-1,5))
    a=ref(batch); b=control.training_objective(batch)['loss']; e=leading_objective(a,batch)['loss']
    assert torch.equal(b,e); b.backward(); e.backward()
    assert all(torch.equal(x.grad,y.grad) for x,y in zip(control.parameters(),ref.parameters(),strict=True))
    for axes in ('field','motion'):
        mod=MotionFrameModel(axes=axes,**opts).eval();mod.load_state_dict(ref.state_dict())
        assert torch.equal(mod({k:batch[k] for k in ('dynamic','static','player_mask')})['mean'],a['mean'])


def test_rotation_reflection_law_in_field_units():
    torch.manual_seed(13)
    scale=torch.tensor([3.,1.7]); m=torch.randn(1,2,4,2); y=torch.randn_like(m); rv=torch.randn_like(m)
    u=torch.tensor([[[.8,.6],[0.,1.]]]);mask=torch.ones(1,2,4,dtype=torch.bool)
    loss=directional_nll(m,y,rv,mask,u,scale)
    for transform in (torch.tensor([[0.,-1.],[1.,0.]]),torch.diag(torch.tensor([-1.,1.]))):
        v=directional_nll((m*scale)@transform.T/scale,(y*scale)@transform.T/scale,rv,mask,u@transform.T,scale)
        torch.testing.assert_close(v,loss)
    # A physical change of direction with the same anisotropic variance generally changes the score.
    assert abs(directional_nll(m,y,rv,mask,u.flip(-1),scale)-loss) > 1e-3
