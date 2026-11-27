import numpy as np
import torch

from model import Head, K, axes, knots, weights


def test_local_motion_chart_and_short_irregular_horizons():
    velocity=np.array([[0.,2.],[-2.,0.],[0.,.1]])
    R=axes(velocity);np.testing.assert_allclose(R.transpose(0,2,1)@R,np.broadcast_to(np.eye(2),(3,2,2)))
    np.testing.assert_allclose(np.einsum('bi,bij->bj',velocity,R),[[2,0],[2,0],[0,.1]])
    h=np.array([1,7]);t=np.r_[1.,np.arange(1,8)];pts=t[:,None]*np.array([[3.,-2.]])
    anchor=knots(pts,np.array([0,1]),h);expected=h[:,None,None]*np.arange(1,5)[None,:,None]/4.*[3.,-2.]
    np.testing.assert_allclose(anchor,expected);basis=weights(t,np.repeat(h,h)).numpy()
    np.testing.assert_allclose(np.einsum('rk,rkc->rc',basis,anchor[np.repeat(np.arange(2),h)]),pts,atol=5e-7)


def test_reported_mean_is_conditional_mixture_and_initially_anchors_parent():
    torch.manual_seed(37);net=Head(torch.zeros(5),torch.ones(5));x=torch.randn(3,5);centers=torch.randn(3,K,8);lp=torch.randn(3,K)
    a,c,l=net(x,centers,lp);assert torch.all(a==0);torch.testing.assert_close(a,(l.softmax(1)[...,None,None]*c).sum(1),atol=5e-7,rtol=1e-6)
    with torch.no_grad():net.final.weight.normal_(0,.2)
    a,c,l=net(x,centers,lp);torch.testing.assert_close(a,(l.softmax(1)[...,None,None]*c).sum(1),atol=5e-7,rtol=1e-6)
