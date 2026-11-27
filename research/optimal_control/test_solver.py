"""Independent dense residual stacking in physical coordinates and gradient checks."""
import numpy as np
import pytest
import torch
from solver import solve, Decoder


def dense(goals,endpoint,w,v,a):
    H=len(goals); t=.1*np.arange(1,H+1)[:,None]; d=np.exp(-t/.35)
    # Append the three fixed historic positions to the free sequence. np.diff
    # supplies all derivative stencils, including their known boundary terms.
    def residual(x):
        history=np.vstack([-.2*v+.01*a,-.1*v,np.zeros(2),x]); gain=w[0]+(w[1]-w[0])*t/t[-1]
        blocks=[np.sqrt(gain)*(x-goals), np.sqrt(w[2])*(np.diff(history,axis=0)[-H:]-.1*(v+.35*a*(1-d))),
                np.sqrt(w[3])*(np.diff(history,n=2,axis=0)[-H:]-.01*a*d),np.sqrt(w[4])*np.diff(history,n=3,axis=0),np.sqrt(w[5])*(x[-1:]-endpoint)]
        return np.concatenate(blocks).ravel()
    zero=np.zeros_like(goals); b=residual(zero); mat=np.stack([residual(u.reshape(H,2))-b for u in np.eye(2*H)],axis=1)
    return np.linalg.lstsq(mat,-b,rcond=None)[0].reshape(H,2)


def inputs():
    g=torch.Generator().manual_seed(62); rand=lambda *s: torch.randn(s,dtype=torch.float64,generator=g)
    h=torch.tensor([1,2,7,11,48]); return rand(5,48,2),rand(5,2),rand(5,6).exp(),rand(5,2),rand(5,2),h


def test_dense_reference_and_poisoned_suffix():
    goal,e,w,v,a,h=inputs(); valid=torch.arange(48)[None,:]<h[:,None]
    p=solve(goal.masked_fill(~valid[:,:,None],float('nan')),e,w,v,a,h)
    for i,n in enumerate(h):
        ref=dense(goal[i,:n].numpy(),e[i].numpy(),w[i].numpy(),v[i].numpy(),a[i].numpy())
        np.testing.assert_allclose(p[i,:n],ref,atol=2e-12,rtol=1e-11)
    assert p[~valid].count_nonzero()==0


def test_gradients_and_mask():
    goal,e,w,v,a,h=inputs(); vals=tuple(x[:2].clone().requires_grad_() for x in (goal[:,:4],e,w,v,a)); n=torch.tensor([1,4]);
    assert torch.autograd.gradcheck(lambda *args:solve(*args,n),vals,atol=2e-6,rtol=1e-4)
    solve(*vals,n).square().sum().backward()
    assert vals[0].grad[0,1:].count_nonzero()==0
    assert all(torch.isfinite(x.grad).all() for x in vals)


def test_inertia_and_terminal_competition():
    g,e,w,v,a,h=inputs(); t=.1*torch.arange(1,49,dtype=g.dtype)[None,:,None]; g=t*v[:,None]; e=g[torch.arange(5),h-1]; valid=torch.arange(48)[None,:]<h[:,None]
    p=solve(g,e,w,v,0*a,h); torch.testing.assert_close(p[valid],g[valid],atol=2e-12,rtol=1e-12)
    target=e+3; p=solve(g,target,w,v,0*a,h); stronger=w.clone(); stronger[:,-1]*=10
    q=solve(g,target,stronger,v,0*a,h); ix=torch.arange(5)
    assert ((q[ix,h-1]-target).norm(dim=1)<(p[ix,h-1]-target).norm(dim=1)).all()


@pytest.mark.parametrize('arm',['direct','solver'])
def test_head_autograd_full_output(arm):
    g,e,w,v,a,h=inputs(); torch.random.default_generator.manual_seed(13); head=Decoder(19,arm).double(); pred=head(torch.randn(5,19,dtype=torch.float64),g,h,v,a)
    pred.square().sum().backward(); assert head.net[-1].weight.grad.norm(dim=1).min()>0
    assert all(torch.isfinite(p.grad).all() for p in head.parameters())
