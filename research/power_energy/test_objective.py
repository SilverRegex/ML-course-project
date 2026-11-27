import numpy as np
import pytest
import torch

from objective import energy


@pytest.mark.parametrize('beta', [1.,1.5,2.])
def test_weighted_finite_distribution_and_exact_endpoints(beta):
    rng=np.random.default_rng(81); x=torch.tensor(rng.normal(size=(2,4,3,5,2)),requires_grad=True)
    y=torch.tensor(rng.normal(size=(2,3,5,2))); l=torch.tensor(rng.normal(size=(2,4)),requires_grad=True)
    mask=torch.arange(5)<torch.tensor([[1,5,0],[2,0,4]])[...,None]; p=l.detach().softmax(-1).numpy(); expected=0.;m=0
    for b in range(2):
        for s in range(3):
            h=int(mask[b,s].sum());
            if not h: continue
            atoms=x.detach().numpy()[b,:,s,:h].reshape(4,-1); target=y.numpy()[b,s,:h].ravel(); n=2*h
            dist=lambda a,b:np.mean((a-b)**2,axis=-1)**(beta/2)
            expected+=n*(p[b]@dist(atoms,target)-.5*p[b]@dist(atoms[:,None],atoms[None,:])@p[b]);m+=n
    f=energy(x.masked_fill(~mask[:,None,:,:,None],torch.nan),l,y.masked_fill(~mask[...,None],torch.nan),mask,beta)
    assert f.item()==pytest.approx(expected/m,abs=1e-13)
    if beta==2:
        mean=(x*l.softmax(-1)[:,:,None,None,None]).sum(1);mse=(mean[mask]-y[mask]).square().mean()
        for a,b in zip(torch.autograd.grad(f,(x,l),retain_graph=True),torch.autograd.grad(mse,(x,l))):torch.testing.assert_close(a,b,atol=1e-13,rtol=0)
    dx,=torch.autograd.grad(f,x);assert dx.isfinite().all() and dx.masked_select(~mask[:,None,:,:,None]).eq(0).all()


def test_coincident_atoms_and_exact_fit_have_finite_zero_gradient():
    x=torch.zeros(1,4,1,3,2,requires_grad=True); l=torch.zeros(1,4,requires_grad=True)
    f=energy(x,l,torch.zeros(1,1,3,2),torch.ones(1,1,3,dtype=torch.bool));g=torch.autograd.grad(f,(x,l))
    assert f.item()==0 and all(v.eq(0).all() for v in g)
