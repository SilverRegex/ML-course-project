"""Exact discrete support provides an independent value and autograd reference."""
from itertools import product
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from product import product_energy


def exact(x,l,y,m):
    sums=[];counts=[]
    for a,logit,truth,mask in zip(x,l,y,m,strict=True):
        idx=torch.tensor(list(product(range(a.shape[0]),repeat=len(truth))))
        p=logit.softmax(0); weights=p[idx].prod(1); p_ix=torch.arange(len(truth))
        paths=a[idx,p_ix][:,mask].flatten(1); t=truth[mask].flatten(); n=len(t)
        observed=(weights*torch.linalg.vector_norm(paths-t,dim=-1)).sum()
        repulsion=(weights[:,None]*weights[None,:]*torch.linalg.vector_norm(paths[:,None]-paths[None,:],dim=-1)).sum()
        sums.append((observed-.5*repulsion)*n**.5);counts.append(n)
    return sum(sums)/sum(counts)


@pytest.mark.parametrize('players,scale',[(1,1.),(2,1e-5),(3,20.)])
def test_values_and_gradients(players,scale):
    gen=torch.Generator().manual_seed(17); shape=(2,4,players,5,2)
    x=(torch.randn(shape,generator=gen,dtype=torch.double)*scale).requires_grad_(); logits=torch.randn(2,4,generator=gen,dtype=torch.double,requires_grad=True)
    truth=torch.randn(shape[0],*shape[2:],generator=gen,dtype=torch.double)*scale
    mask=torch.ones(truth.shape[:-1],dtype=torch.bool);mask[0,0,-3:]=False
    if players>1:mask[1,-1]=False
    a=product_energy(x,logits,truth,mask); b=exact(x,logits,truth,mask)
    torch.testing.assert_close(a,b,rtol=2e-7,atol=1e-12*scale)
    ga=torch.autograd.grad(a,(x,logits),retain_graph=True);gb=torch.autograd.grad(b,(x,logits))
    torch.testing.assert_close(ga[0],gb[0],rtol=4e-5,atol=3e-8)
    torch.testing.assert_close(ga[1],gb[1],rtol=1e-5,atol=2e-7*scale)
    assert (ga[0].masked_select(~mask[:,None,:,:,None])==0).all()
    order=[2,3,1,0]; xperm=x[:,order].flip((2,)).masked_fill(~mask.flip((1,))[:,None,:,:,None],float('nan'))
    torch.testing.assert_close(a,product_energy(xperm,logits[:,order],truth.flip((1,)),mask.flip((1,))),rtol=1e-11,atol=1e-14)


def test_coincident_atoms_have_zero_cost_and_no_gradient():
    x=torch.zeros(2,4,3,4,2,dtype=torch.double,requires_grad=True);l=torch.tensor([[10.,-10.,0.,0.],[1.,2.,3.,4.]],requires_grad=True,dtype=torch.double)
    score=product_energy(x,l,x[:,0].detach(),torch.ones((2,3,4),dtype=torch.bool));g=torch.autograd.grad(score,(x,l));assert abs(score.item())<1e-16
    assert g[0].abs().max()==0 and g[1].abs().max()<1e-16


def test_product_law_does_not_force_other_players_to_choose_the_same_index():
    # Two players, each either +1 or -1; target has opposite signs. Permuting
    # modes of just one player leaves both marginal and product laws unchanged.
    x=torch.tensor([[[[[1.,0.]],[[1.,0.]]],[[[-1.,0.]],[[-1.,0.]]]]],dtype=torch.double)
    y=x[:,0].clone();y[:,1]*=-1; mask=torch.ones((1,2,1),dtype=torch.bool); l=torch.zeros((1,2),dtype=torch.double)
    z=x.clone();z[:,:,1]=z[:,:,1].flip(1)
    torch.testing.assert_close(product_energy(x,l,y,mask),product_energy(z,l,y,mask),rtol=1e-12,atol=1e-13)
    torch.testing.assert_close(product_energy(x,l,y,mask),exact(x,l,y,mask),rtol=2e-7,atol=1e-10)
