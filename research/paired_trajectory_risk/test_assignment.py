import numpy as np
import torch
from study import contrast,blocks


def test_explicit_two_assignment_costs_and_physical_shift_invariance():
    rng=torch.Generator().manual_seed(4);y=torch.randn(4,5,2,generator=rng,dtype=torch.double);pt=torch.randn(4,5,2,generator=rng,dtype=torch.double,requires_grad=True);h=torch.tensor([4,4,3,1]);ids=np.array([0]);js=np.array([1]);got,_,n=contrast(pt,y,h,ids,js);base=pt[:2,:4];actual=y[:2,:4];c=((base-actual)**2).mean();w=((base-actual.flip(0))**2).mean();expected=torch.nn.functional.softplus((c-w)/.25)*8/12;torch.testing.assert_close(got,expected)
    gp,=torch.autograd.grad(got,pt,retain_graph=True);other,=torch.autograd.grad(expected,pt);torch.testing.assert_close(gp,other);assert n==8 and not gp[2:].any() and not gp[:,4:].any();torch.testing.assert_close(got,contrast(pt+3,y+3,h,js,ids)[0]);eq,_,_=contrast(pt,y[:1].expand_as(y),h,ids,js);assert not torch.autograd.grad(eq,pt)[0].any()


def test_all_real_donors_share_minibatches():
    n=519;donor=np.arange(n);donor[:518]=np.arange(518)[::-1];bt=list(blocks(donor,1));assert sorted(np.concatenate(bt))==list(range(n));assert all(len(b)<=256 and set(donor[b])==set(b) for b in bt)
