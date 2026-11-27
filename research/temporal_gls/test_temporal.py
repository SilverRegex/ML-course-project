import numpy as np
import torch
from temporal import estimate, marginal_precision, TemporalLoss, ROLES


def test_empirical_matches_pair_centered_vector_correlation_with_poisoned_padding():
    rng=np.random.default_rng(91);e=rng.normal(size=(250,4,2));e[:,1]+=.8*e[:,0];valid=np.arange(4)<rng.integers(1,5,size=(250,1));e[~valid]=np.nan
    corr,raw,n,_=estimate(e,valid)
    for i in range(4):
        for j in range(4):
            keep=valid[:,i]&valid[:,j]; x=e[keep,i]-e[keep,i].mean(0);y=e[keep,j]-e[keep,j].mean(0)
            np.testing.assert_allclose(raw[i,j],(x*y).sum()/(np.linalg.norm(x)*np.linalg.norm(y)),atol=2e-14)
            assert n[i,j]==keep.sum()
    assert np.linalg.eigvalsh(corr).min()>=.25-1e-14
    np.testing.assert_allclose(np.diag(corr),1)


def test_marginal_inverse_and_padded_loss_gradient():
    r=np.array([[1.,.7,.1],[.7,1.,.6],[.1,.6,1.]])
    for selected in ([0,1],[0,2]):
        p=marginal_precision(r,selected); wrong=np.linalg.inv(r)[np.ix_(selected,selected)];wrong*=2/wrong.trace()
        assert not np.allclose(p,wrong)
    loss=TemporalLoss(dict(zip(ROLES,[r,np.eye(3)])))
    m=torch.tensor([[[2.,1.],[3.,-2.],[float('nan')]*2],[[.3,-1.],[1.,3.],[1.,-1.]]],dtype=torch.float64,requires_grad=True)
    y=torch.zeros_like(m);y[0,2]=float('inf'); mask=torch.tensor([[True,True,False],[True,True,True]])
    scale=torch.tensor([4.,2.]);actual,_=loss(m,y,scale,mask,torch.tensor([0,1]));quad=torch.tensor(0.,dtype=m.dtype)
    for i,sub in enumerate((r[:2,:2],np.eye(3))):
        err=m[i,mask[i]]*scale; a=torch.from_numpy(sub);gain=.5*err.square().sum()+.5*(err*torch.linalg.solve(a,err)).sum()*len(a)/torch.linalg.inv(a).trace();quad+=gain
    expected=quad/10;torch.testing.assert_close(actual,expected);g,=torch.autograd.grad(actual,m,retain_graph=True);g2,=torch.autograd.grad(expected,m)
    torch.testing.assert_close(g,g2);assert torch.count_nonzero(g[~mask])==0
