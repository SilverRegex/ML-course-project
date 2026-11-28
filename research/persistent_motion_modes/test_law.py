import itertools
import torch
from research.persistent_motion_modes.model import MotionLaw,mean_path,log_likelihood


def enumerate_paths(logits,mu,y,rho):
    h=len(y); p=logits.softmax(-1); trans=rho*torch.eye(len(p))+(1-rho)*p[None,:]; inc=torch.diff(y,dim=0,prepend=torch.zeros_like(y[:1])); vals=[]
    for s in itertools.product(range(len(p)),repeat=h):
        logw=p[s[0]].log()+sum(trans[a,b].log() for a,b in zip(s,s[1:]))
        for t,mode in enumerate(s):logw=logw+torch.distributions.Normal(mu[t,mode],.015+.008*(t+1)).log_prob(inc[t]).sum()
        vals.append(logw)
    return torch.logsumexp(torch.stack(vals),0)


def test_enumerated_scores_gradients_and_relabeling():
    torch.manual_seed(8);l=torch.randn(1,3,dtype=torch.double,requires_grad=True);m=(.04*torch.randn(1,4,3,2,dtype=torch.double)).requires_grad_();y=.03*torch.randn(1,4,2,dtype=torch.double);h=torch.tensor([4]); perm=[2,0,1]
    for rho in (0.,.85):
        v=log_likelihood(l,m,y,h,rho).sum();ref=enumerate_paths(l[0],m[0],y[0],rho);torch.testing.assert_close(v,ref,atol=2e-8,rtol=1e-8)
        for a,b in zip(torch.autograd.grad(v,(l,m)),torch.autograd.grad(ref,(l,m))):torch.testing.assert_close(a,b,rtol=5e-7,atol=1e-7)
        torch.testing.assert_close(v,log_likelihood(l[:,perm],m[:,:,perm],y,h,rho).sum())


def test_stationary_mean_padding_and_initial_path():
    head=MotionLaw(torch.zeros(7),torch.ones(7));x=torch.randn(2,7);h=torch.tensor([1,4]);l,m=head(x,h);p=mean_path(l,m);assert not p.count_nonzero();y=torch.zeros_like(p);y[0,1:]=float('nan');m=m.clone();m[0,1:]=float('nan')
    for rho in (0.,.85):
        score=log_likelihood(l,m,y,h,rho);assert score.isfinite().all();torch.testing.assert_close(score[:1],log_likelihood(l[:1],m[:1,:1],y[:1,:1],h[:1],rho));g=torch.autograd.grad(score.sum(),head.readout.weight,retain_graph=True)[0];assert g.isfinite().all()
    q=torch.tensor([.12,.39,.06,.43],dtype=torch.double);A=.85*torch.eye(4,dtype=q.dtype)+.15*q[None];torch.testing.assert_close(q@A,q)
