"""Independent analytic gradient audit, including missing/padded supervision."""
import math
import torch
from pilot import ARMS, HERE, OUT, cpu, primary, check, save, gaussian_rows


def main():
    cpu();results={}
    receiver=torch.tensor([False,True,True]);mask=torch.tensor([[True,True,False],[True,False,False],[True,True,False]])
    for arm,gn_roles in zip(ARMS,(set(),{False,True},{True},{False}),strict=True):
        y=torch.zeros(3,3,2,dtype=torch.float64).masked_fill(~mask[...,None],torch.nan).requires_grad_()
        pred=torch.tensor([.375,-1.5],dtype=torch.float64).expand_as(y).clone().masked_fill(~mask[...,None],torch.nan).requires_grad_()
        scale=torch.tensor([2.,4.],dtype=torch.float64);k=.19;D=17.;raw=torch.zeros_like(pred).masked_fill(~mask[...,None],torch.nan).requires_grad_()
        g=(torch.tensor([bool(r) in gn_roles for r in receiver])[:,None] & mask); h=mask & ~g
        r=primary(arm,pred,raw,y,receiver,mask,scale,k,D);r.backward(); w=torch.exp(-.03*torch.arange(3,dtype=torch.float64)).expand_as(mask);v=(math.log(2)+.001)*scale**2
        expected=torch.zeros_like(y);expected[h]=pred.detach()[h].clamp(-.5,.5)*w[h][:,None]/D;expected[g]=k*pred.detach()[g]/v*w[g][:,None]/D
        vargrad=torch.zeros_like(y);vargrad[g]=k*.5*(1/v-pred.detach()[g].square()/v.square())*.5*scale.square()*w[g][:,None]/D
        gd=torch.zeros_like(y) if raw.grad is None else raw.grad
        assert torch.equal(gaussian_rows(arm,receiver)[:,None]&mask,g)
        torch.testing.assert_close(pred.grad,expected,rtol=1e-13,atol=1e-15);torch.testing.assert_close(y.grad,-expected,rtol=1e-13,atol=1e-15)
        torch.testing.assert_close(gd,vargrad,rtol=1e-13,atol=1e-15)
        check(not gd[~g].any() and not pred.grad[~mask].any() and (pred.grad[mask].abs()>0).all(),'Gradient leakage or missing means')
        if arm=='all_huber':assert raw.grad is None
        results[arm]=dict(gaussian_role_frames=int(g.sum()),huber_role_frames=int(h.sum()),max_mean_gradient_error=float((pred.grad-expected).abs().max()),max_variance_gradient_error=float((gd-vargrad).abs().max()),none_variance_grad=raw.grad is None)
    save(OUT/'gradient_checks.json',results);print(results)
if __name__=='__main__':main()
