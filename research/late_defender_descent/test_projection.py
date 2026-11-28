import pytest
import torch
from research.late_defender_descent.projection import protect


def test_conflicting_step_has_an_orthogonal_feasible_repair():
    p=torch.tensor([1.,0.]); l=torch.tensor([-1.,2.]); u=torch.tensor([1.,.4]); v,r=protect(p,l,u)
    torch.testing.assert_close(v,torch.tensor([0.,.1],dtype=torch.double),atol=2e-8,rtol=0)
    assert r['active'] and not r['capped'] and abs(r['full_drift'])<1e-15 and abs(r['late_descent']+r['late_gain'])<1e-15


def test_budget_collinearity_and_no_conflict():
    p=torch.tensor([1.,0.]);u=torch.tensor([1.,0.]);v,r=protect(p,torch.tensor([-1.,.1]),u)
    assert r['capped'] and abs(r['ratio']-.5)<1e-15 and r['late_descent']+r['late_gain']<0
    for a,b,c in ((p,-p,u),(p,p,u),(0*p,p,u),(p,-p,0*u),(p,-p,-u)):
        v,r=protect(a,b,c);assert v.count_nonzero()==0 and not r['active']
    with pytest.raises(FloatingPointError): protect(p,torch.tensor([float('nan'),0]),u)
