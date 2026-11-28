"""Constrain an AdamW descent displacement in ordinary parameter coordinates."""
import torch


def protect(point, late, step):
    """Return a float64 correction to add to step=before-after, plus its diagnostics."""
    if point.ndim != 1 or not (point.shape == late.shape == step.shape) or not point.numel():
        raise ValueError('Need three nonempty parameter vectors of the same shape')
    p, l, u = point.double(), late.double(), step.double()
    if not all(torch.isfinite(x).all() for x in (p,l,u)):
        raise FloatingPointError('Nonfinite optimizer displacement or gradient')
    lu, pu, pp, ll, uu = (float(torch.dot(a,b)) for a,b in [(l,u),(p,u),(p,p),(l,l),(u,u)])
    extra = torch.zeros_like(u); capped=False
    if lu < 0 and pp > 0 and uu > 0:
        q = l - (torch.dot(p,l)/pp)*p
        length = float(torch.linalg.vector_norm(q))
        if length > 1e-7 * ll**.5:
            ideal = -lu/length; cap = .5*uu**.5; capped = ideal > cap
            extra = q * (min(ideal,cap)/length)
    g = float(torch.dot(l,extra)); drift=float(torch.dot(p,extra)); ratio=float(torch.linalg.vector_norm(extra))/(uu**.5 or 1.)
    if not (g >= -1e-13 and ratio <= .50000001 and abs(drift) <= 1e-11*(1+(pp*uu)**.5)):
        raise ArithmeticError('Correction failed the descent invariants')
    return extra, dict(conflict=lu<0,active=ratio>0,capped=capped,ratio=ratio,full_descent=pu,late_descent=lu,late_gain=g,full_drift=drift)
