"""Scene energy when player paths choose independent categorical indices at release."""
import math

import numpy as np
import torch

# t=exp(2*u). Integrate in log time so different trajectory scales are covered.
# Sixteen Gauss-Legendre nodes on each interval keep the rule fixed during fitting.
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(16)
_EDGES = np.linspace(-12., 24., 19)
_U = ((_EDGES[:-1,None]+_EDGES[1:,None])/2 + np.diff(_EDGES)[:,None]*_NODES/2).ravel()
_T = torch.tensor(np.exp(2*_U), dtype=torch.float64)
_W = torch.tensor((np.diff(_EDGES)[:,None]*_WEIGHTS/2).ravel()*np.exp(-_U)/math.sqrt(math.pi), dtype=torch.float64)


def expected_norm(squared, mass):
    """E sqrt(sum_p D_p), where D_p are independent and use the same mass table.

    squared [batch, players, support] is nonnegative; mass [batch, support]
    is normalized. All arithmetic is FP64. For draws including identical paths
    the path-coordinate gradient is zero at exact coincidence.
    """
    scale = squared.detach().amax(-1).sum(-1)
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    d = squared / scale[:,None,None]
    weights = mass[:,None,:]
    # Lower tail: 1 - E exp(-t*S) = t*E[S] + O(t²), with normalized S<=1.
    total = (d*weights).sum((1,2))*(math.exp(_EDGES[0])/math.sqrt(math.pi))
    # Upper-tail error <= exp(-24)/sqrt(pi) in normalized units, even if a
    # positive atom has not yet decayed. Keep the nonzero-probability mass.
    p_zero = ((d == 0)*weights).sum(-1).prod(-1)
    total = total + (1-p_zero)*(math.exp(-_EDGES[-1])/math.sqrt(math.pi))
    t, w = _T.to(d.device), _W.to(d.device)
    for nodes, coeff in zip(t.split(48), w.split(48), strict=True):
        # delta_p = E[1-exp(-t*D_p)]. The telescoping identity avoids
        # subtracting nearly equal numbers for small t: 1-prod F_p =
        # sum (1-F_p) prod_{j<p} F_j. Padding contributes zero by construction.
        delta = ((-torch.expm1(-d[...,None]*nodes))*weights[...,None]).sum(2)
        prefix = torch.cat((torch.ones_like(delta[:,:1]), (1-delta[:,:-1]).cumprod(1)),dim=1)
        total = total + ((delta*prefix).sum(1)*coeff).sum(-1)
    return total*scale.sqrt()


def product_energy(atoms,logits,target,mask):
    """Return coordinate-count weighted product-law energy; one choice per whole player path."""
    if (target.ndim != 4 or target.shape[-1] != 2 or target.shape[:-1] != mask.shape or mask.dtype != torch.bool
            or atoms.ndim!=5 or atoms.shape[:2]!=logits.shape or atoms.shape[0]!=target.shape[0]
            or atoms.shape[2:]!=target.shape[1:] or logits.shape[1]<1 or not mask.flatten(1).any(1).all()
            or any(not x.is_floating_point() or x.device!=mask.device for x in (atoms,target,logits))):
        raise ValueError('Expected valid trajectories [B,K,P,H,2], logits [B,K] and one nonempty mask per scene')
    x = atoms.masked_fill(~mask[:,None,:,:,None],0.).double(); y=target.masked_fill(~mask[...,None],0.).double()
    if not all(t.isfinite().all() for t in (x,y,logits)):raise ValueError('Nonfinite logits or requested positions')
    prob = logits.double().softmax(-1)
    n = (2*mask.sum((1,2))).double()
    d_fit = (x-y[:,None]).square().sum((-2,-1)).transpose(1,2)/n[:,None,None]
    fit = expected_norm(d_fit,prob)
    # All diagonal events have zero distance. The two orderings of every
    # off-diagonal pair have the same distance and combined mass 2*p_i*p_j.
    k = prob.shape[1]; pairs = [(i,j) for i in range(k) for j in range(i)]
    if not pairs: return (n*fit).sum()/n.sum()
    dist = [torch.zeros_like(d_fit[:,:,0])]+[(x[:,i]-x[:,j]).square().sum((-2,-1))/n[:,None] for i,j in pairs]
    masses = [prob.square().sum(-1)]+[2*prob[:,i]*prob[:,j] for i,j in pairs]
    spread = expected_norm(torch.stack(dist,-1),torch.stack(masses,-1))
    return ((fit-.5*spread)*n).sum()/n.sum()
