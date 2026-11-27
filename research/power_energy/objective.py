"""Coordinate-weighted marginal energy of a finite path distribution."""
import torch


def energy(paths, logits, y, mask, beta=1.5):
    if not (1 <= beta <= 2 and y.ndim == 4 and y.shape[-1] == 2 and paths.ndim == 5
            and paths.shape[:2] == logits.shape and paths.shape[0] == y.shape[0]
            and paths.shape[2:] == y.shape[1:] and mask.shape == y.shape[:-1]
            and mask.dtype == torch.bool and mask.any() and logits.isfinite().all()):
        raise ValueError('Expected matching play, player, frame and atom dimensions and finite logits')
    x = paths.double().masked_fill(~mask[:,None,:,:,None], 0.).flatten(-2)
    target = y.double().masked_fill(~mask[...,None], 0.).flatten(-2)
    if not (x.isfinite().all() and target.isfinite().all()):
        raise ValueError('Nonfinite requested coordinate')
    n = 2*mask.sum(-1); denom = n.clamp_min(1).double().sqrt()
    p = logits.double().softmax(-1)[:,:,None]
    def d(delta):
        return (torch.linalg.vector_norm(delta, dim=-1)/denom[:,None,:]).pow(beta)
    score = (p*d(x-target[:,None])).sum(1)
    for i in range(1, x.shape[1]):
        score = score - p[:,i]*(p[:,:i]*d(x[:,i:i+1]-x[:,:i])).sum(1)
    return (n*score).sum()/n.sum()
