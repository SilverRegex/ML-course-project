"""Two stand-alone primary scores on requested displacements in physical yards.

The supervision mask must match the known request; no future-dependent weights.
These prototypes are not registered in the frozen trainer or active queue.
"""
import math

import torch


def _check_target(target, mask):
    if (target.ndim != 4 or target.shape[-1] != 2 or not target.is_floating_point()
            or mask.shape != target.shape[:-1] or mask.dtype != torch.bool
            or target.device != mask.device or not mask.any()):
        raise ValueError('Expected nonempty requested coordinates [B,P,H,2] and a boolean mask')


def _masked(value, mask):
    clean = value.masked_fill(~mask, 0.).double()
    if not torch.isfinite(clean).all():
        raise ValueError('Nonfinite coordinate on requested support')
    return clean


def inertial_path_bregman(mean, target, mask, origin_velocity, *, scale_yards=1.):
    """D_phi(target, mean), centered on the origin's observed constant-velocity path.

    phi(z)=2*s^2*(sqrt(1+||z||^2/(m*s^2))-1), m=requested coordinates per track.
    Pooled reduction weights tracks by m. The lifted-vector identity avoids
    subtracting close square roots. No reference velocity is estimated from labels.
    """
    _check_target(target, mask)
    if (mean.shape != target.shape or mean.device != target.device or not mean.is_floating_point()
            or origin_velocity.shape != target.shape[:2] + (2,) or origin_velocity.device != target.device
            or not origin_velocity.is_floating_point() or origin_velocity.requires_grad
            or not math.isfinite(scale_yards) or scale_yards <= 0):
        raise ValueError('Invalid predicted trajectory, observed physical velocity or positive curvature scale')
    m = 2 * mask.sum(-1)
    time = torch.arange(1, target.shape[2]+1, device=target.device, dtype=torch.float64) / 10.
    anchor = _masked(origin_velocity, (m > 0)[..., None])[..., None, :] * time[:, None]
    def lift(path):
        z = (_masked(path, mask[..., None]) - anchor).masked_fill(~mask[..., None], 0.).flatten(-2)
        z = z / (scale_yards * m.clamp_min(1).double().sqrt()[..., None])
        u = torch.cat([torch.ones_like(z[..., :1]), z], dim=-1)
        length = torch.linalg.vector_norm(u, dim=-1, keepdim=True)
        return u / length, length[..., 0]
    true, length = lift(target)
    pred, _ = lift(mean)
    per_track = scale_yards**2 * length * (true-pred).square().sum(-1)
    return (per_track * m).sum() / m.sum()


def joint_scene_energy(paths, logits, target, mask):
    """Exact energy score for a finite categorical forecast over joint futures.

    paths [B,K,P,H,2], logits [B,K]; one alternative spans all requested
    players and frames in a play. Return the scalar score; the submitted mean
    uses the same softmax probabilities and no actual future coordinates.
    """
    _check_target(target, mask)
    if (paths.ndim != 5 or paths.shape[0] != target.shape[0] or paths.shape[2:] != target.shape[1:]
            or paths.shape[1] < 1 or logits.shape != paths.shape[:2] or not paths.is_floating_point()
            or not logits.is_floating_point() or logits.device != target.device or paths.device != target.device
            or not torch.isfinite(logits).all()):
        raise ValueError('Expected finite scene logits and matching physical trajectory alternatives')
    m = 2 * mask.sum((1,2))
    scale = m.clamp_min(1).double().sqrt()
    p = logits.double().softmax(-1)
    x = _masked(paths, mask[:, None, ..., None]).flatten(2)
    y = _masked(target, mask[..., None]).flatten(1)
    fit = (p * torch.linalg.vector_norm(x-y[:, None], dim=-1)).sum(1)
    # Sum i<j directly: diagonal is zero; both orders have equal mass.
    diversity = torch.zeros_like(fit)
    for i in range(1, paths.shape[1]):
        d = torch.linalg.vector_norm(x[:, i:i+1]-x[:, :i], dim=-1)
        diversity = diversity + p[:, i]*(p[:, :i]*d).sum(1)
    return (m * (fit-diversity) / scale).sum() / m.sum()
