"""Release-anchored constant-velocity chart in canonical field coordinates."""
from dataclasses import replace
import numpy as np


def drift(play):
    span = min(3, play.motion.shape[1]-1)
    if span < 1 or play.targets < 1:
        raise ValueError('A drift requires requested players with observed history')
    xy = play.motion[:play.targets, :, :2].astype(np.float64)
    u = (xy[:, -1] - xy[:, -span-1]).mean(axis=0) / (.1*span)
    if not np.isfinite(u).all():raise ValueError('Nonfinite release velocity')
    return u * min(1., 7./max(1.e-12, np.linalg.norm(u)))


def chart(play, u):
    u = np.asarray(u, dtype=np.float64)
    if u.shape != (2,) or not np.isfinite(u).all():raise ValueError('Expected one finite canonical velocity')
    m = play.motion.astype(np.float64, copy=True)
    t = (np.arange(m.shape[1])-(m.shape[1]-1))*.1
    m[..., :2] -= t[:, None]*u
    a = np.deg2rad(m[..., 4]); v = np.stack((np.cos(a),np.sin(a)),axis=-1)*m[..., 2,None] - u
    m[..., 2] = np.linalg.norm(v,axis=-1)
    m[..., 4] = np.rad2deg(np.arctan2(v[..., 1],v[..., 0])) % 360.
    end = u*(.1*play.horizon); sign = -1 if play.left else 1
    return replace(play, motion=m.astype(play.motion.dtype), ball=(play.ball-end).astype(play.ball.dtype), landing=play.landing-sign*end)
