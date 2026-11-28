"""Causal landmark histories sampled at equal time and equalized route progress."""
import numpy as np


FEATURES = ('ball_land_x_dx', 'ball_land_y_dy', 'receiver_dx', 'receiver_dy')


def landmark_histories(positions, ball, receiver, center, scale):
    """Return [22,20,8]: time-sampled four offsets then progress-sampled four offsets.

    Source positions must already be transformed and truncated to the forecast origin.
    Both players' positions in a relative vector are evaluated at the focal player's time.
    """
    pos = np.asarray(positions, dtype=np.float64)[:, -39:]
    ball, center, scale = (np.asarray(a, dtype=np.float64) for a in (ball, center, scale))
    if (pos.ndim != 3 or pos.shape[-1] != 2 or not 1 <= len(pos) <= 22 or pos.shape[1] < 2 or
            not 0 <= receiver < len(pos) or ball.shape != (2,) or center.shape != (4,) or scale.shape != (4,) or
            not all(np.isfinite(a).all() for a in (pos,ball,center,scale)) or np.any(scale <= 0)):
        raise ValueError('Invalid observed positions, receiver slot or landmark normalization')
    p,t,_ = pos.shape; n = min(t,20)
    uniform = np.linspace(0.,1.,t); grid = np.linspace(0.,1.,n)
    distance = np.pad(np.linalg.norm(np.diff(pos,axis=1),axis=-1).cumsum(1),((0,0),(1,0)))
    phase = .5*(uniform + distance / np.maximum(distance[:,-1:],1.))
    phase[distance[:,-1] < 1.] = uniform
    time_samples = np.broadcast_to(grid*(t-1),(p,n))
    progress_samples = np.stack([np.interp(grid, row, np.arange(t)) for row in phase])
    progress_samples[distance[:,-1] < 1.] = time_samples[distance[:,-1] < 1.]
    offsets = np.concatenate((ball-pos, pos[receiver,None,:,:]-pos),axis=-1)
    result = np.zeros((22,20,8), dtype=np.float32)
    for i, locations in enumerate((time_samples,progress_samples)):
        lo = locations.astype(np.intp); hi = np.minimum(lo+1,t-1); alpha = (locations-lo)[...,None]
        a = offsets[np.arange(p)[:,None],lo]; b = offsets[np.arange(p)[:,None],hi]
        result[:p,-n:,4*i:4*i+4] = (a + alpha*(b-a) - center)/scale
    return result
