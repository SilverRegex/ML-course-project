"""Release-only pocket movement and matched static features in field yards."""
import numpy as np


def chord(history, steps):
    lag = min(steps, history.shape[-2] - 1)
    return (history[..., -1, :] - history[..., -1 - lag, :]) / (0.1 * lag)


def passer_features(path, receiver):
    offset = path - path[0]
    net = offset[-1]
    retreat = -offset[:, 0].min()
    recovery = net[0] + retreat
    length = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
    bearing = receiver - path[0]
    distance = np.linalg.norm(bearing)
    unit = bearing / distance if distance else np.zeros(2)
    segments = np.diff(path[(len(path)-1) % 3::3], axis=0)
    first, second = segments[:-1], segments[1:]
    moving = (np.linalg.norm(first, axis=1) > .3) & (np.linalg.norm(second, axis=1) > .3)
    cross = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
    angles = np.arctan2(np.abs(cross[moving]), (first * second).sum(axis=1)[moving])
    return np.r_[net, retreat, recovery, offset[:, 1].min(), offset[:, 1].max(),
                 length, length - np.linalg.norm(net), chord(path, 3),
                 np.sum(angles >= np.pi / 4), angles.sum(), net @ unit,
                 net @ [-unit[1], unit[0]], np.linalg.norm(receiver - path[-1]) - distance]


def describe(history, landing, roles, requested, horizon, attack_sign):
    """Accept canonical attack-right observed xy, supplied landing and request metadata."""
    passer, = np.flatnonzero(roles == 'Passer')
    receiver, = np.flatnonzero(roles == 'Targeted Receiver')
    history = np.asarray(history, dtype=np.float64)
    duration = .1 * (history.shape[1] - 1)
    if duration <= 0 or not 1 <= horizon <= 48 or attack_sign not in (-1, 1):
        raise ValueError('Invalid observation clock, direction, or flight horizon')
    lateral = 1 if history[receiver, -1, 1] >= history[passer, -1, 1] else -1
    axes = np.array([1, lateral])
    pos = (history - [0, 53.3 / 2]) * axes
    ball = (np.asarray(landing, dtype=float) - [0, 53.3 / 2]) * axes
    last = pos[:, -1]
    short, long = chord(pos, 3), chord(pos, 9)
    path = passer_features(pos[passer], last[receiver])
    common, extra = [], []
    for focal in np.flatnonzero(requested):
        if roles[focal] not in ('Targeted Receiver', 'Defensive Coverage'):
            raise ValueError('Unexpected requested role')
        velocity = np.r_[short[focal], short[receiver]]
        common.append(np.r_[duration, horizon, last[passer], ball - last[passer],
                            last[focal] - last[passer], last[receiver] - last[passer],
                            ball - last[focal], last[receiver] - last[focal], velocity,
                            long[focal], long[receiver], velocity * duration])
        extra.append(np.r_[path, velocity * path[1], velocity * path[3]])
    return np.stack(common), np.stack(extra), axes * attack_sign
