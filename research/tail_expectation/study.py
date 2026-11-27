"""Fit and seal matched conditional-tail and point heads on frozen release observations."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROTOCOL = 'b32bfc746e26e83793e80f24cf24ecb9d2e10d1525e77b1e443e1e6e1bf6bfb7'
INPUTS = {'training': '8d6a79c7efdb6d46d01f19b04c458ff9eff6ef13b1cb07d36941fc70f0d56048',
          'validation': 'cbb6704128af35964e6f4f7037059bb8b5d402afeae9190d9615f85aab2cff3f'}
ARMS = ('point_mse', 'conditional_tail')
KEYS = ['game_id', 'play_id', 'nfl_id', 'frame_id']


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def check(value, message):
    if not value:
        raise ValueError(message)


def dump(path, value):
    with path.open('x') as f:
        f.write(json.dumps(value, indent=2, allow_nan=False) + '\n')


def setup():
    check(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and len(os.sched_getaffinity(0)) <= 4, 'Require CPU-only execution on up to four cores')
    check(sha(HERE / 'protocol.md') == PROTOCOL, 'Protocol mismatch')
    torch.set_num_threads(len(os.sched_getaffinity(0))); torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


class World:
    def __init__(self, split):
        path = ROOT / 'runtime/late_defender_specialist' / (split + '.npz')
        check(sha(path) == INPUTS[split], 'Release extraction hash mismatch')
        with np.load(path, allow_pickle=False) as cache:
            self.x = torch.from_numpy(cache['x']); self.h = cache['h']; self.keys = cache['keys']
            self.pi = cache['pi']; self.sign = cache['sign']; self.defender = cache['defender']
            self.target = torch.from_numpy(cache['target']) if split == 'training' else None
            self.xy = cache['xy'] if split == 'validation' else None
            check(set(cache.files) == {'x', 'h', 'keys', 'sign', 'defender', 'pi', 'target' if split == 'training' else 'xy'}, 'Unexpected feature schema')
        plays, tracks, rows = (12544, 40981, 498849) if split == 'training' else (1559, 5038, 62758)
        self.n = plays
        check(self.x.shape == (tracks, 292) and np.isfinite(self.x.numpy()).all() and len(np.unique(self.keys, axis=0)) == tracks
              and self.h.min() >= 1 and self.h.max() <= 48 and self.h.sum() == rows, 'Wrong extraction population')
        self.count = np.bincount(self.pi); self.starts = np.r_[0, np.cumsum(self.count)]
        check(len(self.count) == plays and self.count.min() > 0 and np.array_equal(self.pi, np.repeat(np.arange(plays), self.count)), 'Track/play order')
        check(np.array_equal(self.keys[:, :2], np.repeat(self.keys[self.starts[:-1], :2], self.count, axis=0)), 'Mixed play identities')
        self.track = np.repeat(np.arange(tracks), self.h); self.row_starts = np.r_[0, self.h.cumsum()]
        self.t = np.arange(rows) - self.row_starts[self.track] + 1
        u = torch.from_numpy((self.t / self.h[self.track]).astype('float32'))
        self.basis = torch.stack(((1-u)**2, 2*u*(1-u), u*u), dim=1)
        self.b = torch.from_numpy((.75 * (.1*self.t)**1.5).astype('float32')).unsqueeze(1)

    def batch(self, plays):
        ix = np.concatenate([np.arange(self.starts[i], self.starts[i+1]) for i in plays])
        rows = np.concatenate([np.arange(self.row_starts[self.starts[i]], self.row_starts[self.starts[i+1]]) for i in plays])
        track_in_batch = np.repeat(np.arange(len(ix)), self.h[ix])
        return ix, rows, track_in_batch


class Head(nn.Module):
    def __init__(self, mean, scale):
        super().__init__()
        self.register_buffer('mean', mean); self.register_buffer('scale', scale)
        self.embed = nn.Linear(mean.numel(), 64); self.out = nn.Linear(64, 3 * 2 * 6)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, x, track, basis):
        coeff = self.out(F.silu(self.embed((x-self.mean)/self.scale))).view(-1, 3, 2, 6)
        return (coeff[track] * basis[:, :, None, None]).sum(1)


def components(raw):
    return raw[..., 0].tanh(), raw[..., 1:4], F.softplus(raw[..., 4:6])


def expectation(raw, b):
    central, logits, mag = components(raw); prob = logits.softmax(-1)
    return b * (central + (prob[..., 2] * mag[..., 1] - prob[..., 0] * mag[..., 0]))


def loss(arm, raw, y, b):
    if arm == 'point_mse':
        return (expectation(raw, b) - y).square().mean()
    check(arm == 'conditional_tail', 'Unknown objective')
    c, logits, mag = components(raw); z = y / b; neg = z < -1; pos = z > 1
    category = 1 - neg.long() + pos.long()
    logscore = -logits.log_softmax(-1).gather(-1, category.unsqueeze(-1)).squeeze(-1)
    exceedance = neg * (mag[..., 0] - (-z-1).clamp_min(0)).square() + pos * (mag[..., 1] - (z-1).clamp_min(0)).square()
    return (b.square() * ((c-z.clamp(-1, 1)).square() + logscore + exceedance)).mean()


def fit(arm, data, output):
    torch.manual_seed(37); rng = np.random.default_rng(37)
    xx = data.x.double(); mean = xx.mean(0).float(); scale = xx.std(0, correction=0).clamp_min(.001).float(); del xx
    model = Head(mean, scale); optimizer = torch.optim.AdamW(model.parameters(), lr=.0005, weight_decay=.0001)
    init = hashlib.sha256(b''.join(v.numpy().tobytes() for v in model.state_dict().values())).hexdigest()
    order = hashlib.sha256(); history = []
    for epoch in range(1, 9):
        ids = rng.permutation(data.n); order.update(ids.astype('<i8').tobytes()); used = 0; aggregate = 0.
        for plays in ids.reshape(-1, 64):
            ix, rows, tracks = data.batch(plays)
            raw = model(data.x[ix], tracks, data.basis[rows]); score = loss(arm, raw, data.target[rows], data.b[rows])
            check(torch.isfinite(score).item(), 'Nonfinite objective'); optimizer.zero_grad(set_to_none=True)
            score.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 10., error_if_nonfinite=True); optimizer.step()
            used += len(rows); aggregate += score.item() * len(rows)
        check(used == 498849, 'Lost original training rows')
        history.append({'pass': epoch, 'rows': used, 'objective': aggregate/used})
        print(f'{arm} pass {epoch}/8, {used} requested rows, objective {aggregate/used:.8f}', flush=True)
    path = output / (arm+'.pt'); torch.save({'state_dict': model.state_dict(), 'arm': arm, 'protocol': PROTOCOL}, path)
    return {'initial_state_sha256': init, 'order_sha256': order.hexdigest(), 'checkpoint_sha256': sha(path),
            'parameters': sum(p.numel() for p in model.parameters()), 'updates': 1568, 'history': history}


@torch.inference_mode()
def predict(output, fits):
    data = World('validation'); frame = pd.DataFrame(data.keys[data.track], columns=KEYS[:3]); frame['frame_id'] = data.t
    frame['defender'] = data.defender[data.track]; frame[['parent_x', 'parent_y']] = data.xy
    for arm in ARMS:
        path = output / (arm+'.pt'); check(sha(path) == fits[arm]['checkpoint_sha256'], 'Wrong deployed state')
        state = torch.load(path, weights_only=True, map_location='cpu'); check((state['protocol'], state['arm']) == (PROTOCOL, arm), 'Wrong identity')
        model = Head(torch.zeros(292), torch.ones(292)); model.load_state_dict(state['state_dict']); model.eval()
        result = np.full_like(data.xy, np.nan)
        for i in range(0, data.n, 64):
            ix, rows, tracks = data.batch(range(i, min(data.n, i+64)))
            dy = expectation(model(data.x[ix], tracks, data.basis[rows]), data.b[rows]).numpy()
            result[rows] = data.xy[rows] + data.sign[data.track[rows], None] * dy
        check(np.isfinite(result).all() and not frame.duplicated(KEYS).any(), 'Incomplete forecast'); frame[[arm+'_x', arm+'_y']] = result
    path = output / 'forecasts.parquet'; frame.sort_values(KEYS).to_parquet(path, index=False)
    dump(output / 'sealed.json', {'forecasts_sha256': sha(path), 'fit_sha256': sha(output/'fit.json'), 'rows': len(frame), 'validation_sha256': INPUTS['validation']})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('output', type=Path); args = p.parse_args()
    setup(); args.output.mkdir(parents=True, exist_ok=False); training = World('training')
    fits = {arm: fit(arm, training, args.output) for arm in ARMS}
    for key in ('initial_state_sha256', 'order_sha256', 'parameters', 'updates'):
        check(fits[ARMS[0]][key] == fits[ARMS[1]][key], f'Unmatched {key}')
    dump(args.output/'fit.json', {'protocol_sha256': PROTOCOL, 'training_sha256': INPUTS['training'], 'study_sha256': sha(Path(__file__)),
         'fits': fits, 'torch': str(torch.__version__), 'numpy': np.__version__, 'threads': torch.get_num_threads()})
    del training; predict(args.output, fits)
