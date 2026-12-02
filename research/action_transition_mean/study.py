"""Fit two action-chain heads on training games and seal their release-only point forecasts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from research.action_transition_mean.model import ActionHead, ARMS, BLOCK, K, measured_actions, sequence_nll
from research.motion_dictionary.model import axes
from research.tail_expectation.study import World, INPUTS, KEYS, sha, check, dump

PROTO = '3d0bdf987ddc50afb1d882d161a13491980b152982df85ff53dd0d3dbc46cb00'
TRAIN_PARENT = 'd0e8265364e3c3173d47e42eb3b2b8857f046f6ff42dfcf31b72144f99ddb126'
ANCHORS = '1738fe6e0b4282041509ef18bcfe70da38307b946d9e3b05f641fb6adb480b98'
PAIR = 'a295a3b87514472cefb42855a58a21281d817b34a15865930f0cc1bf23731f60'
REFERENCE = '30f8507cfcdc3ac2294c6a6881787efab5704d298e99d43146237f9f7adfe41b'
SOURCES = [HERE/'study.py', HERE/'model.py', ROOT/'research/motion_dictionary/model.py', ROOT/'research/tail_expectation/study.py']


def setup():
    cores = len(os.sched_getaffinity(0))
    check(os.getenv('CUDA_VISIBLE_DEVICES') == '' and cores <= 8 and sha(HERE/'protocol.md') == PROTO, 'Compute/protocol mismatch')
    torch.set_num_threads(cores)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def read(path):
    return json.loads(path.read_bytes())


class Population:
    def __init__(self, split):
        w = self.world = World(split)
        receipt = ROOT/'research/role_corridor/proposals.json'
        check(sha(receipt) == ANCHORS, 'Changed release manifest')
        short = 'train' if split == 'training' else 'dev'
        path = ROOT/f'runtime/role_corridor/{short}_features.parquet'
        self.anchor_sha = sha(path)
        check(self.anchor_sha == read(receipt)['splits'][short]['sha256'], 'Changed release anchors')
        cols = ['release_x', 'release_y', 'play_direction', 'week', 'horizon', 'player_role']
        meta = pd.read_parquet(path, columns=KEYS+cols, filters=[('frame_id', '==', 1)]).set_index(KEYS[:3], verify_integrity=True)
        idx = pd.MultiIndex.from_arrays(w.keys.T, names=KEYS[:3])
        meta = meta.loc[idx]
        expected_weeks = set(range(1, 17)) if split == 'training' else {17, 18}
        self.games = np.unique(w.keys[:, 0]).tolist()
        check(len(meta) == len(idx) and meta.index.equals(idx) and set(meta.week) == expected_weeks and
              len(self.games) == (240 if split == 'training' else 32) and np.array_equal(w.h, meta.horizon) and
              np.array_equal(w.sign, np.where(meta.play_direction == 'left', -1, 1)) and
              np.array_equal(w.defender, meta.player_role == 'Defensive Coverage'), 'Release population mismatch')
        self.anchor = meta[['release_x', 'release_y']].to_numpy()
        self.role = w.defender.astype(np.int64)
        self.h = torch.from_numpy(w.h.astype(np.int64))
        velocity = w.x[:, 284:286].double().numpy() * 5
        self.rotation = axes(velocity)
        self.v = np.einsum('ni,nij->nj', velocity, self.rotation)
        if split == 'training':
            path = ROOT/'runtime/route_timing/training_parent.npy'
            check(sha(path) == TRAIN_PARENT, 'Changed training parent')
            self.parent = np.load(path, allow_pickle=False)
        else:
            self.parent = w.xy
        self.native = self.local_path(self.parent)
        self.native_action, self.length = measured_actions(self.native, self.v, w.h)
        check(np.isfinite(self.native_action).all() and self.length.sum() == len(w.track), 'Incomplete action blocks')

    def local_path(self, field_xy):
        w = self.world
        delta = (field_xy-self.anchor[w.track]) * w.sign[w.track, None]
        return np.einsum('ni,nij->nj', delta, self.rotation[w.track])

    def frame_keys(self):
        w = self.world
        frame = pd.DataFrame(w.keys[w.track], columns=KEYS[:3])
        frame['frame_id'] = w.t
        return frame

    def set_bank(self, bank):
        c = np.array(bank['centers'])[self.role]
        freq = np.array(bank['frequency'])[self.role]
        temp = np.array(bank['temperature'])[self.role]
        dist = ((self.native_action[:, :, None] - c[:, None])**2).sum(-1)
        logits = -dist / temp[:, None, None]
        mass = np.exp(logits-logits.max(-1, keepdims=True))
        prior = .75 * mass/mass.sum(-1, keepdims=True) + .25*freq[:, None]
        self.logprior = torch.from_numpy(np.log(prior).astype(np.float32))
        self.centers = torch.from_numpy(c.astype(np.float32))

    def inputs(self, ix):
        blocks = int((self.world.h[ix].max()+BLOCK-1)//BLOCK)
        return self.world.x[ix], self.h[ix], self.logprior[ix, :blocks], self.centers[ix]


def make_bank(data, action):
    bank = {'centers': [], 'temperature': [], 'frequency': [], 'counts': []}
    for role in (0, 1):
        valid = (data.role[:, None] == role) & (data.length > 0)
        obs = action[valid]
        km = KMeans(n_clusters=K, n_init=5, random_state=37, algorithm='lloyd').fit(obs)
        centers = km.cluster_centers_
        dist = ((obs[:, None]-centers)**2).sum(-1)
        count = np.bincount(dist.argmin(-1), minlength=K)
        check(count.min() > 0, 'Unoccupied action prototype')
        bank['centers'].append(centers.tolist())
        bank['temperature'].append(max(1., float(np.median(dist.min(-1)))))
        bank['frequency'].append((count/count.sum()).tolist())
        bank['counts'].append(count.tolist())
    return bank


def classify(data, bank, action):
    centers = np.array(bank['centers'])[data.role]
    labels = ((action[:, :, None]-centers[:, None])**2).sum(-1).argmin(-1)
    labels[data.length == 0] = -1
    return torch.from_numpy(labels)


def fit_arm(data, labels, target, arm, out):
    w = data.world
    start = time.monotonic()
    torch.manual_seed(37)
    rng = np.random.default_rng(37)
    x = w.x.double()
    head = ActionHead(x.mean(0).float(), x.std(0, correction=0).clamp_min(.001).float(), arm)
    del x
    initial = hashlib.sha256(b''.join(v.detach().numpy().tobytes() for v in head.state_dict().values())).hexdigest()
    with torch.inference_mode():
        for ix in np.array_split(np.arange(len(w.keys)), 100):
            check(head(*data.inputs(ix))[0].count_nonzero().item() == 0, 'Initial correction on a training track')
    opt = torch.optim.AdamW(head.parameters(), lr=.0005, weight_decay=.0001)
    order = hashlib.sha256()
    history = []
    print(f'{arm} fitting {w.n} plays, seed 37', flush=True)
    for epoch in range(1, 5):
        perm = rng.permutation(w.n)
        order.update(perm.tobytes())
        total_sse = total_nll = 0.
        frames = blocks = 0
        for plays in perm.reshape(-1, 64):
            ix, rows, tr = w.batch(plays)
            x, h, logprior, centers = data.inputs(ix)
            pred, initial_logits, transitions = head(x, h, logprior, centers)
            sq = (pred[tr, w.t[rows]-1]-target[rows]).square().sum()
            count = int(np.count_nonzero(data.length[ix]))
            nll = sequence_nll(initial_logits, transitions, labels[ix, :logprior.shape[1]], h)
            loss = sq / (2*len(rows)) + .05*nll/count
            check(torch.isfinite(loss).item(), 'Nonfinite training loss')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 10., error_if_nonfinite=True)
            opt.step()
            total_sse += sq.item()
            total_nll += nll.item()
            frames += len(rows)
            blocks += count
        check(frames == 498849 and blocks == np.count_nonzero(data.length), 'Incomplete pass')
        history.append(dict(mse=total_sse/(2*frames), nll_per_block=total_nll/blocks))
        print(arm, 'pass', epoch, '/ 4', round(time.monotonic()-start, 1), 'seconds', flush=True)
    path = out/(arm+'.pt')
    torch.save(dict(arm=arm, protocol_sha256=PROTO, state=head.state_dict()), path)
    return dict(checkpoint_sha256=sha(path), initial_sha256=initial, order_sha256=order.hexdigest(),
                zero_initial_training_coordinates=2*498849, updates=784, parameters=sum(p.numel() for p in head.parameters()),
                elapsed_seconds=time.monotonic()-start, epochs=history)


def fit(out):
    out.mkdir(exist_ok=False, parents=True)
    start = time.monotonic()
    data = Population('training')
    w = data.world
    residual = np.einsum('ni,nij->nj', w.target.numpy(), data.rotation[w.track])
    actions, _ = measured_actions(data.native+residual, data.v, w.h)
    bank = make_bank(data, actions)
    dump(out/'prototypes.json', bank)
    data.set_bank(bank)
    labels = classify(data, bank, actions)
    target = torch.from_numpy(residual.astype(np.float32))
    fits = {a: fit_arm(data, labels, target, a, out) for a in ARMS}
    for k in ('initial_sha256', 'order_sha256', 'updates', 'parameters'):
        check(fits[ARMS[0]][k] == fits[ARMS[1]][k], 'Unmatched '+k)
    dump(out/'fit.json', dict(fits=fits, protocol_sha256=PROTO, elapsed_seconds=time.monotonic()-start,
        source_sha256={str(p.relative_to(ROOT)): sha(p) for p in SOURCES}, bank_sha256=sha(out/'prototypes.json'),
        anchor_sha256=data.anchor_sha, feature_sha256=INPUTS['training'], parent_sha256=TRAIN_PARENT,
        game_ids=data.games, tracks=len(w.keys), plays=w.n, rows=len(w.track), training_blocks_by_length=
        np.bincount(data.length[data.length>0], minlength=4)[1:].tolist(), cpu_affinity=sorted(os.sched_getaffinity(0))))


def receipt(out):
    rec = read(out/'fit.json')
    check(rec['protocol_sha256'] == PROTO and rec['bank_sha256'] == sha(out/'prototypes.json') and
          all(sha(ROOT/n) == h for n, h in rec['source_sha256'].items()) and
          all(sha(out/(a+'.pt')) == rec['fits'][a]['checkpoint_sha256'] for a in ARMS), 'Changed fit or source')
    return rec


def reopen(arm, out):
    ck = torch.load(out/(arm+'.pt'), map_location='cpu', weights_only=True)
    check((ck['arm'], ck['protocol_sha256']) == (arm, PROTO), 'Checkpoint identity mismatch')
    head = ActionHead(torch.zeros(292), torch.ones(292), arm)
    head.load_state_dict(ck['state'])
    return head.eval()


@torch.inference_mode()
def predict(out):
    rec = receipt(out)
    data = Population('validation')
    data.set_bank(read(out/'prototypes.json'))
    w = data.world
    check(w.target is None and not set(data.games).intersection(rec['game_ids']), 'Outcome or training game at release')
    f = data.frame_keys()
    f['defender'] = w.defender[w.track]
    f[['parent_x','parent_y']] = data.parent
    for arm in ARMS:
        head = reopen(arm, out)
        point = np.full_like(data.parent, np.nan)
        for low in range(0, w.n, 64):
            ix, rows, tr = w.batch(range(low, min(w.n, low+64)))
            local = head(*data.inputs(ix))[0][tr, w.t[rows]-1].numpy()
            field = np.einsum('ni,nji->nj', local, data.rotation[w.track[rows]]) * w.sign[w.track[rows], None]
            point[rows] = data.parent[rows] + field
        check(np.isfinite(point).all(), 'Missing or nonfinite forecast')
        f[[arm+'_x', arm+'_y']] = point
    f = f.sort_values(KEYS, ignore_index=True)
    path = ROOT/'runtime/objective_transport/forecasts.parquet'
    check(sha(path) == PAIR, 'Changed two-backbone archive')
    ref = pd.read_parquet(path, columns=KEYS+['gaussian_x','gaussian_y','integrated_x','integrated_y','direct_mean_x','direct_mean_y']).sort_values(KEYS, ignore_index=True)
    check(f[KEYS].equals(ref[KEYS]) and not f.duplicated(KEYS).any(), 'Two-backbone key mismatch')
    gaussian = ref[['gaussian_x','gaussian_y']].to_numpy()
    parent = f[['parent_x','parent_y']].to_numpy()
    np.testing.assert_array_equal(parent, ref[['integrated_x','integrated_y']].to_numpy())
    for name in ('parent', *ARMS):
        point = f[[name+'_x', name+'_y']].to_numpy()
        f[[name+'_pair_x', name+'_pair_y']] = .5*(point+gaussian)
    np.testing.assert_array_equal(f[['parent_pair_x','parent_pair_y']].to_numpy(), ref[['direct_mean_x','direct_mean_y']].to_numpy())
    path = out/'forecasts.parquet'
    check(not path.exists(), 'Forecast already exists')
    f.to_parquet(path, index=False)
    dump(out/'seal.json', dict(fit_sha256=sha(out/'fit.json'), forecast_sha256=sha(path), rows=len(f),
         anchor_sha256=data.anchor_sha, feature_sha256=INPUTS['validation'], pair_sha256=PAIR))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('fit', 'predict'))
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    check(args.out.resolve().is_relative_to(HERE), 'Outputs must be inside owned study')
    setup()
    {'fit': fit, 'predict': predict}[args.action](args.out)
