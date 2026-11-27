"""Fit exactly one preregistered correction to verified frozen training features."""
import argparse
import copy
import hashlib
import json
import os
import resource
import time

import numpy as np
import torch
from data import HERE, RUN, CK, PROTOCOL, sha, write_json
from model import PhaseDecoder


def objective(pred, target, controls, length, frame_count, trajectory_count):
    valid = torch.arange(pred.shape[1])[None] < length[:, None]
    sse = (pred[valid] - target[valid]).square().sum()
    penalty = controls.square().mean(dim=(1, 2)).sum() / trajectory_count
    return sse / (2 * frame_count) + .001 * penalty, sse.detach()


def state_digest(model):
    digest = hashlib.sha256()
    for name, p in model.named_parameters():
        digest.update(name.encode())
        digest.update(p.detach().numpy().tobytes())
    return digest.hexdigest()


def fit(clock):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or sha(HERE/'protocol.md') != PROTOCOL:
        raise ValueError('CPU policy or protocol differs')
    start = time.monotonic()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.random.default_generator.manual_seed(531)
    extraction = json.loads((HERE/'extraction.json').read_bytes())
    cache_file = RUN/'training.npz'
    if extraction['features_sha256'] != sha(cache_file) or extraction['checkpoint_sha256'] != CK:
        raise ValueError('Frozen features differ from extraction')
    with np.load(cache_file) as a:
        features, target, length = [torch.from_numpy(a[k]) for k in ('features','error','length')]
        plays = a['plays']
    starts = np.searchsorted(plays, np.arange(12545))
    if not np.all(np.diff(starts)>0) or np.any(np.diff(plays)<0):
        raise ValueError('Expected consecutive nonempty plays')
    per_play = np.split(np.arange(len(plays)), starts[1:-1])
    model = PhaseDecoder(clock)
    initial = state_digest(model)
    with torch.no_grad():
        if model(features[:32],length[:32])[0].count_nonzero():
            raise ValueError('Initial forecast differs from champion')
    ema = copy.deepcopy(model).requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.0001)
    epochs, updates = [], 0
    for epoch in range(12):
        order = np.random.default_rng(20261128+epoch).permutation(12544)
        total, rows = 0., 0
        for ids in order.reshape(196, 64):
            ix = torch.from_numpy(np.concatenate([per_play[j] for j in ids]))
            n = length[ix]
            pred, controls = model(features[ix],n)
            loss, sse = objective(pred, target[ix], controls, n, 498849/196, 40981/196)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),10., error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                for old,new in zip(ema.parameters(),model.parameters(),strict=True):
                    old.lerp_(new,.01)
            total += float(sse)
            rows += int(n.sum())
            updates += 1
        if rows != 498849:
            raise ValueError('Lost training rows')
        epochs.append(dict(epoch=epoch+1,rows=rows,batch_order_sha256=hashlib.sha256(order.tobytes()).hexdigest(),
                           training_mse_yards2=total/(2*rows)))
        print(f'{clock} epoch {epoch+1}/12, {updates} updates, MSE={epochs[-1]["training_mse_yards2"]:.7f}',flush=True)
    if updates != 2352 or state_digest(ema) == initial or not all(p.isfinite().all() for p in ema.parameters()):
        raise ValueError('Incomplete fit')
    dest = RUN/f'{clock}.pt'
    torch.save(dict(state_dict=ema.state_dict(),clock=clock,champion_sha256=CK,protocol_sha256=PROTOCOL,
                    features_sha256=extraction['features_sha256'],normalization_sha256=extraction['normalization_sha256']),dest)
    write_json(HERE/f'{clock}_fit.json', dict(clock=clock,updates=updates,epochs=epochs,training_seed=531,
            protocol_sha256=PROTOCOL,initial_sha256=initial,ema_sha256=state_digest(ema),weight_sha256=sha(dest),
            features_sha256=extraction['features_sha256'],parameters=sum(p.numel() for p in model.parameters()),
            torch_threads=2,wall_seconds=time.monotonic()-start,cpu_seconds=time.process_time(),maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('clock',choices=('physical','arrival'))
    fit(parser.parse_args().clock)
