"""Execute exactly one registered adapter fit and seal its observation-only forecasts."""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

from model import HorizonHistory, frozen_readout
from pack import GAUSSIAN_SHA, HERE, ROOT, gaussian, rd

PROTO = '33e6e5d8c102a33a53cc822cb0a4c55cbc2a45a589833a05265ebac10de86842'
OBS = ('dynamic','static','player_mask','history_mask','requested_player_mask','forecast_horizon')
ARMS = ('six_tokens', 'repeat_final')
read = lambda path: json.loads(path.read_bytes())
now = lambda: datetime.now(timezone.utc).isoformat()


def tensor_hash(module):
    digest = hashlib.sha256()
    for name, value in module.state_dict().items():
        digest.update(name.encode()); digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def source_hashes():
    paths = [HERE/name for name in ('protocol.md','fit.py','model.py','pack.py')]
    paths.extend(ROOT/name for name in ('src/nfl_champion.py','research/role_corridor_serving/predictor.py',
                 'research/context_suffix/run.py','research/role_corridor_energy/release_data.py'))
    return {str(path.relative_to(ROOT)): rd.sha(path) for path in paths}


def audit(parent, adapter, batch, decoder, tokens, valid, normalized_mean):
    back = parent.head.head_mu(decoder.transpose(1,2)).transpose(1,2)
    head_error = (back-normalized_mean).abs().max().item()
    rd.require(head_error < 1e-5 and adapter(decoder,tokens,valid).abs().max().item() == 0,
               'Captured decoder state or initial correction mismatch')
    with torch.enable_grad():
        trace = batch['dynamic'][:1, 0].transpose(1, 2).detach().requires_grad_()
        features = parent.sequence_stem(trace)
        supports = []
        for lag in range(6):
            gradient, = torch.autograd.grad(features[0,:,lag].square().mean(), trace, retain_graph=True)
            support = gradient.abs().sum((0,1)).nonzero().flatten().tolist()
            rd.require(support == list(range(lag, lag+15)), 'Wrong endpoint/receptive field')
            supports.append([support[0], support[-1]])
        scratch = copy.deepcopy(adapter)
        scratch.correction.weight.data.fill_(.02)
        changed = tokens[:8].clone(); changed[:, :-1] = changed[:, :-1].flip(-1)
        original = scratch(decoder[:8],tokens[:8],valid[:8])
        intervention = (original-scratch(decoder[:8],changed,valid[:8])).abs().max().item()
        rd.require((intervention == 0) == (adapter.arm == 'repeat_final'), 'Incorrect earlier-token dependency')
        original.square().mean().backward()
        norms = {name: getattr(scratch, name).weight.grad.norm().item() for name in ('query','key','value')}
        rd.require(all(np.isfinite(v) and v > 0 for v in norms.values()), 'Inactive attention projection')
    return dict(normalized_head_error=head_error, zero_initial_yards=0., window_support=supports,
                earlier_token_intervention_yards=intervention, opened_projection_gradient_norms=norms)


def collect(weeks, packed, manifest, parent, adapter, device, inspect=False):
    features = {name: [] for name in ('decoder','tokens','valid','normalized_mean','horizon')}
    metadata = {name: [] for name in ('keys','release','sign')}
    training = max(weeks) <= 16
    if training:
        features['displacement'] = []
    checks = None
    for week in weeks:
        entry = manifest['weeks'][week-1]; path = packed/f'week_{week:02}.npz'
        rd.require(entry['week'] == week and rd.sha(path) == entry['sha256'], 'Week digest mismatch')
        with np.load(path, allow_pickle=False) as cache:
            rd.require(('displacement' in cache.files) == training, 'Unexpected outcome access')
            obs = {name: torch.from_numpy(cache[name]).to(device) for name in OBS}
            for name in metadata:
                metadata[name].append(cache[name])
            for name in ('horizon','displacement') if training else ('horizon',):
                features[name].append(torch.from_numpy(cache[name]).to(device))
        rd.require(torch.equal(obs['forecast_horizon'][:,None].expand_as(obs['requested_player_mask'])[obs['requested_player_mask']],
                               features['horizon'][-1]), 'Request/track horizon mismatch')
        for start in range(0, entry['plays'], 32):
            batch = {name: value[start:start+32] for name, value in obs.items()}
            tensors = frozen_readout(parent, batch)
            if inspect and checks is None:
                checks = audit(parent, adapter, batch, *tensors)
                print('audit:', checks, flush=True)
            for name, value in zip(('decoder','tokens','valid','normalized_mean'),tensors,strict=True):
                features[name].append(value)
        print('frozen features week', week, 'plays', entry['plays'], flush=True)
    data = {name: torch.cat(parts) for name, parts in features.items()}
    metadata = {name: np.concatenate(parts) for name, parts in metadata.items()}
    rd.require(all(value.shape[0] == len(metadata['keys']) for value in data.values()), 'Feature alignment failure')
    return data, metadata, checks


def train(data, norm, adapter):
    clock = time.monotonic(); shuffle = np.random.default_rng(20261128); order_hash = hashlib.sha256()
    opt = torch.optim.AdamW(adapter.parameters(), lr=.0003, weight_decay=.0001)
    device = data['decoder'].device
    mean, std = [torch.tensor([norm[key][axis] for axis in ('dx','dy')], device=device) for key in ('target_mean','target_std')]
    target = data['displacement'] - (data['normalized_mean']*std + mean)
    mask = torch.arange(48,device=device)[None] < data['horizon'][:,None]
    rd.require(target.shape == (40981,48,2) and mask.sum().item() == 498849, 'Invalid training split')
    trace = []; updates = 0
    for epoch in range(1,9):
        order = shuffle.permutation(len(mask)); order_hash.update(order.tobytes()); total = 0.; count = 0
        for idx in torch.from_numpy(order).to(device).split(256):
            selected = mask[idx]; correction = adapter(data['decoder'][idx],data['tokens'][idx],data['valid'][idx])
            errors = (correction-target[idx]).square().sum(-1)
            numerator = errors.masked_fill(~selected, 0).sum(); denom = selected.sum()*2
            loss = numerator/denom; opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1., error_if_nonfinite=True)
            opt.step(); updates += 1; total += numerator.item(); count += denom.item()
        rd.require(count == 997698 and np.isfinite(total), 'Incorrect coverage or nonfinite training loss')
        summary = dict(epoch=epoch, train_rmse_yards=(total/count)**.5, elapsed_s=time.monotonic()-clock)
        trace.append(summary); print(summary, flush=True)
    return dict(epochs=trace, updates=updates, shuffle_sha256=order_hash.hexdigest(), tracks=len(mask),
                frames=int(mask.sum().item()), parameters=sum(p.numel() for p in adapter.parameters()))


@torch.no_grad()
def forecast(data, meta, norm, adapter):
    rows = np.arange(len(meta['keys'])); horizons = data['horizon'].cpu().numpy()
    corrections = torch.cat([adapter(data['decoder'][i:i+256],data['tokens'][i:i+256],data['valid'][i:i+256])
                             for i in range(0, len(rows), 256)]).cpu().numpy()
    track, step = np.nonzero(np.arange(48)[None] < horizons[:,None])
    result = pd.DataFrame(meta['keys'][track],columns=rd.KEYS[:3]); result['frame_id'] = step+1
    mean, std = [np.array([norm[key][axis] for axis in ('dx','dy')]) for key in ('target_mean','target_std')]
    displacement = data['normalized_mean'].cpu().numpy()[track,step].astype(np.float64)*std+mean
    base = meta['release'][track] + meta['sign'][track,None]*displacement
    result[['parent_x','parent_y']] = base
    result[['adapted_x','adapted_y']] = base + meta['sign'][track,None]*corrections[track,step]
    rd.require(np.isfinite(result.to_numpy()).all() and len(result) == 62758 and not result.duplicated(rd.KEYS).any(),
               'Invalid forecast table')
    return result.sort_values(rd.KEYS,ignore_index=True)


def run(arm, root):
    gpu = os.environ['CUDA_VISIBLE_DEVICES']; rd.require(gpu == {'six_tokens':'2','repeat_final':'3'}[arm], 'Unexpected GPU')
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False; torch.use_deterministic_algorithms(True)
    parent, norm = gaussian(); parent.to('cuda'); torch.manual_seed(0); adapter = HorizonHistory(arm).cuda()
    rd.require(not any(p.requires_grad for p in parent.parameters()) and not parent.training, 'Parent must stay frozen')
    packed = root/'packed'; manifest = read(packed/'manifest.json')
    rd.require(manifest['protocol_sha256'] == rd.sha(HERE/'protocol.md') == PROTO and manifest['gaussian_sha256'] == GAUSSIAN_SHA
               and manifest['pack_sha256'] == rd.sha(HERE/'pack.py'), 'Input or protocol identity mismatch')
    out = root/arm; out.mkdir(exist_ok=False); start = time.monotonic(); parent_hash = tensor_hash(parent)
    launch = dict(arm=arm, gpu=gpu, device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  cuda=torch.version.cuda, pid=os.getpid(), utc=now(), command=sys.argv, source_sha256=source_hashes(),
                  parent_weights_sha256=GAUSSIAN_SHA, packed_manifest_sha256=rd.sha(packed/'manifest.json'),
                  initial_sha256=tensor_hash(adapter), protocol_sha256=PROTO)
    rd.write_json(out/'launch.json', launch); print('launch:', arm, gpu, launch['utc'], flush=True)
    data, _, checks = collect(range(1,17),packed,manifest,parent,adapter,'cuda',inspect=True)
    summary = train(data, norm, adapter)
    del data
    ck = out/'adapter.pt'; torch.save({'arm':arm,'state_dict':adapter.cpu().state_dict(),'protocol_sha256':PROTO},ck)
    rd.require(tensor_hash(parent) == parent_hash, 'Frozen parent changed')
    rd.write_json(out/'fit.json', dict(launch_sha256=rd.sha(out/'launch.json'), weights_sha256=rd.sha(ck),
                  parent_tensor_sha256=parent_hash, audit=checks, elapsed_s=time.monotonic()-start, ended=now(), **summary))
    replay = rd.serving.load_pinned(ck,rd.sha(ck)); loaded = HorizonHistory(arm); loaded.load_state_dict(replay['state_dict']); loaded.cuda().eval()
    data, meta, _ = collect(range(17,19),packed,manifest,parent,loaded,'cuda')
    result = forecast(data,meta,norm,loaded); path = out/'forecasts.parquet'; result.to_parquet(path,index=False)
    rd.write_json(out/'seal.json',dict(fit_sha256=rd.sha(out/'fit.json'), forecast_sha256=rd.sha(path),
                  utc=now(), rows=len(result), games=result.game_id.nunique(), elapsed_s=time.monotonic()-start))
    print('sealed', len(result), 'forecasts; elapsed_s', time.monotonic()-start, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm',choices=ARMS); parser.add_argument('root',type=Path)
    args = parser.parse_args(); run(args.arm,args.root)
