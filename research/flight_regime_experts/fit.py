"""Fit one preregistered equal-budget continuation; export only the adapter EMA."""
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, default_collate

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src'), str(ROOT/'scripts')]
from fit_leading_normalization import PINNED_CACHE_SHA256, apply_normalization, verify_cache_binding
from nfl_flight_regime import FlightRegimeExperts, native_outputs, native_states
from nfl_leading_dataset import LeadingPlayDataset
from nfl_leading_objectives import leading_objective
from nfl_reference_predict import SOURCE, SOURCE_SHA256, _load_reference
from research.context_suffix.run import GAUSSIAN_SHA, gaussian, rd

PROTO = '5e8e350e4e0edbc6a734a2c9c1841499c200b17fe96d8f22e2232ea4d43c8674'
ARMS = {'routed':'4', 'average':'5'}
KEYS = ('index','dynamic','static','player_mask','requested_player_mask','forecast_horizon','forecast_shift',
        'target','auxiliary_target','target_mask')
check, sha, dump = rd.require, rd.sha, rd.write_json


def read(path):
    return json.loads(path.read_bytes())


def configure(card):
    check(sha(HERE/'protocol.md') == PROTO and os.environ['CUDA_VISIBLE_DEVICES'] == card, 'Wrong protocol/device')
    uuid, used = subprocess.check_output(['nvidia-smi','-i',card,'--query-gpu=uuid,memory.used',
                                          '--format=csv,noheader,nounits'],text=True).strip().split(', ')
    check(int(used) < 200, 'Designated GPU already occupied: '+card)
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False; torch.use_deterministic_algorithms(True)
    return dict(local_gpu=card, uuid=uuid, name=torch.cuda.get_device_name(), torch=str(torch.__version__),
                cuda=torch.version.cuda, argv=sys.argv, pid=os.getpid(), started_unix=time.time())


def tensor_hash(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode()); digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def source_hashes():
    paths = [Path(__file__), HERE/'protocol.md', SOURCE, ROOT/'src/nfl_champion.py', ROOT/'src/nfl_flight_regime.py',
             ROOT/'src/nfl_leading_objectives.py', ROOT/'src/nfl_losses.py', ROOT/'src/nfl_leading_dataset.py',
             ROOT/'src/nfl_reference_predict.py', ROOT/'scripts/fit_leading_normalization.py', ROOT/'research/context_suffix/run.py']
    return {str(path.relative_to(ROOT)):sha(path) for path in paths}


def training(norm):
    path = ROOT/'data/cache/leading_reference/data.pkl'; check(sha(path) == PINNED_CACHE_SHA256, 'Wrong data cache')
    with path.open('rb') as stream:
        cache = pickle.load(stream)
    reference, config = _load_reference(SOURCE); verify_cache_binding(norm, cache)
    check(cache['source_sha256'] == SOURCE_SHA256 and cache['source_configuration'] == json.loads(json.dumps(dict(config))),
          'Wrong source augmentation')
    frame = cache['training']; check(len(frame) == 12544 and frame.game_play_id.is_unique and set(frame.week)==set(range(1,17)),
                                     'Wrong training plays')
    horizons = torch.tensor([cache['data'][key]['o_data'].shape[1] for key in frame.game_play_id])
    return LeadingPlayDataset(apply_normalization(reference,norm), config, frame, cache['data'], train=True, seed=0), horizons


def collate(samples):
    return {name:default_collate([sample[name] for sample in samples]) for name in KEYS}


def fit(arm, root):
    check(root.resolve().is_relative_to(HERE), 'Keep all outputs local'); out = root/arm; out.mkdir(exist_ok=False)
    launch = configure(ARMS[arm]); parent, norm = gaussian(); parent.cuda()
    check(not parent.training and all(not param.requires_grad for param in parent.parameters()), 'Parent is not frozen')
    torch.manual_seed(0); adapter = FlightRegimeExperts(arm=='routed').cuda(); ema = deepcopy(adapter).requires_grad_(False)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=.0003, weight_decay=.0001)
    initial = tensor_hash(adapter); frozen = tensor_hash(parent)
    dump(out/'launch.json', dict(**launch, arm=arm, protocol=PROTO, sources=source_hashes(), initial_sha256=initial,
                                parent=GAUSSIAN_SHA, parent_tensor_sha256=frozen, cache=PINNED_CACHE_SHA256,
                                normalization=norm['contract_sha256'], seed=0))
    data, horizons = training(norm); trace = []; updates = 0; delta = None
    for epoch in (121, 122):
        data.epoch = epoch; order = np.random.default_rng(epoch).permutation(len(data)); start = time.monotonic()
        loader = DataLoader(data, batch_size=64, sampler=order.tolist(), num_workers=8, collate_fn=collate,
                            multiprocessing_context='fork', prefetch_factor=2)
        digest = hashlib.sha256(); shifted = rows = original_rows = 0; weighted_loss = 0.
        for step, cpu in enumerate(loader,1):
            for name in KEYS:
                digest.update(cpu[name].contiguous().numpy().tobytes())
            duration = cpu['forecast_horizon'] - cpu['forecast_shift']; requested = cpu['requested_player_mask']
            check(torch.equal(duration,horizons[cpu['index']]) and torch.equal(cpu['index'],torch.as_tensor(order[64*(step-1):64*step]))
                  and torch.equal(cpu['target_mask'], requested[...,None] & (torch.arange(48)<cpu['forecast_horizon'][:,None,None])),
                  'Source duration, order, or native mask mismatch')
            shifted += int((cpu['forecast_shift']>0).sum()); original_rows += int((requested.sum(1)*duration).sum())
            batch = {name:value.cuda() for name,value in cpu.items() if name != 'index'}
            inputs = {name:batch[name] for name in ('dynamic','static','player_mask')}
            with torch.no_grad():
                states = native_states(parent,inputs)
            outputs = native_outputs(parent,adapter(states,batch['forecast_horizon'],batch['forecast_shift']))
            if updates == 0:
                with torch.no_grad():
                    base = parent(inputs)
                    delta = {name:float((base[name]-outputs[name]).abs().max()) for name in outputs}
                check(max(delta.values()) == 0, 'Zero residual does not exactly reproduce all native heads')
            loss = leading_objective(outputs,batch,kind='gaussian')['loss']; optimizer.zero_grad(set_to_none=True)
            loss.backward(); torch.nn.utils.clip_grad_norm_(adapter.parameters(),1.,error_if_nonfinite=True); optimizer.step()
            with torch.no_grad():
                for shadow, live in zip(ema.parameters(),adapter.parameters(),strict=True):
                    shadow.lerp_(live,.02)
            count = int(cpu['target_mask'].sum()); rows += count; weighted_loss += float(loss.detach())*count; updates += 1
            if step == 1 or step % 49 == 0:
                print(arm, f'pass {epoch}: {step}/196; total {updates}/392; {time.monotonic()-start:.1f}s',flush=True)
        check(step == 196 and original_rows == 498849 and 0<shifted<len(data), 'Incomplete augmented pass')
        trace.append(dict(pass_number=epoch, updates=step, original_rows=original_rows, augmented_rows=rows,
                          shifted_plays=shifted, data_sha256=digest.hexdigest(), gaussian_loss=weighted_loss/rows,
                          seconds=time.monotonic()-start))
    check(tensor_hash(parent)==frozen and tensor_hash(ema)!=initial and updates==392, 'Unexpected final state')
    path = out/'experts.pt'; torch.save(dict(weights=ema.cpu().state_dict(),arm=arm,seed=0,protocol=PROTO,parent=GAUSSIAN_SHA),path)
    dump(out/'fit.json',dict(arm=arm, updates=updates, passes=trace, launch_sha256=sha(out/'launch.json'),
                             parameters=sum(param.numel() for param in adapter.parameters()), parent_parameters=sum(param.numel() for param in parent.parameters()),
                             final_sha256=sha(path), unchanged_parent_sha256=frozen, initial_native_max_error=delta,
                             ended_unix=time.time(), peak_cuda_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('arm',choices=ARMS); parser.add_argument('root',type=Path)
    args=parser.parse_args(); fit(args.arm,args.root)
