"""One owned GPU, actual cached batch: bounded CUDA admission, never full training."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import time

import torch

from train_leading import make_model, compute_training_objective
from nfl_reference_predict import SOURCE, _load_reference
from nfl_leading_dataset import LeadingPlayDataset, leading_collate
from nfl_exploration_common import observation_inputs
from fit_leading_normalization import load_contract, apply_normalization, verify_cache_binding


ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--family', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--batch-size', type=int, default=8)
    args = p.parse_args()
    if not 2 <= args.batch_size <= 64:
        raise ValueError('Admission batch must be2..64')
    if not args.output.resolve().is_relative_to(ROOT) or args.output.exists():
        raise ValueError('Fresh workspace output required')
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    jobs = [v for v in json.loads(args.plan.read_text())['jobs'] if v['model'] == args.family]
    if not jobs:
        raise ValueError('Unknown admission family')
    cachefile = ROOT / 'data/cache/leading_reference/data.pkl'
    with cachefile.open('rb') as stream:
        checksum = hashlib.file_digest(stream, 'sha256').hexdigest()
    manifest = json.loads(cachefile.with_name('manifest.json').read_text())
    if checksum != manifest['cache_sha256']:
        raise ValueError('Cache checksum mismatch')
    with cachefile.open('rb') as stream:
        cache = pickle.load(stream)
    reference, cfg = _load_reference(SOURCE)
    contract = load_contract(ROOT / jobs[0]['normalization'], checksum)
    verify_cache_binding(contract, cache)
    reference = apply_normalization(reference, contract)
    dataset = LeadingPlayDataset(reference, cfg, cache['training'], cache['data'], train=True, seed=0)
    dataset.epoch = 1
    cpu = leading_collate([dataset[i] for i in range(args.batch_size)])
    batch = {k: v.to('cuda') for k, v in cpu.items()}
    results = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for job in jobs:
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        print(json.dumps({'event': 'start', 'job': job['name']}), flush=True)
        model = make_model(job['model'], hidden_dim=job['hidden_dim'], **job['controls']).cuda()
        optimizer = torch.optim.RAdam(model.parameters(), lr=job['learning_rate'])
        generator = torch.Generator(device='cpu').manual_seed(123)
        losses = []
        for _ in range(2):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            components = compute_training_objective(model, batch, family=job['model'],
                                                     kind=job['loss'], precision='float32',
                                                     noise_generator=generator)
            components['loss'].backward()
            grads = [v.grad for v in model.parameters() if v.grad is not None]
            if not grads or not all(torch.isfinite(v).all() for v in grads):
                raise FloatingPointError('Missing/nonfinite CUDA gradient')
            torch.nn.utils.clip_grad_norm_(model.parameters(), 200.)
            optimizer.step()
            losses.append(float(components['loss'].detach()))
        model.eval()
        with torch.inference_mode():
            predicted = model(observation_inputs(batch))['mean']
        if predicted.shape != batch['target'].shape or not torch.isfinite(predicted).all():
            raise FloatingPointError('Invalid CUDA inference output')
        torch.cuda.synchronize()
        result = {'job': job['name'], 'status': 'passed', 'losses_execution_only': losses,
                  'seconds': time.monotonic() - start,
                  'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                  'parameters': sum(v.numel() for v in model.parameters())}
        print(json.dumps(result), flush=True)
        results.append(result)
        del model, optimizer, components, predicted, grads
        torch.cuda.empty_cache()
    source_hashes = {}
    for file in [ROOT / 'scripts/train_leading.py', ROOT / 'scripts/check_discovery_cuda.py',
                 ROOT / 'scripts/fit_leading_normalization.py', *sorted((ROOT / 'src').glob('*.py'))]:
        source_hashes[str(file.relative_to(ROOT))] = hashlib.sha256(file.read_bytes()).hexdigest()
    output = {'status': 'passed', 'results': results, 'batch_size': args.batch_size,
              'source_sha256': source_hashes,
              'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
              'device': torch.cuda.get_device_name(0), 'cache_sha256': checksum,
              'normalization_contract_sha256': contract['contract_sha256'],
              'limitations': 'Two CUDA updates on one training batch; no convergence/accuracy/EMA/full-trainer replay certification.'}
    with args.output.open('x') as stream:
        stream.write(json.dumps(output, indent=2) + '\n')


if __name__ == '__main__':
    main()
