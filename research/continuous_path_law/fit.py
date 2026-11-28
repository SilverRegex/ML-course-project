"""Rebuild frozen releases in RAM and fit two final-only readouts."""
import argparse
import hashlib
import time

import numpy as np
import torch

from common import ARMS, FREEZE, check, configure, content, dump, read, sha
from model import PathLaw, loss_for
from research.role_corridor_energy.fit import training_data
from scene import SceneHead


def run(seed):
    prior, dest = configure(seed)
    dest.mkdir(exist_ok=False)
    ref = read(prior/'fit/fit.json')
    device = torch.device('cuda:0')
    check(torch.cuda.device_count() == 1, 'Expected a single CUDA device')
    print(f'Seed {seed}: {torch.cuda.get_device_name(device)}, rebuilding original training releases', flush=True)
    features, targets, lengths, counts, training = training_data()
    check({key:value for key,value in training.items() if key != 'seconds'} ==
          {key:value for key,value in ref['training'].items() if key != 'seconds'}, 'Unmatched training source')
    length_array = lengths.numpy()
    features, targets, lengths = [tensor.to(device) for tensor in (features, targets, lengths)]
    metadata = {}
    for arm in ARMS:
        torch.manual_seed(37)
        model = PathLaw()
        initial = {name:content(tensor) for name,tensor in model.state_dict().items()}
        torch.manual_seed(37)
        check(all(torch.equal(first,second) for first,second in zip(model.embed.parameters(), SceneHead().embed.parameters(), strict=True)), 'Unmatched embedding')
        model.to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0005, weight_decay=.0001)
        permutations = np.random.default_rng(37)
        stream = torch.Generator(device=device).manual_seed(5347)
        order = hashlib.sha256()
        passes = []
        start = time.monotonic()
        for epoch in range(1,9):
            indices = permutations.permutation(len(counts))
            order.update(indices.tobytes())
            rows = updates = 0
            total = 0.
            for batch in indices.reshape(-1,64):
                players = int(counts[batch].max())
                steps = int(length_array[batch].max())
                frames = int(length_array[batch].sum())
                index = torch.from_numpy(batch).to(device)
                length = lengths[index,:players]
                curves = model(features[index,:players], length, steps)
                uniform = None if arm == 'mean_only' else 2*torch.rand(64,players,8,4,device=device,generator=stream,dtype=torch.float64)-1
                loss = loss_for(arm, curves, targets[index,:players,:steps], length, uniform)
                check(bool(torch.isfinite(loss)), 'Nonfinite objective')
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10., error_if_nonfinite=True)
                optimizer.step()
                rows += frames
                updates += 1
                total += float(loss.detach()) * frames
            check((rows,updates) == (498849,196), 'Missing training exposure')
            passes.append(dict(epoch=epoch, rows=rows, updates=updates, objective=total/rows))
            print(f'{arm} pass {epoch}/8: {total/rows:.8f}; {time.monotonic()-start:.1f}s',flush=True)
        check(order.hexdigest() == ref['fits']['player_energy']['shuffle_sha256'], 'Unmatched play permutations')
        state = model.cpu().state_dict()
        torch.save(dict(state=state, arm=arm, seed=seed, freeze=sha(FREEZE)), dest/f'{arm}.pt')
        metadata[arm] = dict(initial=initial, parameters=sum(param.numel() for param in model.parameters()),
                             updates=sum(row['updates'] for row in passes), passes=passes, shuffle=order.hexdigest(),
                             checkpoint=sha(dest/f'{arm}.pt'), seconds=time.monotonic()-start)
    check(metadata['mean_only']['initial'] == metadata['continuous']['initial'], 'Unmatched control initialization')
    dump(dest/'fit.json', dict(freeze=sha(FREEZE), seed=seed, training=training, arms=metadata,
                               torch=str(torch.__version__), device=torch.cuda.get_device_name(device), control_fit=sha(prior/'fit/fit.json')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('seed', type=int, choices=range(3))
    run(parser.parse_args().seed)
