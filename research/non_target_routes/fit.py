"""Matched defender corrections on cross-fitted runner continuations."""
import argparse
import hashlib
import json
import os
import time
import resource

import numpy as np
import torch
from torch import nn
from contexts import FEATURE_DIM
from data import ARM, BASE, HERE, OUT, PROTOCOL, dump, sha


class DefenderHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.network=nn.Sequential(nn.Linear(FEATURE_DIM,48),nn.SiLU(),nn.Linear(48,2))
        nn.init.zeros_(self.network[-1].weight); nn.init.zeros_(self.network[-1].bias)

    def forward(self, features, seconds, assigned):
        return (2*seconds[:,None]*self.network(features).tanh()).masked_fill(~assigned[:,None],0.)


def weight_hash(head):
    return hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in head.parameters())).hexdigest()


def fit(arm):
    if len(os.sched_getaffinity(0))>5 or os.getenv('CUDA_VISIBLE_DEVICES')!='' or sha(HERE/'protocol.md')!=PROTOCOL:raise ValueError('CPU budget or protocol changed')
    torch.set_num_threads(2); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    torch.random.default_generator.manual_seed(911); start=time.monotonic();cpu=time.process_time()
    receipt=json.loads((HERE/'train_features.json').read_text());file=OUT/'train.npz'
    if receipt['features_sha256']!=sha(file) or receipt['prior_sha256']!=sha(OUT/'runner_ridges.npz'):raise ValueError('Unverified feature or prior artifact')
    with np.load(file) as z:
        x,y,t,valid=[torch.from_numpy(z[k]) for k in (arm,'target','time','available')]; segments=z['segments']
    if len(segments)!=12544 or len(x)!=356646 or segments.sum()!=len(x):raise ValueError('Expected full training split')
    tracks=np.split(np.arange(len(x)),segments.cumsum()[:-1]);head=DefenderHead();initial=weight_hash(head)
    if head(x[:128],t[:128],valid[:128]).count_nonzero():raise ValueError('Initial forecast differs from role base')
    opt=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.0001);epochs=[];updates=0
    for e in range(16):
        order=np.random.default_rng(28120+e).permutation(len(tracks));rows=0;total=0.
        for plays in order.reshape(98,128):
            idx=torch.from_numpy(np.concatenate([tracks[j] for j in plays]));opt.zero_grad(set_to_none=True)
            sse=(head(x[idx],t[idx],valid[idx])-y[idx]).square().sum();loss=sse/(2*len(x)/98)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training loss')
            loss.backward();nn.utils.clip_grad_norm_(head.parameters(),5.,error_if_nonfinite=True);opt.step()
            total+=sse.detach().item();updates+=1;rows+=len(idx)
        if rows!=len(x):raise ValueError('Lost training exposure')
        epochs.append(dict(epoch=e+1,play_order_sha256=hashlib.sha256(order.tobytes()).hexdigest(),rows=rows,mse_yards2=total/(2*rows)))
        print(f'{arm}: epoch {e+1}/16, {updates} updates, {time.monotonic()-start:.1f}s',flush=True)
    if updates!=1568 or not all(p.isfinite().all() for p in head.parameters()) or weight_hash(head)==initial:raise ValueError('Final head invalid')
    dest=OUT/f'{arm}.pt';torch.save(dict(arm=arm,state_dict=head.state_dict(),protocol_sha256=PROTOCOL,role_sha256=BASE,prior_sha256=receipt['prior_sha256']),dest)
    dump(HERE/f'{arm}_fit.json',dict(arm=arm,epochs=epochs,updates=updates,parameters=sum(p.numel() for p in head.parameters()),
        initial_sha256=initial,weights_sha256=sha(dest),features_sha256=receipt['features_sha256'],cpu_affinity=sorted(os.sched_getaffinity(0)),
        torch_threads=2,wall_seconds=time.monotonic()-start,cpu_seconds=time.process_time()-cpu,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('arm',choices=ARM);fit(parser.parse_args().arm)
