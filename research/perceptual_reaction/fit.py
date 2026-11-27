"""Identical reaction and response networks, differing only in the gate inputs and view factor."""
import argparse
import hashlib
import json
import os
import resource
import time

import numpy as np
import torch
from torch import nn
from data import HERE, OUT, REG, MODES, HEAD_SHA, ROLE_SHA, dump, guard, sha


class Reaction(nn.Module):
    def __init__(self, mode):
        super().__init__()
        if mode not in MODES: raise ValueError('Unknown gate')
        self.mode = mode
        self.gate = nn.Sequential(nn.Linear(8,32),nn.SiLU(),nn.Linear(32,1))
        self.response = nn.Sequential(nn.Linear(8,48),nn.SiLU(),nn.Linear(48,3))
        for layer in (self.gate[-1],self.response[-1]):
            nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)

    def forward(self,x):
        common=x[...,:4]
        gate_extra=x[...,8:12] if self.mode=='view' else x[...,4:8]
        log_multiplier=1.5*self.gate(torch.cat([common,gate_extra],-1)).squeeze(-1).tanh()
        rate=x[...,23]*log_multiplier.exp()
        if self.mode=='view': rate=rate*x[...,22]
        # The gate at frame k uses cumulative exposure only through frame k-2.
        past=torch.nn.functional.pad((.1*rate).cumsum(1),(2,0))[:,:x.shape[1]]
        reaction=-torch.expm1(-past)
        coefficients=self.response(torch.cat([common,x[...,12:16]],-1)).tanh()
        movement=(coefficients[...,None]*x[...,16:22].reshape(*x.shape[:2],3,2)).mean(-2)
        return (6*common[...,0]*reaction)[...,None]*movement,reaction


class Packed:
    def __init__(self, x, hs, y=None):
        self.x=torch.from_numpy(x);self.h=np.asarray(hs);self.start=np.r_[0,self.h.cumsum()[:-1]]
        self.y=torch.from_numpy(y) if y is not None else None
        if self.h.sum()!=len(self.x) or self.x.shape[-1]!=24 or np.min(self.h)<1:raise ValueError('Malformed packed tracks')

    def batch(self, ids):
        t=np.arange(self.h[ids].max());valid=t[None]<self.h[ids,None]
        ix=torch.from_numpy(np.where(valid,self.start[ids,None]+t[None],0))
        # Padded rows repeat a finite frame; forward's strictly prefix recurrence
        # and the explicit output mask exclude them from predictions and loss.
        return self.x[ix],torch.from_numpy(valid), None if self.y is None else self.y[ix]


def fingerprint(model):
    return hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()


def fit(mode):
    guard();torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    torch.random.default_generator.manual_seed(361);start=time.monotonic(); cpu=time.process_time()
    rec=json.loads((HERE/'training_data.json').read_text()); path=OUT/'train.npz'
    if sha(path)!=rec['training_sha256'] or rec['protocol_sha256']!=REG: raise ValueError('Training source mismatch')
    with np.load(path) as data:
        tracks=Packed(data['x'],data['hs'],data['y']);play_ids=data['plays']
    by_play=np.split(np.arange(len(play_ids)),np.searchsorted(play_ids,np.arange(1,12544)))
    model=Reaction(mode); initial=fingerprint(model);epochs=[];updates=0
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    for epoch in range(12):
        order=np.random.default_rng(28410+epoch).permutation(12544);rows=0;total=0.
        for plays in order.reshape(98,128):
            ids=np.concatenate([by_play[j] for j in plays]); x,valid,y=tracks.batch(ids)
            opt.zero_grad(set_to_none=True);d,g=model(x)
            if updates==0 and d.count_nonzero():raise ValueError('Correction does not start at zero')
            err=d[valid]-y[valid];sse=err.square().sum();loss=sse/(2*len(tracks.x)/98)
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);opt.step()
            updates+=1;rows+=len(err);total+=sse.detach().item()
        if rows!=356646:raise ValueError('Training rows lost')
        epochs.append(dict(pass_number=epoch+1,order_sha256=hashlib.sha256(order.tobytes()).hexdigest(),rows=rows,mse_yards2=total/(2*rows)))
        print(f'{mode} pass {epoch+1}/12 ({updates} updates), {time.monotonic()-start:.1f}s',flush=True)
    if updates!=1176 or initial==fingerprint(model) or not all(v.isfinite().all() for v in model.parameters()):raise ValueError('Invalid final model')
    dest=OUT/f'{mode}.pt';torch.save(dict(mode=mode,state_dict=model.state_dict(),protocol=REG,role=ROLE_SHA,moving=HEAD_SHA),dest)
    dump(HERE/f'{mode}_fit.json',dict(mode=mode,parameters=sum(p.numel() for p in model.parameters()),updates=updates,passes=epochs,
        initial_sha256=initial,final_sha256=fingerprint(model),head_sha256=sha(dest),protocol_sha256=REG,training_sha256=rec['training_sha256'],
        source_sha256=sha(HERE/'fit.py'),wall_seconds=time.monotonic()-start,cpu_seconds=time.process_time()-cpu,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,torch_threads=2,affinity=sorted(os.sched_getaffinity(0))))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=MODES);fit(p.parse_args().mode)
