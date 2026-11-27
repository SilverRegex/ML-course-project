"""Fit one of two objectives from identical initial parameters on identical batches."""
import hashlib
import json
import os
import resource
import sys
import time
import numpy as np
import torch
from ordinal import ROOT,HERE,OUT,PROTOCOL,CACHE_SHA,OrdinalReadout,make_grid,representation,save_json,sha


def fit(arm):
    if arm not in ('brier','mse') or os.environ.get('CUDA_VISIBLE_DEVICES')!='': raise ValueError('Unknown fit or non-CPU environment')
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    started=time.monotonic();cpu=time.process_time()
    path=ROOT/'runtime/phase_decoder/training.npz'
    assert sha(HERE/'protocol.md')==PROTOCOL and sha(path)==CACHE_SHA
    receipt=json.loads((ROOT/'research/phase_decoder/extraction.json').read_text());assert receipt['features_sha256']==CACHE_SHA and receipt['weeks']==list(range(1,17))
    with np.load(path) as z:
        x=torch.from_numpy(z['features']); r=torch.from_numpy(z['error']); length=torch.from_numpy(z['length']); plays=z['plays']
    valid=torch.arange(48)[None]<length[:,None]; n=int(valid.sum()); assert n==498849 and len(x)==40981 and x.shape[-1]==269
    truth=r[valid].numpy(); assert np.isfinite(truth).all(); grid=make_grid(truth)
    torch.random.default_generator.manual_seed(531); model=OrdinalReadout(grid)
    def paramhash():return hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()
    initial=paramhash(); opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
    assert np.array_equal(np.unique(plays),np.arange(12544)) and np.all(np.diff(plays)>=0)
    by_play=np.split(np.arange(len(x)),np.searchsorted(plays,np.arange(1,12544)))
    order_hash=hashlib.sha256(); history=[]; steps=0
    for epoch in range(12):
        order=np.random.default_rng(20261128+epoch).permutation(12544);order_hash.update(order.astype('<i8').tobytes()); total=0.; seen=0
        for batch in order.reshape(196,64):
            idx=np.concatenate([by_play[i] for i in batch]); m,p,i,t=model(x[idx],length[idx]); y=r[idx[i.numpy()],t]
            terms=model.brier(p,y) if arm=='brier' else (m-y).square(); loss=terms.sum()/(2*n/196)
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),10.,error_if_nonfinite=True);opt.step()
            steps+=1;seen+=len(y);total+=terms.detach().sum().item()
        assert seen==n; history.append(total/(2*n));print(f'{arm} pass {epoch+1}/12: {seen} valid rows; objective {history[-1]:.8f}; wall {time.monotonic()-started:.1f}s',flush=True)
    state=OUT/f'{arm}.pt';torch.save(dict(state=model.state_dict(),grid=grid,arm=arm,protocol=PROTOCOL,cache=CACHE_SHA),state)
    save_json(HERE/f'{arm}_fit.json',dict(arm=arm,grid=grid,representation_train=representation(grid,truth),states_sha256=sha(state),initial_sha256=initial,ending_sha256=paramhash(),order_sha256=order_hash.hexdigest(),updates=steps,parameters=sum(p.numel() for p in model.parameters()),loss_by_pass=history,torch_threads=2,elapsed_seconds=time.monotonic()-started,cpu_seconds=time.process_time()-cpu,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,source_sha256={f:sha(HERE/f) for f in ['protocol.md','ordinal.py','fit.py']}))


if __name__=='__main__':fit(sys.argv[1])
