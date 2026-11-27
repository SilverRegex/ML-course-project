"""Fit all three registered primary objectives on identical frozen champion features."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from scene import ARMS,HERE,PARENT,PHASE_HASH,PROTOCOL,ROOT,RUNTIME,SceneHead,configure,objective,require,sanity,sha,write_json


def run(output):
    configure();output.mkdir(parents=True,exist_ok=False);checks=sanity()
    receipt=ROOT/'research/phase_decoder/extraction.json';require(sha(receipt)==PHASE_HASH,'Wrong feature receipt')
    rec=json.loads(receipt.read_bytes());path=ROOT/'runtime/phase_decoder/training.npz'
    require(sha(path)==rec['features_sha256'] and rec['checkpoint_sha256']==PARENT and rec['weeks']==list(range(1,17)),'Wrong training extraction')
    with np.load(path) as src:
        feats,err,lens,play=[torch.from_numpy(src[k]) for k in ('features','error','length','plays')]
    count=torch.bincount(play);start=count.cumsum(0)-count;slot=torch.arange(len(play))-start[play]
    require(len(count)==12544 and int(lens.sum())==498849 and len(lens)==40981 and count.min()>0 and torch.equal(play,torch.repeat_interleave(torch.arange(len(count)),count)),'Training roster mismatch')
    shape=(len(count),int(count.max()));x=torch.zeros(*shape,269);y=torch.zeros(*shape,48,2);length=torch.zeros(shape,dtype=torch.long)
    x[play,slot]=feats;y[play,slot]=err;length[play,slot]=lens
    results={}
    for arm in ARMS:
        torch.random.default_generator.manual_seed(37);rng=np.random.default_rng(37);model=SceneHead()
        initial=hashlib.sha256(b''.join(v.detach().numpy().tobytes() for v in model.state_dict().values())).hexdigest()
        optimizer=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.0001);history=[];tick=time.monotonic();orders=hashlib.sha256()
        for epoch in range(1,9):
            order=rng.permutation(len(count));orders.update(order.tobytes());rows=0;weighted=0.
            for ix in order.reshape(-1,64):
                p=int(count[ix].max());paths,logits,mask=model(x[ix,:p],length[ix,:p]);truth=y[ix,:p,:mask.shape[2]]
                loss=objective(arm,paths,logits,truth,mask);require(torch.isfinite(loss),'Nonfinite training objective')
                optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),10.,error_if_nonfinite=True);optimizer.step()
                n=int(mask.sum());rows+=n;weighted+=float(loss.detach())*n
            require(rows==498849,'Incomplete player-frame coverage');history.append(dict(epoch=epoch,rows=rows,updates=196,objective=weighted/rows))
            print(f'{arm}, pass {epoch}/8, objective {weighted/rows:.7f}, {time.monotonic()-tick:.1f}s',flush=True)
        dest=output/(arm+'.pt');torch.save(dict(state_dict=model.state_dict(),arm=arm,protocol_sha256=PROTOCOL),dest)
        results[arm]=dict(seconds=time.monotonic()-tick,epochs=history,updates=1568,initial_sha256=initial,shuffle_sha256=orders.hexdigest(),
                          checkpoint_sha256=sha(dest),parameters=sum(p.numel() for p in model.parameters()))
    require(all(len({v[k] for v in results.values()})==1 for k in ('initial_sha256','shuffle_sha256','updates','parameters')),'Unmatched fits')
    write_json(output/'fit.json',dict(protocol_sha256=PROTOCOL,source_sha256=PARENT,training_features_sha256=rec['features_sha256'],
               training_plays=len(count),training_tracks=len(lens),training_rows=498849,seed=37,math_threads=4,fits=results,checks=checks,
               code_sha256={p.name:sha(p) for p in [Path(__file__),HERE/'scene.py']}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=RUNTIME/'fit');run(p.parse_args().output)
