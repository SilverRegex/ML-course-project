"""Learn the support design and the state-conditioned release readout on training plays only."""
import argparse
import hashlib
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from episodes import ARMS,COLS,HERE,KEYS,PROTOCOL,RUNTIME,SOURCE,ReleaseAdapter,assemble,manifest,require,sha,tensor,write_json


def fit(output):
    require(os.getenv('CUDA_VISIBLE_DEVICES')=='','CPU only');m=manifest();output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    paths=[SOURCE/f'train_{s}.parquet' for s in ('features','labels')]
    require(all(sha(p)==m['artifacts'][p.name] for p in paths),'Wrong training artifacts')
    ep=assemble(pd.read_parquet(paths[0],columns=COLS));raw=pd.read_parquet(paths[1]).sort_values(KEYS,ignore_index=True)
    require(ep.frame[KEYS].equals(raw[KEYS]) and set(ep.frame.week)==set(range(1,17)) and ep.frame.game_id.nunique()==240
            and len(ep.eligible)==12544 and len(raw)==498849,'Unexpected training universe')
    target=tensor((raw[['x','y']].to_numpy()-ep.frame[['pred_x','pred_y']].to_numpy())*ep.signs)
    first=ep.frame.frame_id.eq(1);good=ep.frame.loc[first,'eligible'].to_numpy();roles=ep.support[:,0,0].numpy()
    means=torch.stack([ep.errors[good & (roles==i)].double().mean(0).float() for i in (0,1)])
    fits={}
    for arm in ARMS:
        start=time.monotonic();torch.random.default_generator.manual_seed(713);rng=np.random.default_rng(713)
        model=ReleaseAdapter(means);initial=hashlib.sha256(b''.join(v.detach().numpy().tobytes() for v in model.state_dict().values())).hexdigest()
        opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001);epochs=[];orders=hashlib.sha256()
        for epoch in range(1,13):
            idx=rng.permutation(len(ep.eligible));orders.update(idx.tobytes());count=steps=0;sse=0.
            for lo in range(0,len(idx),96):
                rows,b=ep.batch(idx[lo:lo+96]);opt.zero_grad(set_to_none=True)
                corr,_=model(*b,arm=='observed_support');loss=(corr-target[rows]).square().mean()
                require(torch.isfinite(loss),'Nonfinite training objective');loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
                count+=len(rows);steps+=1;sse+=float(loss.detach())*len(rows)
            require(count==len(raw),'Missed training rows');epochs.append(dict(epoch=epoch,updates=steps,rows=count,mse=sse/count))
            print(f'{arm}: pass {epoch}/12, MSE {sse/count:.6f}, elapsed {time.monotonic()-start:.1f}s',flush=True)
        path=output/(arm+'.pt');torch.save(dict(arm=arm,protocol_sha256=PROTOCOL,state_dict=model.state_dict()),path)
        fits[arm]=dict(seconds=time.monotonic()-start,epochs=epochs,updates=sum(v['updates'] for v in epochs),initial_sha256=initial,
                       shuffle_sha256=orders.hexdigest(),parameters=sum(p.numel() for p in model.parameters()),checkpoint_sha256=sha(path))
    require(all(fits[ARMS[0]][k]==fits[ARMS[1]][k] for k in ('initial_sha256','shuffle_sha256','updates','parameters')),'Unmatched arms')
    write_json(output/'fit.json',dict(protocol_sha256=PROTOCOL,training_games=240,plays=len(ep.eligible),eligible_plays=int(ep.eligible.sum()),
               rows=len(raw),eligible_rows=int(ep.frame.eligible.sum()),support_vectors=int(good.sum())*4,seed=713,threads=2,batch_plays=96,
               role_support_means=means.tolist(),fits=fits,inputs={p.name:sha(p) for p in paths},
               code_sha256={p.name:sha(p) for p in (Path(__file__),HERE/'episodes.py')}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=RUNTIME/'fit');fit(p.parse_args().output)
