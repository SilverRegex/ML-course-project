"""Train two identical four-atom heads using only role-plus-corridor release features and training outcomes."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from release_data import (ARMS,HEAD_CODE,HERE,KEYS,PILOT_SHA,PROTOCOL,ROOT,RUNTIME,SceneHead,configure,objective,
                          raw_table,release_week,require,roster,serving,sha,write_json)


def training_data():
    start=time.monotonic();frame,files=roster('training');cb=serving.RoleCorridorPredictor()
    by_key={};raw_hashes={}
    for week,group in frame.groupby('week'):
        raw=raw_table('input',week,group,files);labels=raw_table('output',week,group,files).sort_values(KEYS,ignore_index=True)
        for kind in ('input','output'):
            key=f'data/raw/train/{kind}_2023_w{week:02d}.csv';raw_hashes[key]=files[key]
        out=labels.groupby(KEYS[:2],sort=False).indices
        label_ids=labels.nfl_id.to_numpy();steps=labels.frame_id.to_numpy();xy=labels[['x','y']].to_numpy();rows=0
        for rec in release_week(cb,raw,group,week):
            p=rec.inputs;n,h=p.targets,p.horizon;ix=out[(rec.game,rec.play)]
            require(np.array_equal(label_ids[ix],np.repeat(p.ids[:n],h)) and np.array_equal(steps[ix],np.tile(np.arange(1,h+1),n)), 'Training labels misaligned with input-derived request')
            residual=(xy[ix].reshape(n,h,2)-rec.native)*(-1 if p.left else 1)
            require(np.isfinite(residual).all(),'Nonfinite physical residual');by_key[rec.game,rec.play]=(rec.features,residual.astype('float32'));rows+=n*h
        require(rows==len(labels),'Incomplete weekly labels')
        print(f'Week {week}: {len(group)} original releases, {rows} requested frames, {time.monotonic()-start:.1f}s',flush=True)
    require(len(by_key)==len(frame),'Incomplete training episodes')
    scenes=[by_key[key] for key in frame[KEYS[:2]].itertuples(index=False,name=None)]
    count=np.array([len(x) for x,_ in scenes]);shape=(len(count),int(count.max()))
    x=torch.zeros(*shape,269);y=torch.zeros(*shape,48,2);length=torch.zeros(shape,dtype=torch.long)
    for i,(f,target) in enumerate(scenes):
        n,h,_=target.shape;x[i,:n]=torch.from_numpy(f);y[i,:n,:h]=torch.from_numpy(target);length[i,:n]=h
    require(int(length.sum())==498849 and count.sum()==40981,'Training request counts changed')
    return x,y,length,count,dict(plays=len(frame),games=frame.game_id.nunique(),tracks=int(count.sum()),rows=int(length.sum()),weeks=list(range(1,17)),
                                 files_sha256=raw_hashes,seconds=time.monotonic()-start)


def fit(output):
    configure();output.mkdir(parents=True,exist_ok=False)
    prior_path=ROOT/'research/joint_energy_decoder/result.json';require(sha(prior_path)==PILOT_SHA,'Source pilot receipt changed')
    prior=json.loads(prior_path.read_bytes())['fit']['fits'];x,y,length,count,training=training_data();fitted={}
    for arm in ARMS:
        torch.random.default_generator.manual_seed(37);rng=np.random.default_rng(37);model=SceneHead()
        initial=hashlib.sha256(b''.join(v.detach().numpy().tobytes() for v in model.state_dict().values())).hexdigest()
        require(initial==prior[arm]['initial_sha256'],'Initialization differs from the prior experiment')
        optimizer=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.0001);history=[];start=time.monotonic();orders=hashlib.sha256()
        for epoch in range(1,9):
            ids=rng.permutation(len(count));orders.update(ids.tobytes());rows=0;loss_sum=0.
            for ix in ids.reshape(-1,64):
                p=int(count[ix].max());atoms,logits,mask=model(x[ix,:p],length[ix,:p]);target=y[ix,:p,:mask.shape[2]]
                loss=objective(arm,atoms,logits,target,mask);require(torch.isfinite(loss),'Nonfinite training objective')
                optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),10.,error_if_nonfinite=True);optimizer.step()
                n=int(mask.sum());rows+=n;loss_sum+=float(loss.detach())*n
            require(rows==498849,'Lost training rows');history.append(dict(epoch=epoch,updates=196,rows=rows,objective=loss_sum/rows))
            print(f'{arm} pass {epoch}/8, objective={loss_sum/rows:.7f}, {time.monotonic()-start:.1f}s',flush=True)
        path=output/(arm+'.pt');torch.save(dict(state_dict=model.state_dict(),arm=arm,protocol_sha256=PROTOCOL,role_sha256=serving.ROLE_SHA,corridor_sha256=serving.HEAD_SHA),path)
        fitted[arm]=dict(epochs=history,updates=sum(e['updates'] for e in history),parameters=sum(p.numel() for p in model.parameters()),initial_sha256=initial,
                         shuffle_sha256=orders.hexdigest(),checkpoint_sha256=sha(path),seconds=time.monotonic()-start)
        require(all(fitted[arm][k]==prior[arm][k] for k in ('updates','parameters','initial_sha256','shuffle_sha256')),'Unmatched original pilot')
    write_json(output/'fit.json',dict(protocol_sha256=PROTOCOL,training=training,fits=fitted,role_sha256=serving.ROLE_SHA,corridor_sha256=serving.HEAD_SHA,
               normalization_sha256=serving.NORM_SHA,head_source_sha256=HEAD_CODE,prior_result_sha256=PILOT_SHA,seed=37,math_threads=4,
               code_sha256={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),HERE/'release_data.py',Path(serving.__file__),ROOT/'research/flight_corridor/features.py',ROOT/'src/nfl_role_decomposition.py']}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=RUNTIME/'fit');fit(p.parse_args().output)
