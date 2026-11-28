"""Transfer only the native Gaussian temporal stem; all other deployed tensors stay fixed."""
import argparse
from copy import deepcopy
import hashlib
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from motion import PROTO, Windows, latent, projection, schedule
from pack import HERE, ROOT, check, dump, read, sha
from research.flight_regime_experts.fit import GAUSSIAN_SHA, KEYS, collate, gaussian, leading_objective, tensor_hash, training

CARDS={'latent':'4','coordinate':'5','native':'5'}


def configure(card):
    check(os.environ['CUDA_VISIBLE_DEVICES']==card and sha(HERE/'protocol.md')==PROTO,'Wrong GPU/protocol')
    row=subprocess.check_output(['nvidia-smi','-i',card,'--query-gpu=uuid,memory.used','--format=csv,noheader,nounits'],text=True).strip().split(', ')
    check(int(row[1])<200,'Requested GPU occupied');torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True);return dict(card=card,uuid=row[0],cuda=torch.version.cuda,torch=str(torch.__version__),
                                                          device=torch.cuda.get_device_name(),pid=os.getpid(),command=sys.argv,start=time.time())


def identities():
    files=[HERE/name for name in ('pack.py','motion.py','train.py','protocol.md')]+[ROOT/name for name in
        ('src/nfl_champion.py','src/nfl_leading_dataset.py','src/nfl_leading_objectives.py','src/nfl_losses.py','research/context_suffix/run.py',
         'research/flight_regime_experts/fit.py','scripts/fit_leading_normalization.py')]
    return {str(path.relative_to(ROOT)):sha(path) for path in files}


def downstream(parent):
    checksum=hashlib.sha256()
    for name,value in parent.state_dict().items():
        if not name.startswith('sequence_stem.'):
            checksum.update(name.encode());checksum.update(value.detach().cpu().numpy().tobytes())
    return checksum.hexdigest()


def native_pass(parent,data,order,batch_size,optimizer,shadow=None):
    start=time.monotonic();digest=hashlib.sha256(); steps=rows=0;loss_sum=0.;shifted=0
    loader=DataLoader(data,batch_size=batch_size,sampler=order.tolist(),num_workers=7,collate_fn=collate,multiprocessing_context='fork')
    for cpu in loader:
        count=len(cpu['index']); check(np.array_equal(cpu['index'].numpy(),order[batch_size*steps:batch_size*steps+count]),'Unexpected native batch order')
        for name in KEYS:digest.update(cpu[name].numpy().tobytes())
        chunk={name:cpu[name].cuda() for name in ('dynamic','static','player_mask','target','target_mask','auxiliary_target')}
        output=parent({name:chunk[name] for name in ('dynamic','static','player_mask')})
        loss=leading_objective(output,chunk,kind='gaussian')['loss'];optimizer.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(parent.sequence_stem.parameters(),1.,error_if_nonfinite=True);optimizer.step();steps+=1
        if shadow is not None:
            with torch.no_grad():
                for average,live in zip(shadow.parameters(),parent.sequence_stem.parameters(),strict=True):average.lerp_(live,.02)
        shifted+=int((cpu['forecast_shift']>0).sum());nrows=int(cpu['target_mask'].sum());rows+=nrows;loss_sum+=loss.item()*nrows
        if steps%64==0:print(f'native loss updates {steps}/{len(loader)}; {time.monotonic()-start:.1f}s',flush=True)
    return dict(updates=steps,plays=len(order),supervised_player_frames=rows,shifted_plays=shifted,data_sha256=digest.hexdigest(),
                objective=loss_sum/rows,seconds=time.monotonic()-start)


def historical(arm,store,parent,teacher,head,optimizer,matrix):
    initial_teacher=tensor_hash(teacher);order,cuts,_=schedule(store.meta,1);start=time.monotonic();targets=[]
    for begin in range(0,len(order),32):
        section=slice(begin,begin+32);prefix,suffix,xy=store.batch(order[section],cuts[section])
        targets.append(latent(teacher,suffix,matrix) if arm=='latent' else xy)
    center=torch.cat(targets).double().mean(0).float();scale=torch.cat(targets).double().std(0,correction=0).clamp_min(.001).float();del targets
    calibration=dict(players=int(store.meta[:,2].sum()),center=center.tolist(),std=scale.tolist(),seconds=time.monotonic()-start)
    records=[]
    for epoch in range(1,5):
        start=time.monotonic();order,cuts,tag=schedule(store.meta,epoch);steps=players=0;weighted=0.
        for begin in range(0,len(order),32):
            section=slice(begin,begin+32);prefix,suffix,xy=store.batch(order[section],cuts[section]);target=latent(teacher,suffix,matrix) if arm=='latent' else xy
            output=head(parent.sequence_stem(prefix)[:,:,-1]);loss=(output-(target-center)/scale).square().mean()
            optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(list(parent.sequence_stem.parameters())+list(head.parameters()),1.,error_if_nonfinite=True);optimizer.step()
            steps+=1;players+=len(prefix);weighted+=loss.item()*len(prefix)
            if steps%64==0:print(arm,'pretraining',epoch,'update',steps,'/258',flush=True)
        check(players==101454 and steps==258,'Incomplete all-player cut exposure')
        records.append(dict(epoch=epoch,updates=steps,plays=len(order),players=players,supervised_player_frames=players*15,
                            schedule_sha256=tag,objective=weighted/players,seconds=time.monotonic()-start))
    check(tensor_hash(teacher)==initial_teacher,'Teacher changed during pretraining');return records,calibration


def fit(arm,root):
    check(root.resolve().is_relative_to(HERE),'Output must be local');out=root/arm;out.mkdir(exist_ok=False)
    launch=configure(CARDS[arm]);parent,norm=gaussian();parent.cuda();stem=parent.sequence_stem;teacher=deepcopy(stem).requires_grad_(False)
    stem.requires_grad_(True);initial=tensor_hash(stem);base=downstream(parent);store=Windows(root,norm,'cuda');matrix=projection('cuda')
    torch.manual_seed(0);head=nn.Sequential(nn.Linear(640,128),nn.SiLU(),nn.Linear(128,30)).cuda();head_init=tensor_hash(head)
    prefix,suffix,xy=store.batch(np.arange(2),np.array([8,8]));cpu_stem=deepcopy(teacher).cpu()
    with torch.no_grad():
        cpu_diff=float((cpu_stem(prefix.cpu())-teacher(prefix).cpu()).abs().max());latent_diff=float((latent(cpu_stem,suffix.cpu(),matrix.cpu())-latent(teacher,suffix,matrix).cpu()).abs().max())
        junk=suffix.clone();junk[:,:2]+=100.;junk[:,4:8]+=100.
        leakage=float((latent(teacher,junk,matrix)-latent(teacher,suffix,matrix)).abs().max())
    check(cpu_diff<.0002 and latent_diff<.0002 and leakage==0. and prefix[:,4:8].count_nonzero()==suffix[:,4:8].count_nonzero()==0,'CPU/CUDA/teacher isolation check failed')
    dump(out/'launch.json',dict(**launch,arm=arm,protocol=PROTO,parent=GAUSSIAN_SHA,normalization=norm['contract_sha256'],
         pack_sha256=sha(root/'pack/manifest.json'),sources=identities(),teacher_sha256=initial,head_initial=head_init,downstream=base,
         temporal_parameters=sum(p.numel() for p in stem.parameters()),discarded_head_parameters=sum(p.numel() for p in head.parameters()),
         cpu_gpu_stem_max=cpu_diff,cpu_gpu_latent_max=latent_diff,teacher_forbidden_channel_error=leakage))
    calibration=None;data=None
    if arm=='native':
        data,_=training(norm);data.train=data.source.is_train=False
        lookup={key:index for index,key in enumerate(data.frame.game_play_id)};mapping=np.array([lookup[f'{game}_{play}'] for game,play in store.meta[:,:2]])
        optimizer=torch.optim.AdamW(stem.parameters(),lr=.00002,weight_decay=.0001);pre=[]
        for epoch in range(1,5):
            order,_,tag=schedule(store.meta,epoch);record=native_pass(parent,data,mapping[order],32,optimizer);check(record['shifted_plays']==0,'Wrong ordinary release')
            pre.append(dict(**record,schedule_sha256=tag,epoch=epoch))
        data.train=data.source.is_train=True
    else:
        optimizer=torch.optim.AdamW([{'params':stem.parameters(),'lr':.00002},{'params':head.parameters(),'lr':.0003}],weight_decay=.0001)
        pre,calibration=historical(arm,store,parent,teacher,head,optimizer,matrix)
    transferred=tensor_hash(stem);check(transferred!=initial and downstream(parent)==base,'Temporal transfer did not occur or downstream changed')
    pre_path=out/'pretrained_stem.pt';torch.save(stem.state_dict(),pre_path)
    dump(out/'pretraining.json',dict(arm=arm,passes=pre,standardization=calibration,transferred=transferred,checkpoint_sha256=sha(pre_path),
                                      launch_sha256=sha(out/'launch.json')))
    print(arm,'transferring temporal encoder; pretraining complete',flush=True)
    del head,teacher,optimizer,store,cpu_stem
    if data is None:data,_=training(norm)
    optimizer=torch.optim.AdamW(stem.parameters(),lr=.00001,weight_decay=.0001);shadow=deepcopy(stem).requires_grad_(False);fine=[]
    for epoch in (121,122):
        data.epoch=epoch;order=np.random.default_rng(epoch).permutation(len(data));fine.append(native_pass(parent,data,order,64,optimizer,shadow))
    portable=out/'final_stem.pt';check(tensor_hash(shadow)!=transferred and downstream(parent)==base,'Fine-tuning changed wrong parameters')
    torch.save(shadow.cpu().state_dict(),portable)
    dump(out/'fit.json',dict(arm=arm,protocol=PROTO,pretraining_sha256=sha(out/'pretraining.json'),checkpoint_sha256=sha(portable),
                             passes=fine,initial_temporal=initial,transferred_temporal=transferred,final_temporal=tensor_hash(shadow),
                             final_downstream=base,end=time.time(),peak_gpu_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('arm',choices=CARDS);parser.add_argument('root',type=Path);args=parser.parse_args();fit(args.arm,args.root)
