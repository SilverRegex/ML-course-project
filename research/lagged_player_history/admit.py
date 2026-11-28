"""Analytic gate followed by real augmented samples, full-width RAdam and EMA steps."""
import argparse
import hashlib
import json
import os
import pickle
from pathlib import Path

import torch

from train import ARMS,HERE,ROOT,PROTO,HistoryChampion,check,native,sha
from model import OpponentHistory
from nfl_champion import ChampionModel
import fit_leading_normalization as normalize


def audit(device):
    cast=lambda x:torch.as_tensor(x,device=device);pos=torch.zeros(1,4,20,2,device=device);vel=pos.clone();vel[:,0,:,1]=1;vel[:,1,:,0]=torch.arange(1,21,device=device);vel[:,2,:,1]=50
    static=torch.zeros(1,4,12,device=device);static[:,0,1]=1;static[:,1,0]=1;static[:,2,3]=1
    batch=dict(positions=pos,velocities=vel,history_mask=(torch.arange(20,device=device)>=2)[None],player_mask=cast([[True,True,True,False]]),static=static)
    perm=cast([3,1,0,2]);observed={};grads={}
    for arm in ARMS:
        torch.manual_seed(9);net=OpponentHistory(arm).to(device);own,roles,msg,valid=net.reads(batch);observed[arm]=msg[0,10,0,:,0].tolist();expected=cast([1.1,1.1,1.1] if arm=='synchronous' else [1.1,.9,.7])
        torch.testing.assert_close(msg[0,10,0,:,0],expected);check(not valid[0,:2].any() and not valid[0,2:4,:,-2:].any() and not valid[0,4:6,:,-1].any(),'Invalid delay mask')
        check(torch.count_nonzero(net(batch))==0,'Nonzero initial update');net.write.weight.data.fill_(.15);value=net(batch);value.square().sum().backward();grads[arm]=[float(parameter.grad.abs().sum()) for parameter in net.parameters()];check(min(grads[arm])>0,'An open branch is untrainable')
        poison={key:val.clone() for key,val in batch.items()};poison['velocities'][:,:,11:]=123;poison['positions'][:,:,11:]=321;poison['velocities'][:,3]=float('nan');poison['positions'][:,:,:2]=float('nan');poison['target']=cast(float('nan'))
        torch.testing.assert_close(net(poison)[:,:,:11],value[:,:,:11],rtol=0,atol=0);permuted={key:(value[:,perm] if key!='history_mask' else value) for key,value in batch.items()}
        torch.testing.assert_close(net(permuted),value[:,perm],atol=1e-6,rtol=1e-6);none=dict(batch,player_mask=cast([[True,False,True,False]]));check(not net(none).count_nonzero(),'No opposing player still wrote a residual')
        quarter=dict(batch,velocities=vel.clone());quarter['velocities'][:,1,9]=cast([1.,0.]);quarter['velocities'][:,1,10]=cast([0.,2.]);change=net.reads(quarter)[2];torch.testing.assert_close(change[0,10,0,0],cast([0.,.2,1.,-1.]))
    return dict(reads=observed,all_parameters_open_gradient=grads,turn_mask_causality_permutation=True)


def smoke(cache,device,arms):
    manifest=json.loads((cache/'manifest.json').read_bytes());check(sha(cache/'data.pkl')==manifest['cache_sha256'],'Cache mismatch')
    with (cache/'data.pkl').open('rb') as stream:data=pickle.load(stream)
    ref,cfg=native._load_reference(ROOT/'research/public_solutions/code/chack3/nfl2026-1st-place-train/source.py');norm=normalize.load_contract(ROOT/'research/discovery_20261127_normalization.json',cache_sha256=manifest['cache_sha256']);normalize.verify_cache_binding(norm,data)
    ref=normalize.apply_normalization(ref,norm);dataset=native.LeadingPlayDataset(ref,cfg,data['training'].head(8),data['data'],train=True,seed=0);batch_size=4
    batches=[]
    for epoch in (1,2):
        dataset.epoch=epoch;batch=native.leading_collate([dataset[index] for index in range(batch_size)]);batches.append({key:value.to(device) for key,value in batch.items()})
    result={}
    for arm in arms:
        native.set_seed(0);baseline=ChampionModel().to(device).eval();native.set_seed(0);model=HistoryChampion(arm).to(device).eval();initial=hashlib.sha256()
        for key,arr in model.state_dict().items():
            if not key.startswith('opponents.'):check(torch.equal(arr,baseline.state_dict()[key]),'Native initialization changed')
            initial.update(arr.cpu().numpy().tobytes())
        with torch.no_grad():
            base=baseline(batches[0]);zero=model(batches[0]);check(all(torch.equal(zero[key],base[key]) for key in base),'Changed initial native forecast')
        del baseline;base=None;zero=None;model.train();opt=torch.optim.RAdam(model.parameters(),lr=.0005,weight_decay=.0001,decoupled_weight_decay=True);ema=native.ReferenceEma(model,.9995);losses=[]
        for batch in batches:
            comps=native.compute_training_objective(model,batch,family='champion',kind='gaussian',precision='float32');loss=comps['loss'];opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),200.,error_if_nonfinite=True);opt.step();ema.update(model);losses.append(float(loss.detach()))
        check(model.opponents.write.weight.abs().sum()>0 and ema.updates==2 and all(torch.isfinite(value).all() for value in ema.module.state_dict().values()),'Invalid real update/EMA')
        result[arm]=dict(parameters=sum(p.numel() for p in model.parameters()),residual_parameters=sum(p.numel() for p in model.opponents.parameters()),real_gaussian_losses=losses,ema_updates=ema.updates,initial=initial.hexdigest())
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('cache',type=Path);parser.add_argument('out',type=Path);parser.add_argument('arms',nargs='+',choices=ARMS);args=parser.parse_args();device='cuda:0' if os.environ['CUDA_VISIBLE_DEVICES'] else 'cpu';torch.set_num_threads(3);native.set_seed(0)
    receipt=dict(protocol=PROTO,code=sha(HERE/'admit.py'),model=sha(HERE/'model.py'),device=device,gpu=os.environ['CUDA_VISIBLE_DEVICES'],analytic=audit(device),smoke=smoke(args.cache,device,args.arms));check(sha(HERE/'protocol.md')==PROTO,'Changed protocol')
    with args.out.open('x') as stream:json.dump(receipt,stream,indent=2)
    print(receipt,flush=True)
