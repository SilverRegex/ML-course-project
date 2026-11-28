import argparse
import hashlib
import io
import json
import os
import pickle
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from common import CACHE,CACHE_SHA,HOME,NORM,NORM_SHA,PROJECT,RUN,SOURCE,check,check_freeze,read,sha,write
from model import ARMS,FilterChampion,FilterDataset
import fit_leading_normalization as normalize
import train_leading as trainer
from nfl_leading_objectives import leading_objective
from nfl_route_clock import RouteClockModel

OBS = ('dynamic','static','player_mask','history_mask','bands')
LABEL = ('target','auxiliary_target','target_mask','target_mean','target_std')


def collate(items):
    return trainer.leading_collate([{key:row[key] for key in (*OBS,*LABEL,'index','forecast_shift')} for row in items])


def sources():
    check(sha(CACHE/'data.pkl')==CACHE_SHA==read(CACHE/'manifest.json')['cache_sha256'],'Wrong cache')
    with (CACHE/'data.pkl').open('rb') as stream:
        cache=pickle.load(stream)
    config=normalize.load_contract(NORM,cache_sha256=CACHE_SHA);check(config['contract_sha256']==NORM_SHA,'Wrong normalization')
    normalize.verify_cache_binding(config,cache)
    reference, settings=trainer._load_reference(SOURCE/'research/public_solutions/code/chack3/nfl2026-1st-place-train/source.py')
    check(len(cache['training'])==12544 and len(cache['validation'])==1559,'Wrong source roster')
    return cache,normalize.apply_normalization(reference,config),settings,config


def gate_suffix(dataset):
    for index in range(len(dataset)):
        original=dataset[index]; shift=int(original['forecast_shift'])
        if shift>0:
            item=dataset.data[dataset.frame.game_play_id.iloc[index]]
            before=item['i_data']; future=item['o_data']; modified=before.copy();modified[:,-shift:,:2]+=1000.
            try:
                item['i_data']=modified;item['o_data']=future+500.; altered=dataset[index]
                for name in OBS:
                    torch.testing.assert_close(original[name],altered[name],rtol=0,atol=0)
            finally:
                item['i_data']=before; item['o_data']=future
            return dict(index=index,hidden_frames=shift)
    raise ValueError('No shifted sample in gate')


def run(stage,arm):
    freeze=check_freeze();short=stage!='full'; gpu=os.environ['CUDA_VISIBLE_DEVICES'];assigned={'innovation':'6','slow_proxy':'7'}[arm]
    check(gpu==('' if stage=='cpu_gate' else assigned),'Device assignment');device=torch.device('cuda:0' if gpu else 'cpu')
    torch.set_num_threads(4);torch.set_num_interop_threads(1);trainer.set_seed(0)
    cache,reference,settings,norm=sources();roster=cache['training'].head(128) if short else cache['training']
    data=FilterDataset(reference,settings,roster,cache['data'],train=True,seed=0)
    out=RUN/stage/arm;out.mkdir(parents=True,exist_ok=False);epochs=2 if short else 120
    trainer.set_training_pass(data,1);causality=gate_suffix(data) if short else None
    generator=torch.Generator().manual_seed(0)
    loader=DataLoader(data,batch_size=64,num_workers=0 if short else 6,shuffle=True,drop_last=True,generator=generator,collate_fn=collate,pin_memory=bool(gpu))
    trainer.set_seed(0);model=FilterChampion(arm).to(device);initial=hashlib.sha256()
    for name,value in model.state_dict().items():
        initial.update(name.encode());initial.update(value.detach().cpu().numpy().tobytes())
    if short:
        with torch.no_grad():
            model.eval();trainer.set_seed(0);base=RouteClockModel(clock='time').to(device).eval()
            item=collate([data[0],data[1]]);inputs={key:item[key].to(device) for key in OBS};control=base({**inputs,'route_landmarks':inputs['bands'][...,:8]})
            for name,value in model(inputs).items():torch.testing.assert_close(value,control[name],rtol=0,atol=0)
            del base
    optimizer=torch.optim.RAdam(model.parameters(),lr=.0005,weight_decay=.0001,decoupled_weight_decay=True)
    ema=None;clock=time.monotonic();order=hashlib.sha256();signature=hashlib.sha256();updates=0
    print(f'{stage} {arm} pid {os.getpid()} device {device} roster {len(data)} freeze {freeze}',flush=True)
    for epoch in range(1,epochs+1):
        trainer.set_training_pass(data,epoch);model.train();loss_sum=0.;shifted=rows=0
        if epoch==(1 if short else 31):ema=trainer.ReferenceEma(model,.9 if short else .9995)
        scaler=trainer.pass_grad_scaler('radam',device,'float32');pass_start=time.monotonic()
        for step,batch in enumerate(loader,1):
            order.update(batch['index'].numpy().tobytes()); rows+=len(batch['index']);shifted+=int(batch['forecast_shift'].gt(0).sum())
            if short or step==1:
                for key in (*OBS,'target','auxiliary_target','target_mask','forecast_shift'):
                    signature.update(batch[key].numpy().tobytes())
            inputs={key:batch[key].to(device,non_blocking=True) for key in OBS}
            targets={key:batch[key].to(device,non_blocking=True) for key in LABEL}
            optimizer.zero_grad(set_to_none=True);loss=leading_objective(model(inputs),targets,kind='gaussian')['loss'];check(torch.isfinite(loss),'Nonfinite training loss')
            scaler.scale(loss).backward();gradient,skipped=trainer.apply_optimizer_update(model,optimizer,scaler,optimizer_kind='radam',device=device,precision='float32',clip_norm=200.,ema=ema)
            check(not skipped and torch.isfinite(gradient),'Invalid optimizer step');updates+=1;loss_sum+=float(loss.detach())
            if not short and epoch==1 and step in (1,10,50):print(f'first pass {step}/196; train loss {loss_sum/step}',flush=True)
        check(rows==len(data) and step==(2 if short else 196),'Incomplete pass')
        report=dict(epoch=epoch,updates=updates,ema_updates=0 if ema is None else ema.updates,rows=rows,shifted=shifted,loss=loss_sum/step,
                    order=order.hexdigest(),sampled_augmented_batches=signature.hexdigest(),pass_seconds=time.monotonic()-pass_start,elapsed_seconds=time.monotonic()-clock)
        with (out/'epochs.jsonl').open('a') as stream:stream.write(json.dumps(report,allow_nan=False)+'\n')
        print(json.dumps(report),flush=True)
    check(ema.updates==(4 if short else 17640) and updates==(4 if short else 23520),'Final budget')
    state=dict(arm=arm,freeze=freeze,epoch=epochs,seed=0,model_kind='ema',state=ema.module.cpu().state_dict())
    if short:
        memory=io.BytesIO();torch.save(state,memory);memory.seek(0);loaded=torch.load(memory,weights_only=True,map_location='cpu')
        replay=FilterChampion(arm).eval();replay.load_state_dict(loaded['state']);from raw import gate_replay
        gate=gate_replay(replay,cache,reference,settings,norm)
    else:
        torch.save(state,out/'final.pt');gate=None
    write(out/'receipt.json',dict(arm=arm,stage=stage,freeze=freeze,initial=initial.hexdigest(),parameters=sum(param.numel() for param in model.parameters()),
                                  checkpoint=None if short else sha(out/'final.pt'),normalization=NORM_SHA,cache=CACHE_SHA,causality=causality,gate=gate,
                                  visible_device=gpu,torch_version=str(torch.__version__),peak_cuda_bytes=torch.cuda.max_memory_allocated() if gpu else 0,final=report))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=('cpu_gate','cuda_gate','full'));parser.add_argument('arm',choices=ARMS);args=parser.parse_args();run(args.stage,args.arm)
