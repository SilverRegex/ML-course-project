"""Audited same-A800 continuation retaining the frozen statistical/trainer identity.

The original identity describes the original fit/source. A separate immutable
migration receipt records actual continuation hardware/code and binds the final
export; the original device identity is never presented as current placement.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT/'runtime/final_ensemble/source/research/final_ensemble'),str(ROOT)]
import train as frozen
from common import RUN,read,put,sha,require,load_view
import numpy as np
import torch
from torch.utils.data import DataLoader


def run(directory):
    identity=read(directory/'identity.json');plan=read(directory/'migration_intent.json')
    require(plan['identity_sha256']==sha(directory/'identity.json') and plan['state_pointer_sha256']==sha(directory/'state/latest.json'),
            'Migration input hashes differ')
    frozen.validate_sources(identity['source_sha256'])
    torch.set_num_threads(3);device=torch.device('cuda');require(torch.cuda.device_count()==1,'One actual GPU required')
    frozen.set_seed(identity['seed'])
    manifest,roster,held,data,contract,ref,cfg=load_view(identity['fold'],False)
    require(contract['contract_sha256']==identity['normalization_sha256'],'Changed normalization')
    ds=frozen.LeadingPlayDataset(ref,cfg,roster,{k:data[k]for k in roster.game_play_id},train=True,seed=0,include_route_history=identity['model']=='long')
    del data
    gen=torch.Generator().manual_seed(0);loader=DataLoader(ds,batch_size=64,shuffle=True,drop_last=True,generator=gen,num_workers=3,
                    collate_fn=frozen.leading_collate,pin_memory=True)
    require(len(loader)==identity['steps_per_pass'],'Changed batch budget')
    model=frozen.make_model(identity['model']).to(device)
    opt=torch.optim.RAdam(model.parameters(),lr=.0005,weight_decay=.0001,decoupled_weight_decay=True)
    scaler=frozen.pass_grad_scaler('radam',device,'float32')
    state=frozen.load_training_state(directory/'state/latest.json',identity)
    completed=state['completed_pass'];elapsed=state['elapsed_seconds']
    ema=frozen.restore_training_state(state,model=model,optimizer=opt,scheduler=None,scaler=scaler,
           ema_factory=frozen.ReferenceEma,generator=gen,include_cuda=True)
    del state
    require(completed==plan['completed_pass']<120,'Wrong migration boundary')
    existing=(directory/'epochs.jsonl').read_text();rows=[json.loads(l)for l in existing.splitlines()]
    put(directory/'migration_receipt.json',dict(**plan,continuation_source_sha256=sha(Path(__file__)),
        actual_visible=os.environ.get('CUDA_VISIBLE_DEVICES'),actual_device=torch.cuda.get_device_name(),original_visible=identity['visible'],
        resumed_pass=completed,at_unix=time.time(),source_reused_without_changes=True))
    (directory/'pre_migration_epochs.jsonl').write_text(existing)
    (directory/'epochs.jsonl').write_text(''.join(json.dumps(r)+'\n'for r in rows if r['epoch']<=completed))
    begun=time.monotonic()
    for epoch in range(completed+1,121):
        ds.epoch=epoch;model.train()
        if epoch==31:ema=frozen.ReferenceEma(model,.9995)
        total=0.;count=0
        for batch in loader:
            batch={k:v.to(device,non_blocking=True)for k,v in batch.items()};opt.zero_grad(set_to_none=True)
            loss=frozen.leading_objective(model(frozen.selected(batch,identity['model'])),batch,kind=identity['loss'])['loss']
            require(bool(torch.isfinite(loss)),'Nonfinite migrated objective');loss.backward()
            _,skip=frozen.apply_optimizer_update(model,opt,scaler,optimizer_kind='radam',device=device,precision='float32',clip_norm=200.,ema=ema)
            require(not skip,'Skipped migrated optimizer update');total+=float(loss.detach());count+=1
        require(count==len(loader),'Migrated update count differs')
        if epoch%10==0:
            frozen.save_training_state(directory/'state',identity=identity,model=model,optimizer=opt,scheduler=None,scaler=scaler,
                ema=ema,generator=gen,completed_pass=epoch,best_pass=None,best_score=None,elapsed_seconds=elapsed+time.monotonic()-begun,include_cuda=True)
        event=dict(epoch=epoch,updates=epoch*count,ema_updates=max(0,epoch-30)*count,loss=total/count,skipped_updates=0,
                   elapsed_seconds=elapsed+time.monotonic()-begun,peak_cuda_bytes=torch.cuda.max_memory_allocated())
        with (directory/'epochs.jsonl').open('a')as f:print(json.dumps(event),file=f)
        print(json.dumps(event),flush=True)
    state=frozen.load_training_state(directory/'state/latest.json',identity)
    require(state['ema']['updates']==90*len(loader) and {int(v['step'])for v in state['optimizer_state']['state'].values()}=={120*len(loader)},'Migrated final counts differ')
    final=dict(state_dict=state['ema']['state'],normalization=contract,model=identity['model'],seed=0,hidden_dim=256,
         controls={'mode':'role'}if identity['model']=='role'else{},epoch=120,model_kind='ema',selection='fixed_final_pass',conditions=identity,
         migration_receipt_sha256=sha(directory/'migration_receipt.json'))
    torch.save(final,directory/'final.pt')
    put(directory/'fit.json',dict(final_sha256=sha(directory/'final.pt'),identity_sha256=sha(directory/'identity.json'),updates=120*len(loader),
         ema_updates=90*len(loader),normalization_sha256=contract['contract_sha256'],fit_rows=sum(int(np.prod(ds.data[k]['o_data'].shape[:2]))for k in roster.game_play_id),
         final_pass=120,skipped_updates=0,smoke=False,migration_receipt_sha256=sha(directory/'migration_receipt.json')))
    frozen.validate_sources(identity['source_sha256'])


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('directory',type=Path);args=ap.parse_args();run(args.directory)
