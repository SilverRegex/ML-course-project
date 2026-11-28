"""Fixed-final backbones for complete-data submission and game-excluded selection."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from common import HERE,ROOT,RUN,KEYS,CACHE_SHA,RAW,load_view,forecast_view,put,read,sha,digest,play_keys,require,raw_week,key_hash
from nfl_champion import ChampionModel
from nfl_role_decomposition import RoleDecompositionModel
from nfl_leading_dataset import LeadingPlayDataset,leading_collate
from nfl_leading_objectives import leading_objective
from nfl_training_state import save_training_state,load_training_state,restore_training_state
from train_leading import ReferenceEma,set_seed,apply_optimizer_update,pass_grad_scaler
from research.role_corridor_serving import predictor as serving

FAMILIES=('native','long','role')
OBSERVATION={'dynamic','static','player_mask','history_mask','requested_player_mask','forecast_horizon'}


def make_model(family):
    require(family in FAMILIES,'Unknown family')
    return RoleDecompositionModel(mode='role') if family=='role' else ChampionModel()


def selected(batch,family):
    result={k:batch[k] for k in OBSERVATION if k in batch}
    if family=='long':
        result['dynamic']=torch.cat((batch['dynamic'][...,:4],batch['route_landmarks'][...,:4],batch['dynamic'][...,8:]),-1)
    return result


def sources():
    files={Path(__file__),HERE/'common.py',HERE/'protocol.md',HERE/'game_folds.json'}
    for module in tuple(sys.modules.values()):
        name=getattr(module,'__file__',None)
        if name and name.endswith('.py'):
            path=Path(name).resolve()
            if path.is_relative_to(ROOT) and path.relative_to(ROOT).parts[0] in ('src','scripts','research'):
                files.add(path)
    from nfl_reference_predict import SOURCE
    files.add(SOURCE)
    return {str(p.relative_to(ROOT)):sha(p) for p in sorted(files)}


def validate_sources(mapping):
    require(all(sha(ROOT/name)==value for name,value in mapping.items()),'Frozen execution source changed')


def fit(args):
    out=args.output;require(not out.exists() or args.resume,'Existing fit; no silent retry')
    out.mkdir(parents=True,exist_ok=args.resume)
    manifest,fitrows,held,data,contract,ref,cfg=load_view(args.fold,args.smoke)
    put(out/'normalization.json',contract)
    set_seed(args.seed);torch.set_num_threads(args.threads)
    device=torch.device(args.device);cuda=device.type=='cuda'
    if cuda:require(torch.cuda.device_count()==1 and os.environ.get('CUDA_VISIBLE_DEVICES'),'One explicit GPU required')
    ds=LeadingPlayDataset(ref,cfg,fitrows,{k:data[k] for k in fitrows.game_play_id},train=True,
                          seed=args.seed,include_route_history=args.model=='long')
    del data
    gen=torch.Generator().manual_seed(args.seed)
    dl=DataLoader(ds,batch_size=64,shuffle=True,drop_last=True,generator=gen,
                  num_workers=0 if args.smoke else 3,collate_fn=leading_collate,pin_memory=cuda)
    epochs=2 if args.smoke else 120;ema_start=0 if args.smoke else 30
    model=make_model(args.model).to(device)
    opt=torch.optim.RAdam(model.parameters(),lr=.0005,weight_decay=.0001,decoupled_weight_decay=True)
    scaler=pass_grad_scaler('radam',device,'float32');ema=None
    identity=dict(schema='corrected-final-backbone-v1',model=args.model,seed=args.seed,fold=args.fold,smoke=args.smoke,
      fit_games=sorted(map(int,fitrows.game_id.unique())),held_games=sorted(map(int,held.game_id.unique())),
      fit_plays=len(fitrows),held_plays=len(held),fit_keys_sha256=digest(play_keys(fitrows)),held_play_keys_sha256=digest(play_keys(held)),
      normalization_sha256=contract['contract_sha256'],cache_sha256=CACHE_SHA,epochs=epochs,ema_start=ema_start,
      steps_per_pass=len(dl),source_sha256=sources(),device=str(device),visible=os.environ.get('CUDA_VISIBLE_DEVICES'),
      source_commit=os.environ.get('FINAL_ENSEMBLE_COMMIT','uncommitted-source-hash-pinned'),torch=str(torch.__version__),
      precision='float32',loss='temporal_huber' if args.model=='role' else 'gaussian',selection='fixed_final_ema')
    put(out/'identity.json',identity);validate_sources(identity['source_sha256'])
    completed=0;elapsed=0.
    if args.resume:
        saved=load_training_state(out/'state/latest.json',identity)
        completed=saved['completed_pass'];elapsed=saved['elapsed_seconds']
        ema=restore_training_state(saved,model=model,optimizer=opt,scheduler=None,scaler=scaler,
              ema_factory=ReferenceEma,generator=gen,include_cuda=cuda);del saved
        require(completed<epochs,'Already completed')
        lines=[]
        if (out/'epochs.jsonl').exists():
            lines=[json.loads(line) for line in (out/'epochs.jsonl').read_text().splitlines()]
            (out/'epochs.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in lines if x['epoch']<=completed))
    begun=time.monotonic()
    for epoch in range(completed+1,epochs+1):
        model.train();ds.epoch=epoch
        if epoch==ema_start+1:ema=ReferenceEma(model,.9995)
        total=0.;count=0
        for batch in dl:
            batch={k:v.to(device,non_blocking=cuda) for k,v in batch.items()}
            opt.zero_grad(set_to_none=True)
            loss=leading_objective(model(selected(batch,args.model)),batch,kind=identity['loss'])['loss']
            require(bool(torch.isfinite(loss)),'Nonfinite training loss')
            loss.backward()
            _,skip=apply_optimizer_update(model,opt,scaler,optimizer_kind='radam',device=device,precision='float32',clip_norm=200.,ema=ema)
            require(not skip,'Skipped update');total+=float(loss.detach());count+=1
        require(count==len(dl) and count>0,'Wrong minibatch count')
        if epoch%10==0 or epoch==epochs:
            save_training_state(out/'state',identity=identity,model=model,optimizer=opt,scheduler=None,scaler=scaler,
               ema=ema,generator=gen,completed_pass=epoch,best_pass=None,best_score=None,
               elapsed_seconds=elapsed+time.monotonic()-begun,include_cuda=cuda)
        event=dict(epoch=epoch,updates=epoch*count,ema_updates=max(0,epoch-ema_start)*count,
                   loss=total/count,skipped_updates=0,elapsed_seconds=elapsed+time.monotonic()-begun,
                   peak_cuda_bytes=torch.cuda.max_memory_allocated() if cuda else 0)
        with (out/'epochs.jsonl').open('a') as f:print(json.dumps(event,allow_nan=False),file=f)
        print(json.dumps(event),flush=True)
    saved=load_training_state(out/'state/latest.json',identity)
    require(saved['completed_pass']==epochs and saved['selection'] is None and
            saved['ema']['updates']==(epochs-ema_start)*len(dl),'Wrong final state/EMA count')
    steps={int(v['step']) for v in saved['optimizer_state']['state'].values()}
    counters=[int(v) for k,v in saved['ema']['state'].items() if k.endswith('num_batches_tracked')]
    require(steps=={epochs*len(dl)} and len(counters)==17 and set(counters)==steps,'Wrong optimizer/BN counts')
    final=dict(state_dict=saved['ema']['state'],normalization=contract,model=args.model,seed=args.seed,
         hidden_dim=256,controls={'mode':'role'} if args.model=='role' else {},epoch=epochs,model_kind='ema',
         selection='fixed_final_pass',conditions=identity)
    torch.save(final,out/'final.pt')
    put(out/'fit.json',dict(final_sha256=sha(out/'final.pt'),identity_sha256=sha(out/'identity.json'),
        updates=epochs*len(dl),ema_updates=(epochs-ema_start)*len(dl),normalization_sha256=contract['contract_sha256'],
        fit_rows=sum(int(np.prod(ds.data[k]['o_data'].shape[:2])) for k in fitrows.game_play_id),
        final_pass=epochs,skipped_updates=0,smoke=args.smoke))
    validate_sources(identity['source_sha256'])


def landmarks(play,contract):
    xy=play.motion[:,-39:,:2].astype(float);n,t=xy.shape[:2];slots=min(t,20)
    when=np.linspace(0,t-1,slots);lo=np.floor(when).astype(int);a=(when-lo)[None,:,None]
    p=xy[:,lo]+a*(xy[:,np.minimum(lo+1,t-1)]-xy[:,lo]);r,=np.flatnonzero(play.roles=='Targeted Receiver')
    values=np.concatenate((play.ball-p,p[r]-p),-1)
    loc,scale=(np.array([contract[k][v] for v in serving.DYNAMIC[4:8]]) for k in ('feature_mean','feature_std'))
    result=torch.zeros(1,22,20,8);result[0,:n,-slots:,:4]=torch.from_numpy(((values-loc)/scale).astype('float32'))
    return result


@torch.inference_mode()
def play_predict(model,contract,family,requests,observations):
    p=serving.parse_play(requests,observations);batch=serving.encode(p,contract)
    if family=='long':batch['route_landmarks']=landmarks(p,contract)
    mean=model(selected(batch,family))['mean'][0,:p.targets,:p.horizon].double().numpy()
    loc,scale=(np.array([contract[k][v] for v in ('dx','dy')]) for k in ('target_mean','target_std'))
    result=p.release[:p.targets,None]+(-1 if p.left else 1)*(mean*scale+loc)
    return result.reshape(-1,2)[p.take]


def reflected(raw):
    raw=raw.copy();raw['y']=53.3-raw.y;raw['ball_land_y']=53.3-raw.ball_land_y
    raw['dir']=(180.-raw.dir)%360.;raw['o']=(180.-raw.o)%360.
    return raw


@torch.inference_mode()
def predict(args):
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','Raw replay must be CPU')
    torch.set_num_threads(args.threads)
    identity=read(args.output/'identity.json');receipt=read(args.output/'fit.json')
    require((args.model,args.fold,args.smoke)==(identity['model'],identity['fold'],identity['smoke']),'CLI differs from recorded model/cohort')
    manifest,held=forecast_view(identity);contract=read(args.output/'normalization.json')
    require(receipt['final_sha256']==sha(args.output/'final.pt') and receipt['identity_sha256']==sha(args.output/'identity.json'),'Changed export')
    require(identity['held_play_keys_sha256']==digest(play_keys(held)) and identity['normalization_sha256']==contract['contract_sha256'],'Held cohort differs')
    validate_sources(identity['source_sha256'])
    checkpoint=torch.load(args.output/'final.pt',weights_only=True,map_location='cpu')
    require(checkpoint['conditions']==identity and checkpoint['normalization']==contract and checkpoint['epoch']==identity['epochs'],
            'Export identity/normalization differs')
    model=make_model(args.model).eval().requires_grad_(False);model.load_state_dict(checkpoint['state_dict'],strict=True)
    blocks=[]
    for week,roster in held.groupby('week'):
        raw=raw_week('input',int(week),roster,manifest)
        for (g,p),obs in raw.groupby(KEYS[:2],sort=False):
            meta=obs.loc[obs.player_to_predict].drop_duplicates('nfl_id').sort_values('nfl_id');h=int(meta.num_frames_output.iloc[0])
            req=pd.DataFrame(dict(game_id=g,play_id=p,nfl_id=np.repeat(meta.nfl_id.to_numpy(),h),frame_id=np.tile(np.arange(1,h+1),len(meta))))
            prediction=play_predict(model,contract,args.model,req,obs)
            flip=play_predict(model,contract,args.model,req,reflected(obs));flip[:,1]=53.3-flip[:,1]
            req['week']=int(week);req['fold']=args.fold;req['role']=np.repeat(meta.player_role.to_numpy(),h)
            req[['pred_x','pred_y']]=prediction;req[['flip_x','flip_y']]=flip;blocks.append(req)
    frame=pd.concat(blocks,ignore_index=True).sort_values(KEYS,ignore_index=True)
    require(not frame.duplicated(KEYS).any() and np.isfinite(frame[['pred_x','pred_y','flip_x','flip_y']]).all().all(),'Invalid forecasts')
    if not args.smoke:
        assignment=read(HERE/'game_folds.json')['folds'][args.fold-1]
        require(len(frame)==assignment['held_rows'] and key_hash(frame)==assignment['held_keys_sha256'],'Raw request coverage differs')
    dest=args.output/'predictions.parquet';require(not dest.exists(),'Existing sealed forecast');frame.to_parquet(dest,index=False)
    put(args.output/'seal.json',dict(family=args.model,fold=args.fold,smoke=args.smoke,rows=len(frame),keys_sha256=key_hash(frame),
        points_sha256=sha(dest),identity_sha256=sha(args.output/'identity.json'),fit_sha256=sha(args.output/'fit.json'),
        training_games=identity['fit_games'],held_games=identity['held_games']))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=('fit','predict'));ap.add_argument('--model',choices=FAMILIES,required=True)
    ap.add_argument('--fold',type=int,default=0);ap.add_argument('--seed',type=int,default=0);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--device',default='cpu');ap.add_argument('--threads',type=int,default=3);ap.add_argument('--smoke',action='store_true');ap.add_argument('--resume',action='store_true')
    args=ap.parse_args();fit(args) if args.mode=='fit' else predict(args)
