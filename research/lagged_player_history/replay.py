"""One-play CPU replay and independent motion readout on original observed tracking columns."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
import multiprocessing
import os
from pathlib import Path
import pickle
import sys
import time

import numpy as np
import pandas as pd
import torch

from campaign import HERE,PROJECT,RUN,RELEASE,DATA,PROTO,ARMS,sha,read,write,check,now
LOCAL=RELEASE/'research/lagged_player_history';sys.path[:0]=[str(LOCAL),str(RELEASE/'src'),str(RELEASE/'scripts'),str(PROJECT)]
from train import native,HistoryChampion
from nfl_champion import ChampionModel
import fit_leading_normalization as normalize
from research.path_responsibility.prepare import RECEIPTS,load_models,rd
from research.context_suffix.run import gaussian

KEY=rd.KEYS;PARENT='a295a3b87514472cefb42855a58a21281d817b34a15865930f0cc1bf23731f60';DEST=RUN/'replay'


def raw_input(play,norm):
    entry=rd.serving.encode(play,norm);motion=play.motion[:,-20:];count,length=motion.shape[:2];position=np.zeros((22,20,2),np.float32);velocity=np.zeros_like(position)
    position[:count,-length:]=motion[:,:,:2];angle=np.deg2rad(motion[...,4]);velocity[:count,-length:]=motion[...,2,None]*np.stack((np.cos(angle),np.sin(angle)),-1)
    entry.update(positions=torch.from_numpy(position[None]),velocities=torch.from_numpy(velocity[None]));return entry


def independent(model,entry,arm):
    active=int(entry['player_mask'].sum());length=int(entry['history_mask'].sum());vel=entry['velocities'][0,:active,-length:].numpy().transpose(1,0,2);pos=entry['positions'][0,:active,-length:].numpy().transpose(1,0,2)
    role=entry['static'][0,:active,:4].numpy();opposite=(role[:,0,None]!=role[None,:,0]);distance=np.square(pos[:,:,None,:]-pos[:,None,:,:]).sum(-1);logits=np.where(opposite,-distance/32,-1e9)
    probs=np.exp(logits-logits.max(-1,keepdims=True));probs=probs/probs.sum(-1,keepdims=True)*opposite;speed=np.linalg.norm(vel,axis=-1);head=vel/np.maximum(speed,.2)[...,None]
    own=np.zeros((length,active,4),np.float32);own[...,:2]=vel*.1;valid=(speed[:-1]>=.2)&(speed[1:]>=.2);own[1:,:,2]=(head[:-1,:,0]*head[1:,:,1]-head[:-1,:,1]*head[1:,:,0])*valid
    own[1:,:,3]=((head[:-1]*head[1:]).sum(-1)-1)*valid;pooled=np.zeros((length,active,3,4),np.float32);mask=np.zeros((length,active,3),bool)
    for slot,lag in enumerate((0,2,4)):
        if lag>=length:continue
        start=lag if arm=='synchronous' else 0;pooled[lag:,:,slot]=probs[lag:]@own[start:start+length-lag];mask[lag:,:,slot]=opposite.any(-1)
    feat=torch.from_numpy(np.concatenate((own,np.broadcast_to(role,(length,active,4)),pooled.reshape(length,active,12)),-1));branch=model.opponents;valid=torch.from_numpy(mask)
    logits=branch.router(feat).masked_fill(~valid,-1e9);mix=logits.softmax(-1)*valid;single=torch.from_numpy(pooled);blended=sum(mix[...,slot,None]*layer(single[...,slot,:]).tanh() for slot,layer in enumerate(branch.values))
    dynamic=entry['dynamic'].clone();addition=.25*branch.write(blended).tanh().transpose(0,1);dynamic[0,:active,-length:]+=addition
    return ChampionModel.forward(model,dict(dynamic=dynamic,static=entry['static'],player_mask=entry['player_mask']))['mean']


def audit():
    manifest=read(DATA/'manifest.json');check(sha(DATA/'data.pkl')==manifest['cache_sha256'],'Cache changed')
    with (DATA/'data.pkl').open('rb') as stream:cache=pickle.load(stream)
    ref,cfg=native._load_reference(RELEASE/'research/public_solutions/code/chack3/nfl2026-1st-place-train/source.py');norm=normalize.load_contract(RELEASE/'research/discovery_20261127_normalization.json',cache_sha256=manifest['cache_sha256']);ref=normalize.apply_normalization(ref,norm)
    frame=cache['validation'];dataset=native.LeadingPlayDataset(ref,cfg,frame,cache['data']);mapping={(int(row.game_id),int(row.play_id)):idx for idx,row in enumerate(frame.itertuples())};checked=0;nshort=0;maxdiff={};motiondiff=0.;basepoints=0
    roster,files=rd.roster('validation');torch.manual_seed(0);model=HistoryChampion('synchronous').eval();model.opponents.write.weight.data.normal_(std=.15)
    for week,group in roster.groupby('week'):
        raw=rd.raw_table('input',week,group,files)
        for game,play_id,play in rd.observed_plays(raw,group):
            entry=raw_input(play,norm);sample=dataset[mapping[int(game),int(play_id)]]
            for key in ('positions','velocities','dynamic','static','player_mask','history_mask'):
                diff=float((entry[key][0].float()-sample[key].float()).abs().max());maxdiff[key]=max(maxdiff.get(key,0.),diff)
            checked+=1;nshort+=play.motion.shape[1]<20
            if basepoints<32:
                for arm in ARMS:
                    model.opponents.clock=arm
                    with torch.inference_mode():motiondiff=max(motiondiff,float((model(entry)['mean']-independent(model,entry,arm)).abs().max()))
                basepoints+=1
    check(checked==1559 and max(maxdiff.values())<.00003 and motiondiff<.00002,'Independent release inputs or physical readout differed')
    result=dict(utc=now(),source=sha(HERE/'replay.py'),protocol=PROTO,raw_input_files={key:files[key] for key in files if key.endswith(('input_2023_w17.csv','input_2023_w18.csv'))},plays=checked,short_histories=int(nshort),maximum_feature_error=maxdiff,nonzero_model_probes=basepoints,maximum_normalized_readout_error=motiondiff)
    write(RUN/'raw_input_audit.json',result);print(result,flush=True)


def export():
    completion=read(RUN/'training_completion.json');intent=read(RUN/'intent.json');launch=read(RUN/'launch.json');frozen=read(RELEASE/'frozen.json')
    check(launch['intent']==sha(RUN/'intent.json') and intent['release']==sha(RELEASE/'frozen.json') and all(sha(RELEASE/key)==dig for key,dig in frozen['files'].items()) and sha(LOCAL/'protocol.md')==PROTO,'Frozen launch identity changed')
    summary={}
    for arm in ARMS:
        root=RELEASE/'jobs'/arm;conditions=read(root/'conditions.json');identity=conditions['training_identity'];status=read(root/'status.json');history=[json.loads(line) for line in (root/'epochs.jsonl').read_text().splitlines()]
        check(completion['jobs'][arm]['exit']==0 and status['state']=='complete' and status['pass']==120 and status['evaluated_model']=='ema' and [r['pass'] for r in history]==list(range(1,121)) and
            not sum(row['skipped_optimizer_steps'] for row in history) and conditions['arguments']['controls']=={'clock':arm} and not conditions['smoke_only'] and conditions['training_target_rows']==498849 and conditions['validation_target_rows']==62758 and
            all(sha(RELEASE/path)==checksum for path,checksum in identity['source_sha256'].items()),'Full fit identity, budget, or source mismatch')
        pointer=root/'training_state/latest.json';state=native.load_training_state(pointer,identity);ema=state['ema'];check(state['completed_pass']==120 and ema['updates']==17640 and ema['decay']==.9995 and len(state['optimizer_state']['state'])>0,'Resumable final state or EMA mismatch')
        for name,record in state['selection'].items():check(sha(root/name)==record['sha256']==sha(root/'training_state'/record['file']),'Selected recovery artifact is missing')
        path=DEST/(arm+'.pt');torch.save(dict(state=ema['state'],normalization=conditions['normalization'],clock=arm,selection='fixed_final_pass',epoch=120,protocol=PROTO),path)
        summary[arm]=dict(final=sha(path),latest=read(pointer)['sha256'],selected=state['selection']['best.pt']['sha256'],best_audit_only=state['best_pass'],
            parameters=conditions['parameter_count'],updates=23520,ema_updates=ema['updates'],elapsed_s=read(root/'result.json')['elapsed_seconds'],median_pass_s=float(np.median([row['pass_seconds'] for row in history])),
            peak_gpu_memory_bytes=status['peak_gpu_memory_bytes'],cuda_rmse=status['validation_rmse_yards'],device=conditions['gpu_name'],controls=conditions['arguments']['controls'])
    write(DEST/'export.json',summary);return summary


@torch.inference_mode()
def infer(week,group,files,exported):
    torch.set_num_threads(1);base,norm=gaussian();corridor,energy=load_models(0);models={};check(norm==corridor.norm,'Different source normalizations')
    for arm in ARMS:
        path=DEST/(arm+'.pt');check(sha(path)==exported[arm]['final'],'Wrong export');ck=torch.load(path,map_location='cpu',weights_only=True);model=HistoryChampion(arm).eval();model.load_state_dict(ck['state']);models[arm]=model
        check(ck['normalization']==norm and (ck['selection'],ck['epoch'],ck['clock'])==('fixed_final_pass',120,arm),'Incorrect final member')
    raw=rd.raw_table('input',week,group,files);frames=[];err={arm:0. for arm in ARMS}
    for (game,num),obs in raw.groupby(KEY[:2],sort=False):
        targets=obs.loc[obs.player_to_predict].drop_duplicates('nfl_id');count=len(targets);horizon=int(targets.num_frames_output.iloc[0]);request=pd.DataFrame(dict(game_id=game,play_id=num,nfl_id=np.repeat(targets.nfl_id.to_numpy(),horizon),frame_id=np.tile(np.arange(1,horizon+1),count))).iloc[::-1].reset_index(drop=True)
        play=rd.serving.parse_play(request,obs);entry=raw_input(play,norm);sign=-1 if play.left else 1;rec,=rd.integrated_batch(corridor,[(game,num,play)],week);offset,logits,_=energy(torch.from_numpy(rec.features)[None],torch.full((1,count),horizon))
        role=rec.native+sign*np.einsum('k,knhd->nhd',logits[0].double().softmax(-1).numpy(),offset[0].double().numpy());points={'role_energy':role}
        decode=lambda mean:play.release[:count,None]+sign*(mean[0,:count,:horizon].double().numpy()*corridor.std+corridor.mean)
        points['native']=decode(base(entry)['mean']);
        for arm,model in models.items():
            points[arm]=decode(independent(model,entry,arm));err[arm]=max(err[arm],float(np.abs(decode(model(entry)['mean'])-points[arm]).max()))
        for name in ('native',*ARMS):points['pair_'+name]=(role+points[name])/2
        for name,point in points.items():request[[name+'_x',name+'_y']]=point.reshape(-1,2)[play.take]
        frames.append(request)
    return pd.concat(frames,ignore_index=True),err


def seal():
    DEP=read(RUN/'raw_input_audit.json');check(DEP['source']==sha(HERE/'replay.py') and DEP['plays']==1559,'Changed raw evaluator after audit');DEST.mkdir(exist_ok=False);exported=export();roster,files=rd.roster('validation');chunks=[];error={arm:0. for arm in ARMS}
    with ProcessPoolExecutor(16,mp_context=multiprocessing.get_context('fork')) as pool:
        jobs=[pool.submit(infer,int(week),group.iloc[shard::8],files,exported) for week,group in roster.groupby('week') for shard in range(8)]
        for job in as_completed(jobs):
            frame,report=job.result();chunks.append(frame);error={arm:max(error[arm],report[arm]) for arm in ARMS};print(f'{len(chunks)}/16 raw shards, {sum(map(len,chunks))} rows',flush=True)
    frame=pd.concat(chunks,ignore_index=True).sort_values(KEY,ignore_index=True);old=PROJECT/'runtime/objective_transport/forecasts.parquet';check(sha(old)==PARENT,'Parent reference changed');base=pd.read_parquet(old,columns=KEY+['gaussian_x','gaussian_y','integrated_x','integrated_y','direct_mean_x','direct_mean_y']).sort_values(KEY,ignore_index=True)
    check(frame[KEY].equals(base[KEY]) and len(frame)==62758 and not frame.duplicated(KEY).any() and np.isfinite(frame.to_numpy()).all(),'Incorrect reconstructed key universe/coordinates')
    for name,ref in [('native','gaussian'),('role_energy','integrated'),('pair_native','direct_mean')]:error[name]=float(np.abs(frame[[name+'_x',name+'_y']].to_numpy()-base[[ref+'_x',ref+'_y']].to_numpy()).max())
    check(max(error.values())<.0002,'Reference or alternate lag readout mismatch');path=DEST/'forecasts.parquet';frame.to_parquet(path,index=False);write(DEST/'seal.json',dict(utc=now(),protocol=PROTO,evaluator=sha(HERE/'replay.py'),raw_audit=sha(RUN/'raw_input_audit.json'),exported=sha(DEST/'export.json'),role_receipt=RECEIPTS[0],archive=PARENT,rows=len(frame),points=sha(path),max_coordinate_delta_yards=error))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('audit','seal'));args=parser.parse_args();check(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU only');torch.set_num_threads(1);(audit if args.action=='audit' else seal)()
