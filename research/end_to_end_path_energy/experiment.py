"""Standalone fixed-budget training, release-only replay, and raw-label acceptance."""
import argparse
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode=True
allowed=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,allowed[-4:])
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
import numpy as np
import pandas as pd
import torch

from model import ROOT, RolePathModel, objective, require
HERE=Path(__file__).resolve().parent
RUNTIME=ROOT/'runtime/end_to_end_path_energy'
sys.path[:0]=[str(ROOT/'research/origin_innovation'),str(ROOT/'scripts')]
import extract as serving
from analyze_leading import normalize_keys,paired_game_bootstrap,pooled_rmse,squared_errors
from evaluate_discovery_final import KEYS,file_hash,load_inputs,read_raw
from nfl_leading_dataset import LeadingPlayDataset,leading_collate

PLAN_SHA='4512180a93b0d038b67e531413a902192ba68a046a66f88392566811d77a7029'
INPUTS=('static','dynamic','player_mask','history_mask','requested_player_mask','forecast_horizon')
ARCHIVE=ROOT/'runtime/role_final_pair/role_specialized/final_predictions.parquet'


def dump(path,obj):
    with path.open('x') as f:json.dump(obj,f,indent=2,allow_nan=False);f.write('\n')


def model_hash(model):
    h=hashlib.sha256()
    for k,v in sorted(model.state_dict().items()):
        h.update(k.encode()+b'\0');h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def resources(checkpoint):
    require(file_hash(HERE/'plan.json')==PLAN_SHA,'Changed production plan')
    plan=json.loads((HERE/'plan.json').read_bytes());require(file_hash(HERE/'protocol.md')==plan['protocol_sha256'],'Changed protocol')
    path=checkpoint or ROOT/plan['initial_checkpoint']
    require(file_hash(path)==plan['initial_checkpoint_sha256'],'Wrong role-specialized checkpoint')
    ck=torch.load(path,map_location='cpu',weights_only=True);c=ck['conditions']
    require((ck['model'],ck['controls'],ck['model_kind'],ck['epoch'],ck['selection'])==
            ('discovery_role_decomposition',{'mode':'role'},'ema',120,'fixed_final_pass') and c['arguments']['seed']==0,'Wrong source identity')
    require(c['cache_sha256']==plan['cache_sha256'] and c['normalization']['contract_sha256']==plan['normalization_contract_sha256'] and
            file_hash(serving.CACHE/'split.json')==plan['split_file_sha256'],'Wrong normalization or split')
    for dep in ['src/nfl_role_decomposition.py','src/nfl_champion.py','src/nfl_champion_context.py','src/nfl_exploration_common.py',
                'src/nfl_leading_dataset.py','src/nfl_reference_predict.py','scripts/fit_leading_normalization.py']:
        require(file_hash(ROOT/dep)==c['source_sha256'][dep],f'Changed training dependency {dep}')
    cache,contract=load_inputs(serving.CACHE,c,serving.norm)
    torch.set_num_threads(len(os.sched_getaffinity(0)));torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    import pyarrow as pa
    pa.set_cpu_count(1);pa.set_io_thread_count(1)
    return plan,ck,cache,contract


def create(ck):
    model=RolePathModel().eval();model.role.load_state_dict(ck['state_dict'],strict=True)
    return model


def grads(module):return sum(float(p.grad.detach().double().square().sum()) for p in module.parameters() if p.grad is not None)**.5


def fit_arm(arm,initial,dataset,plan,budget,output):
    start=time.monotonic();model=copy.deepcopy(initial).eval();model.role.requires_grad_(arm!='energy_frozen')
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW([{'params':[p for p in model.role.parameters() if p.requires_grad],'lr':plan['role_learning_rate']},
                           {'params':model.head.parameters(),'lr':plan['head_learning_rate']}],weight_decay=plan['weight_decay'])
    ema=copy.deepcopy(model).eval().requires_grad_(False);ema_params=dict(ema.named_parameters());updates=0;history=[];orders=hashlib.sha256()
    watched={'encoder_stem':model.role.backbone.sequence_stem,'player_attention':model.role.backbone.encoder,
             'native_decoder':model.role.backbone.head.head_mu,'role_adapters':model.role.adapters,'probability_readout':model.head.logits,
             'velocity_readout':model.head.velocities};maximum={k:0. for k in watched};center_max=0.
    tm=torch.from_numpy(dataset.target_mean).double();ts=torch.from_numpy(dataset.target_std).double()
    for epoch in range(budget['passes']):
        order=np.random.default_rng(plan['permutation_seed']+epoch).permutation(len(dataset));orders.update(order.astype('<i8').tobytes())
        loader=torch.utils.data.DataLoader(dataset,batch_size=plan['batch_size'],sampler=order.tolist(),num_workers=0,collate_fn=leading_collate)
        rows=0;total=0.
        for batch in loader:
            require(not batch['forecast_shift'].any(),'Unexpected virtual training origin')
            obs={k:batch[k] for k in INPUTS};obs.update(target_mean=tm,target_std=ts)
            result=model.distribution(obs);mask=batch['target_mask'];y=batch['target'].double()*ts+tm
            loss=objective(result,y,mask,arm);require(torch.isfinite(loss),'Nonfinite training loss')
            opt.zero_grad(set_to_none=True);loss.backward()
            for k,m in watched.items():maximum[k]=max(maximum[k],grads(m))
            torch.nn.utils.clip_grad_norm_(params,plan['clip_norm'],error_if_nonfinite=True);opt.step()
            with torch.no_grad():
                center_max=max(center_max,float((result.offsets*result.probabilities[:,:,None,None]).sum(1).abs().max()))
                for k,p in model.named_parameters():
                    if p.requires_grad:ema_params[k].lerp_(p,1-plan['ema_decay'])
            n=int(mask.sum());rows+=n;total+=float(loss.detach())*n;updates+=1
        history.append(dict(pass_number=epoch+1,requested_rows=rows,objective=total/rows));print(arm,epoch+1,'/',budget['passes'],'updates',updates,flush=True)
    initial_state=initial.state_dict();changed=[k for k,v in ema.state_dict().items() if not torch.equal(v,initial_state[k])]
    for k,v in model.named_buffers():require(torch.equal(v,initial_state[k]),f'Unexpected buffer change {k}')
    require(updates==budget['updates'] and center_max<1e-10 and all(v['requested_rows']==len(dataset.source.valid_df) for v in history),
            'Wrong update budget, label exposure or centering')
    role_keys=['encoder_stem','player_attention','native_decoder','role_adapters'];head_keys=['probability_readout','velocity_readout']
    require(all((maximum[k]>0)==(arm!='energy_frozen') for k in role_keys) and all((maximum[k]>0)==(arm!='mean_mse') for k in head_keys),
            'Gradient did not reach exactly the intended model branches')
    require(any(k.startswith('role.') for k in changed)==(arm!='energy_frozen') and any(k.startswith('head.') for k in changed)==(arm!='mean_mse'),
            'Unexpected fixed EMA state changes')
    path=output/(arm+'.pt'); torch.save(dict(state=ema.state_dict(),arm=arm,plan_sha256=PLAN_SHA,source_sha256=plan['initial_checkpoint_sha256'],
                                             passes=budget['passes'],updates=updates),path)
    return dict(initial_sha256=model_hash(initial),model_state_sha256=model_hash(ema),checkpoint_sha256=file_hash(path),
                updates=updates,shuffle_sha256=orders.hexdigest(),history=history,gradient_max_unclipped=maximum,
                centered_offset_max_yards=center_max,changed_tensors=changed,parameters=sum(p.numel() for p in model.parameters()),
                head_parameters=sum(p.numel() for p in model.head.parameters()),seconds=time.monotonic()-start)


def release_plays(cache,roster,files):
    obs={k:serving.observation_fields(cache['data'][k]) for k in roster.game_play_id};parts={}
    for week,g in roster.groupby('week'):
        name=f'input_2023_w{week:02d}.csv';entry,=[f for f in files if f['path']=='data/raw/train/'+name];raw=(serving.RAW/name).read_bytes()
        require(hashlib.sha256(raw).hexdigest()==entry['sha256'],'Raw history checksum changed')
        hist=pd.read_csv(io.BytesIO(raw),usecols=KEYS+['x','y','player_role','player_to_predict','num_frames_output','play_direction'])
        for p in serving.make_plays(hist,g,obs,int(week)):parts[f'{p.game}_{p.play}']=p
    require(set(parts)==set(roster.game_play_id),'Missing release observation')
    return [parts[k] for k in roster.game_play_id]


@torch.inference_mode()
def predict(arm,model,plays,encoder):
    records=[];center_max=0.;velocity_max=0.;separation=0.;steps=0;entropy=0.;tracks=0;point_delta=0.
    for i in range(0,len(plays),64):
        chunk=plays[i:i+64];obs=encoder.inputs(chunk);obs.update(forecast_horizon=torch.tensor([p.horizon for p in chunk]),
            requested_player_mask=torch.arange(22)[None]<torch.tensor([len(p.ids) for p in chunk])[:,None],
            history_mask=torch.arange(20)[None]>=20-torch.tensor([min(20,p.history.shape[1]) for p in chunk])[:,None],
            target_mean=torch.from_numpy(encoder.mean),target_std=torch.from_numpy(encoder.std))
        point=model(obs)['mean'];out=model.distribution(obs);prob=out.probabilities;off=out.offsets
        center_max=max(center_max,float((off*prob[:,:,None,None]).sum(1).abs().max()));velocity_max=max(velocity_max,float(out.velocity.abs().max()))
        native=point[out.requested].double()*obs['target_std']+obs['target_mean'];point_delta=max(point_delta,float((native[out.mask]-out.center[out.mask]).abs().max()))
        for j in range(4):
            for k in range(j):separation+=float(torch.linalg.vector_norm((off[:,j]-off[:,k])[out.mask],dim=-1).sum());steps+=int(out.mask.sum())
        entropy+=float((-(prob*prob.clamp_min(1e-300).log()).sum(-1)).sum());tracks+=len(prob)
        index=0
        for p in chunk:
            n,h=len(p.ids),p.horizon;sl=slice(index,index+n);index+=n;sign=-1. if p.direction=='left' else 1.
            xy=p.prefix_xy[:,-1:]+sign*out.center[sl,:h].numpy();atoms=xy[:,None]+sign*off[sl,:,:h].numpy()
            records.append(pd.DataFrame(dict(game_id=p.game,play_id=p.play,nfl_id=np.repeat(p.ids,h),frame_id=np.tile(np.arange(1,h+1),n),
                week=p.week,player_role=np.repeat(p.roles,h),pred_x=xy[...,0].ravel(),pred_y=xy[...,1].ravel(),
                **{f'p{k}':np.repeat(prob[sl,k].numpy(),h) for k in range(4)},
                **{f'a{k}_{axis}':atoms[:,k,:,j].ravel() for k in range(4) for j,axis in enumerate('xy')})))
        require(index==len(prob),'Track layout differs')
    require(center_max<1e-10 and point_delta==0. and velocity_max<=8+1e-10 and separation>0,'Point path/velocity/diversity violation')
    return normalize_keys(pd.concat(records,ignore_index=True),arm),dict(max_center_error_yards=center_max,max_served_vs_native_yards=point_delta,
        max_abs_centered_velocity_yards_per_second=velocity_max,mean_pair_separation_yards=separation/steps,
        mean_entropy_nats=entropy/tracks,exp_mean_entropy=np.exp(entropy/tracks))


def raw_energy(frame,truth):
    # Recompute the categorical score from sealed original-field paths, track by track.
    y=truth[['x','y']].to_numpy();atoms=np.stack([frame[[f'a{k}_x',f'a{k}_y']].to_numpy() for k in range(4)],axis=1)
    prob=frame[[f'p{k}' for k in range(4)]].to_numpy();starts=np.flatnonzero(~frame.duplicated(KEYS[:3]));n=2*np.diff(np.r_[starts,len(frame)])
    p=prob[starts];require(np.array_equal(np.repeat(p,n//2,axis=0),prob),'Probabilities vary within a trajectory')
    np.testing.assert_allclose(p.sum(1),1,atol=1e-12,rtol=0)
    np.testing.assert_allclose(np.einsum('rk,rkc->rc',prob,atoms),frame[['pred_x','pred_y']],atol=1e-11,rtol=0)
    fit=(np.sqrt(np.add.reduceat(np.square(atoms-y[:,None]).sum(-1),starts,axis=0))*p).sum(1)
    for j in range(4):
        for k in range(j):fit-=p[:,j]*p[:,k]*np.sqrt(np.add.reduceat(np.square(atoms[:,j]-atoms[:,k]).sum(-1),starts))
    return float((np.sqrt(n)*fit).sum()/n.sum())


def run(mode,out,checkpoint):
    start=time.monotonic();plan,ck,cache,contract=resources(checkpoint);budget=plan[mode]
    out.mkdir(parents=True,exist_ok=False);train=cache['training'].iloc[:budget['train_plays']];dev=cache['validation'].iloc[:budget['development_plays']]
    require(len(train)==budget['train_plays'] and len(dev)==budget['development_plays'] and not set(train.game_id)&set(dev.game_id),'Cohort mismatch')
    enc=serving.SourceEncoder(contract);data={k:cache['data'][k] for k in train.game_play_id}
    ds=LeadingPlayDataset(enc.reference,enc.config,train,data,train=False);initial=create(ck);fits={};diagnostics={};sealed={}
    for arm in plan['arms']:fits[arm]=fit_arm(arm,initial,ds,plan,budget,out)
    require(all(len({f[k] for f in fits.values()})==1 for k in ['initial_sha256','shuffle_sha256','updates','parameters']),'Unmatched arms')
    plays=release_plays(cache,dev,ck['conditions']['cache_manifest']['dataset_files']);del data,cache,ds
    for arm in plan['arms']:
        path=out/(arm+'.pt');require(file_hash(path)==fits[arm]['checkpoint_sha256'],'Checkpoint hash mismatch')
        saved=torch.load(path,map_location='cpu',weights_only=True);model=create(ck);model.load_state_dict(saved['state'],strict=True)
        require(model_hash(model)==fits[arm]['model_state_sha256'] and saved['arm']==arm and saved['updates']==budget['updates'],'EMA reload differs')
        frame,diagnostics[arm]=predict(arm,model,plays,enc);p=out/(arm+'.parquet');frame.to_parquet(p,index=False);sealed[arm]=file_hash(p)
    print('All release-only forecast files sealed',flush=True)
    truth,raw=read_raw(serving.RAW,dev,ck['conditions']['cache_manifest']['dataset_files'],mode=='preflight')
    archive_hash='e3fe643d963f90ff79939d697a14221053c93704dc7256f9f1d7930ee870c3c2';require(file_hash(ARCHIVE)==archive_hash,'Role reference changed')
    base=normalize_keys(pd.read_parquet(ARCHIVE),'original role').set_index(KEYS).loc[pd.MultiIndex.from_frame(truth[KEYS])].reset_index()
    require(np.array_equal(base[['x','y']],truth[['x','y']]),'Reference raw labels differ')
    errors={};energies={};y=truth[['x','y']].to_numpy()
    for arm in plan['arms']:
        p=out/(arm+'.parquet');require(file_hash(p)==sealed[arm],'Changed sealed forecast');frame=pd.read_parquet(p)
        require(frame[KEYS+['week']].equals(truth[KEYS+['week']]),'Incomplete or wrong development keys')
        errors[arm]=squared_errors(frame[['pred_x','pred_y']].to_numpy()-y);energies[arm]=raw_energy(frame,truth)
        if arm=='energy_frozen':
            native_delta=float(np.abs(frame[['pred_x','pred_y']].to_numpy()-base[['pred_x','pred_y']].to_numpy()).max());require(native_delta<=2e-4,'Frozen role forecast mismatch')
    scores={a:pooled_rmse(e) for a,e in errors.items()};pairs={}
    if mode=='production':
        require(len(truth)==62758 and truth.game_id.nunique()==32,'Incomplete production development split')
        for ref in ('energy_frozen','mean_mse'):
            pairs['energy_end_to_end_vs_'+ref]=paired_game_bootstrap(errors['energy_end_to_end'],errors[ref],truth.game_id,2000,0)
    report=dict(mode=mode,execution_only=mode=='preflight',plan_sha256=PLAN_SHA,protocol_sha256=plan['protocol_sha256'],
        source_checkpoint_sha256=plan['initial_checkpoint_sha256'],train_plays=len(train),dev_plays=len(dev),
        train_games=train.game_id.nunique(),dev_games=truth.game_id.nunique(),raw_dev_rows=len(truth),train_rows=fits[plan['arms'][0]]['history'][0]['requested_rows'],
        raw_dev_sha256=raw,forecasts_sha256=sealed,fits=fits,diagnostics=diagnostics,raw_rmse_yards=scores,raw_player_energy_yards=energies,
        frozen_vs_verified_role_max_yards=native_delta,paired_game_gains=pairs,cpu_affinity=sorted(os.sched_getaffinity(0)),wall_seconds=time.monotonic()-start,
        production_gain_vs_mse_at_least_0_005=(scores['mean_mse']-scores['energy_end_to_end']>=.005) if mode=='production' else None,
        production_point_target_met=(scores['energy_end_to_end']<=.45) if mode=='production' else None,
        implementation_sha256={p.name:file_hash(p) for p in (Path(__file__),HERE/'model.py')})
    dump(out/'receipt.json',report);print(json.dumps(dict(mode=mode,updates=budget['updates'],rows=len(truth),rmse=scores,energy=energies)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mode',required=True,choices=('preflight','production'))
    p.add_argument('--output',type=Path);p.add_argument('--checkpoint',type=Path);a=p.parse_args();run(a.mode,a.output or RUNTIME/a.mode,a.checkpoint)
