"""Sequential, observation-only fixed-pass fold replay and physical-coordinate means."""
import argparse
import fcntl
import gc
import hashlib
import io
import itertools
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

from audit import CACHE, COMMIT, FROZEN, HERE, IDENTITIES, OUT, PROTOCOL, RAW, ROOT, RUN, membership, read, require, setup, sha

FULL=ROOT/'runtime/role_priority/champion_huber_final.pt'
ARCHIVE=ROOT/'runtime/blend_capacity/replays/champion_temporal_huber'
MEMBERS=('fold_1','fold_2','fold_3','full_huber')
MEANS={'fold_mean':MEMBERS[:3],'four_way_mean':MEMBERS}


def verify_merge(cf):
    stage=read(RUN/'status.json');root=RUN/'merged';rec=read(root/'receipt.json');teacher=root/'teacher.parquet'
    require(stage['stage']=='complete' and Path(stage['receipt'])==root/'receipt.json' and
            stage['teacher_sha256']==rec['teacher_sha256']==sha(teacher),'Missing verified producer completion or corrupt merge')
    plan=cf.frozen();manifest,train=cf.folds.inputs(CACHE);raw=cf.folds.raw_rows(train,manifest,RAW,coordinates=True)
    merged=cf.pd.read_parquet(teacher).sort_values(cf.KEYS).reset_index(drop=True)
    require(rec['assignment_sha256']==cf.ASSIGNMENT and (rec['rows'],rec['games'])==(498849,240) and
            len(rec['fold_receipts'])==3 and merged[cf.KEYS+['week']].equals(raw[cf.KEYS+['week']]) and
            cf.folds.key_hash(merged)==plan['cohort_forecast_keys_sha256'],'Merged row/assignment identity mismatch')
    for f in plan['folds']:
        n=f['fold'];run=RUN/f'fold_{n}';require(sha(run/'identity.json')==IDENTITIES[n-1],'Changed fold identity')
        target=raw[raw.game_id.isin(f['held_out_games'])].reset_index(drop=True)
        pred,metadata=cf.expected_full(run,f,train,target)
        require([v for v in rec['fold_receipts'] if v['fold']==n]==[metadata],'Merged fold receipt differs from verified final state')
        pred=pred.sort_values(cf.KEYS).reset_index(drop=True)
        require(pred.equals(merged[merged.fold.eq(n)].reset_index(drop=True)),'Merged predictions differ from source fold')
        score=float(cf.np.sqrt(cf.np.mean((pred[['pred_x','pred_y']].to_numpy()-target[['x','y']].to_numpy())**2)))
        require(abs(score-metadata['raw_rmse_yards'])<=1e-12,'Crossfit training-game out-of-fold score mismatch')
    return rec,sha(root/'receipt.json')


def release_plays(origins,cache,name,manifest,roster=None):
    roster=cache[name] if roster is None else roster
    safe={k:origins.observation_fields(cache['data'][k]) for k in roster.game_play_id}
    hashes={Path(r['path']).name:r['sha256'] for r in manifest['dataset_files']};plays={}
    for week,group in roster.groupby('week'):
        filename=f'input_2023_w{int(week):02d}.csv';payload=(RAW/filename).read_bytes()
        require(hashlib.sha256(payload).hexdigest()==hashes[filename],'Weekly observation checksum mismatch')
        raw=origins.pd.read_csv(io.BytesIO(payload),usecols=origins.KEYS+['player_to_predict','player_role','play_direction','num_frames_output','x','y'])
        for p in origins.make_plays(raw,group,safe,int(week)):plays[f'{p.game}_{p.play}']=p
    require(set(plays)==set(roster.game_play_id),'Wrong release play coverage')
    return [plays[k] for k in roster.game_play_id]


def predict(cf,origins,weights,contract,plays):
    np,pd,torch=cf.np,cf.pd,cf.torch
    model=cf.trainer.make_model('champion',hidden_dim=256).cpu().eval().requires_grad_(False)
    model.load_state_dict(weights,strict=True);encoder=origins.SourceEncoder(contract);parts=[];batches=0;forward_time=0.;start=time.monotonic()
    with torch.inference_mode():
        for i in range(0,len(plays),64):
            batch=plays[i:i+64];features=encoder.inputs(batch)
            require(set(features)=={'dynamic','static','player_mask'},'Unexpected inference tensors')
            t=time.monotonic();means=model(features)['mean'].numpy();forward_time+=time.monotonic()-t;batches+=1
            for play,m in zip(batch,means,strict=True):
                n,h=len(play.ids),play.horizon;sign=-1. if play.direction=='left' else 1.
                xy=(play.prefix_xy[:,-1:]+sign*(m[:n,:h].astype(np.float64)*encoder.std+encoder.mean)).reshape(-1,2)
                require(np.isfinite(xy).all(),'Nonfinite decoded coordinates')
                parts.append(pd.DataFrame(dict(game_id=play.game,play_id=play.play,nfl_id=np.repeat(play.ids,h),frame_id=np.tile(np.arange(1,h+1),n),
                    week=play.week,player_role=np.repeat(play.roles,h),play_direction=play.direction,pred_x=xy[:,0],pred_y=xy[:,1])))
    f=pd.concat(parts,ignore_index=True).sort_values(cf.KEYS).reset_index(drop=True)
    require(not f.duplicated(cf.KEYS).any(),'Duplicate model keys')
    return f,dict(parameters=sum(p.numel() for p in model.parameters()),forward_batches=batches,batch_size=64,
                  torch_forward_seconds=forward_time,encode_forward_decode_seconds=time.monotonic()-start)


def bootstrap_report(table,truth):
    import numpy as np
    import pandas as pd
    from analyze_leading import paired_game_bootstrap,pooled_rmse,squared_errors
    y=truth[['x','y']].to_numpy();xy={k:table[[k+'_x',k+'_y']].to_numpy() for k in [*MEMBERS,*MEANS]}
    errors={k:squared_errors(v-y) for k,v in xy.items()}
    games=pd.DataFrame(dict(game_id=table.game_id,week=table.week,rows=1,**errors)).groupby(['game_id','week']).sum()
    masks={'all':np.ones(len(y),bool),'week17':truth.week.eq(17),'week18':truth.week.eq(18),'defender':table.player_role.eq('Defensive Coverage'),
           'receiver':table.player_role.eq('Targeted Receiver'),'after_frame_10':table.frame_id.gt(10)}
    scores={k:{s:pooled_rmse(e[m]) for s,m in masks.items()} for k,e in errors.items()}
    comparisons=[(k,'full_huber') for k in ['fold_mean','four_way_mean',*MEMBERS[:3]]]+[('four_way_mean','fold_mean')]+[('fold_mean',k) for k in MEMBERS[:3]]
    paired={}
    for a,b in comparisons:
        d=games[b]-games[a];v=paired_game_bootstrap(errors[a],errors[b],table.game_id,2000,0)
        paired[a+'_vs_'+b]=dict(v,wins=int((d>0).sum()),ties=int((d==0).sum()),losses=int((d<0).sum()),
                                   point_gain_above_0_005=bool(v['improvement_yards']>.005),positive_lower_bound=bool(v['ci95_low_yards']>0))
    diversity={}
    for k,members in MEANS.items():
        avg=np.stack([xy[m] for m in members],axis=0).mean(axis=0);np.testing.assert_array_equal(avg,xy[k])
        member_mse=float(np.mean([errors[m].mean()/2 for m in members]));ens_mse=float(errors[k].mean()/2)
        spread=float(np.mean([np.mean((xy[m]-avg)**2) for m in members]));require(abs(member_mse-ens_mse-spread)<1e-12,'MSE diversity decomposition mismatch')
        diversity[k]=dict(mean_member_mse_yards2=member_mse,ensemble_mse_yards2=ens_mse,member_spread_yards2=spread)
    disagreement={a+'_vs_'+b:float(np.sqrt(np.mean((xy[a]-xy[b])**2))) for a,b in itertools.combinations(MEMBERS,2)}
    return scores,paired,diversity,disagreement,games


def full_inputs(cf):
    require(sha(FULL)=='940b9bc75f61819462a847648acb86b6cf967d907684b1cc17dc2b50a82ebd2c' and
            sha(ARCHIVE/'final_evaluation.json')=='9ea4746ff679c3b5f2ede8e74fa3d96f223a64e3e35c20bdc92344ce78d0745c','Full reference differs')
    require(sha(RUN/'source/research/origin_innovation/extract.py')=='0e7640bdcfcd5df5d8d9b446db8ed85db044a3ee93b7668b58beae74ae2c5f6f','Origin encoder differs')
    sys.path.insert(0,str(RUN/'source/research/origin_innovation'));import extract as origins
    ck=cf.torch.load(FULL,map_location='cpu',weights_only=True);c=ck['conditions'];cache,contract=origins.load_inputs(CACHE,c,cf.temporal_norm)
    require(ck['epoch']==120 and ck['model_kind']=='ema' and ck['selection']=='fixed_final_pass' and c['arguments']['loss']=='temporal_huber' and
            c['arguments']['seed']==0 and contract['split']['training_weeks']==list(range(1,17)) and contract['split']['training_games']==240,
            'Wrong full-comparator recipe or fitting cohort')
    return origins,ck,cache,contract


def score(cf,dest):
    started=time.monotonic();cpu=time.process_time();rec,mergesha=verify_merge(cf)
    recorded=read(OUT/'normalization_audit.json');now=membership(cf,False)
    require(recorded['full_normalization_recomputed'] and recorded['folds']==now['folds'] and recorded['protocol_sha256']==PROTOCOL,
            'Complement-only normalization reconstruction receipt differs')
    origins,ck,cache,full_contract=full_inputs(cf);manifest=ck['conditions']['cache_manifest'];dev=cache['validation']
    plays=release_plays(origins,cache,'validation',manifest);del cache;gc.collect()
    table=None;cost={};states={};metadata=cf.KEYS+['week','player_role','play_direction']
    for name in MEMBERS:
        if name=='full_huber':
            weights=ck['state_dict'];contract=full_contract;states[name]=dict(checkpoint_sha256=sha(FULL),pass_number=ck['epoch'],
                fit_games=240,fit_plays=12544,fit_rows=498849,normalization_sha256=contract['contract_sha256'],
                optimizer_updates=120*(12544//64),ema_updates=90*(12544//64))
        else:
            n=int(name[-1]);d=RUN/name;r=next(v for v in rec['fold_receipts'] if v['fold']==n);pointer=d/'training_state/latest.json'
            require(read(pointer)['sha256']==r['state_sha256'] and read(pointer)['completed_pass']==120,'Final state changed after merge verification')
            s=cf.load_training_state(pointer,read(d/'identity.json'));require(s['completed_pass']==120 and s['ema']['updates']==r['ema_updates'],'Expected final EMA')
            weights=s['ema']['state'];del s;contract=read(d/'normalization.json');require(contract['contract_sha256']==cf.NORMALIZATIONS[n],'Wrong fold scale')
            states[name]=dict(recorded['folds'][n-1],state_sha256=r['state_sha256'],pass_number=120)
        f,cost[name]=predict(cf,origins,weights,contract,plays);del weights
        if table is None:table=f[metadata].copy()
        require(table[metadata].equals(f[metadata]),'Member key/role/week mismatch')
        table[[name+'_x',name+'_y']]=f[['pred_x','pred_y']].to_numpy()
        print(name,'release keys',len(f),'wall seconds',round(cost[name]['encode_forward_decode_seconds'],2),flush=True)
    for name,members in MEANS.items():
        table[[name+'_x',name+'_y']]=cf.np.stack([table[[m+'_x',m+'_y']].to_numpy() for m in members]).mean(axis=0)
    p=dest/'forecasts.parquet';table.to_parquet(p,index=False);require(cf.pd.read_parquet(p).equals(table),'Forecast publication differs')
    truth,hashes=origins.read_raw(RAW,dev,manifest['dataset_files'],False);base_receipt=read(ARCHIVE/'final_evaluation.json')
    require(len(truth)==62758 and truth.game_id.nunique()==32 and len(truth[cf.KEYS[:2]].drop_duplicates())==1559 and
            table[cf.KEYS+['week']].equals(truth[cf.KEYS+['week']]) and hashes==base_receipt['raw_target_sha256'],'Raw development key/week mismatch')
    ap=ARCHIVE/'final_predictions.parquet';require(sha(ap)==base_receipt['prediction_sha256'],'Full archive hash mismatch')
    archived=cf.pd.read_parquet(ap).sort_values(cf.KEYS).reset_index(drop=True)
    require(archived[cf.KEYS].equals(truth[cf.KEYS]) and cf.np.array_equal(archived[['x','y']],truth[['x','y']]),'Raw/archive labels or keys differ')
    scores,paired,spread,disagreement,games=bootstrap_report(table,truth);gp=dest/'games.csv';games.to_csv(gp,float_format='%.17g')
    delta=float(cf.np.max(cf.np.abs(archived[['pred_x','pred_y']].to_numpy()-table[['full_huber_x','full_huber_y']].to_numpy())))
    require(delta<=2e-4 and abs(scores['full_huber']['all']-base_receipt['replay_rmse_yards'])<=2e-6,'Full Huber replay mismatch')
    require(sha(RUN/'merged/receipt.json')==mergesha,'Merge receipt changed during scoring')
    report=dict(protocol_sha256=PROTOCOL,producer_commit=COMMIT,merge_receipt_sha256=mergesha,teacher_sha256=rec['teacher_sha256'],
                development_rows=len(truth),development_games=len(games),states=states,normalization_audit_sha256=sha(OUT/'normalization_audit.json'),
                parameter_count=cost['full_huber']['parameters'],serial_member_cost=cost,means={k:dict(members=ms,weight_per_member=1/len(ms),
                forwards_per_play=len(ms),summed_member_forward_seconds=sum(cost[m]['torch_forward_seconds'] for m in ms),
                summed_serial_encode_to_decode_seconds=sum(cost[m]['encode_forward_decode_seconds'] for m in ms)) for k,ms in MEANS.items()},
                scores_yards=scores,paired_game_gains=paired,diversity=spread,pairwise_coordinate_disagreement_rms_yards=disagreement,
                raw_development_key_sha256=cf.folds.key_hash(truth),key_encoding='sorted game_id,play_id,nfl_id,frame_id as little-endian int64',
                validation_raw_sha256=hashes,full_archive_sha256=sha(ap),full_replay_max_abs_yards=delta,forecast_sha256=sha(p),
                game_sums_sha256=sha(gp),script_sha256=sha(Path(__file__)),cpu_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-started)
    (dest/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return report


def smoke(cf):
    # Exercise the inference/decode path with the previously published training-game smoke, never interim production states.
    origins,ck,cache,_=full_inputs(cf);d=ROOT/'research/crossfit_champion/runs/smoke';id_=read(d/'identity.json');r=read(d/'receipt.json')
    roster=cache['training'].loc[cache['training'].game_id.astype(int).isin(id_['held_out_games'])]
    require(id_['recipe']['smoke'] and id_['recipe']['epochs']==2 and roster.week.max()<=16,'Invalid smoke cohort')
    plays=release_plays(origins,cache,'training',ck['conditions']['cache_manifest'],roster)
    state=cf.load_training_state(d/'training_state/latest.json',id_);contract=read(d/'normalization.json')
    frame,_=predict(cf,origins,state['ema']['state'],contract,plays);expected=cf.pd.read_parquet(d/'predictions.parquet').sort_values(cf.KEYS).reset_index(drop=True)
    require(frame[cf.KEYS].equals(expected[cf.KEYS]) and sha(d/'predictions.parquet')==r['predictions_sha256'],'Smoke reference key/hash mismatch')
    delta=float(cf.np.abs(frame[['pred_x','pred_y']]-expected[['pred_x','pred_y']]).to_numpy().max());require(delta<=2e-4,'Smoke coordinate mismatch')
    return dict(training_week=int(roster.week.iloc[0]),plays=len(plays),rows=len(frame),stage='published_pass_2_smoke_only',
                key_parity=True,max_coordinate_difference_yards=delta,scored_development=False,production_merge_required=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--smoke',action='store_true');args=parser.parse_args();cf=setup()
    if args.smoke:print(json.dumps(smoke(cf),indent=2))
    else:
        require(read(RUN/'status.json')['stage']=='complete','Producer merge is pending')
        with (OUT/'score.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            dest=OUT/'final'
            if dest.exists():
                r=read(dest/'result.json');require(r['protocol_sha256']==PROTOCOL and
                    sha(dest/'forecasts.parquet')==r['forecast_sha256'] and sha(dest/'games.csv')==r['game_sums_sha256'] and
                    sha(RUN/'merged/receipt.json')==r['merge_receipt_sha256'],'Published result identity differs')
            else:
                with TemporaryDirectory(dir=OUT,prefix='.score-') as tmp:
                    stage=Path(tmp)/'complete';stage.mkdir();r=score(cf,stage)
                    require(sum(p.stat().st_size for d in (HERE,OUT) for p in d.rglob('*') if p.is_file())<100_000_000,'Study disk budget exceeded')
                    stage.rename(dest)
        print(json.dumps({k:v['all'] for k,v in r['scores_yards'].items()}))
