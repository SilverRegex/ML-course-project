"""Verify the producer's full merge and bind it to native sources and independent raw truth."""
import json
import hashlib
import re
import subprocess
import sys

import numpy as np
import pandas as pd
from correction import HERE, ROOT, KEY, OBS, PRED, digest_array, ordered, require, sha

PRODUCER=ROOT/'research/crossfit_champion'
sys.path.insert(0,str(PRODUCER))
import folds

EXTRACT=ROOT/'runtime/origin_innovation/extraction'
ARCHIVE=ROOT/'runtime/discovery_slices/champion_temporal_huber/evaluation/final_predictions.parquet'
CHECKPOINT=ROOT/'runtime/role_priority/champion_huber_final.pt'
ASSIGNMENT='f6aa0af6f61392ab54947e4b3f1f1dc22cafd9afdbae821743553fece7caf42d'
NORMALIZATIONS={1:'2675eaed90fe254adab2af84ab5a2a7493a4fdcb556b69223d318860f25c713d',2:'c1504c2d0880f95aadf3c9137f406f3f5e816fac1a6693efeb2259cdedcc1fb1',3:'e46efe7fa8acdc34c92e05d8b9e8027cfe085c9df3830586bd44ddc791368afe'}


def baseline_manifest():
    p=EXTRACT/'manifest.json'; require(sha(p)=='827e5006dcfe18f3bbcf87be9d5400348dc351722a22762c1d5dee22f40364ef','Native extraction manifest changed')
    value=json.loads(p.read_text());require(sha(CHECKPOINT)==value['checkpoint_sha256'],'Full Huber checkpoint changed');return value


def plan():
    result=json.loads((PRODUCER/'game_folds.json').read_text());require(folds.hash_json(result)==ASSIGNMENT,'Wrong frozen game assignment');return result


def tables(split, obs_path, native_path, manifest):
    pinned=EXTRACT/f'{split}_features.parquet'
    require(sha(pinned)==manifest['artifacts'][pinned.name],'Unverified native release table')
    ref=ordered(pd.read_parquet(pinned,columns=list(dict.fromkeys(OBS+PRED))))
    obs=ordered(pd.read_parquet(obs_path,columns=OBS));pred=ordered(pd.read_parquet(native_path,columns=PRED))
    require(obs.equals(ref[OBS]) and pred[KEY].equals(ref[KEY]),'Supplied observation values or native request keys differ')
    if split=='train':
        require(pred.equals(ref[PRED]),'Native in-sample forecasts differ from the pinned full Huber extraction')
    else:
        expected=manifest['direct_replay']['archived_predictions_sha256'];require(sha(ARCHIVE)==expected,'Development Huber archive changed')
        archived=ordered(pd.read_parquet(ARCHIVE,columns=PRED));require(pred.equals(archived),'Deployment base must equal fixed full champion archive')
        require(np.max(np.abs(pred[['pred_x','pred_y']].to_numpy()-ref[['pred_x','pred_y']].to_numpy()))<=2e-4,'Development release replay mismatch')
    return obs,pred


def raw_truth(obs,split,manifest):
    chunks=[];weeks=range(1,17) if split=='train' else [17,18]; require(set(obs.week)==set(weeks),'Wrong split weeks')
    for week in weeks:
        path=folds.RAW/f'output_2023_w{week:02d}.csv';require(sha(path)==manifest['raw_sha256'][path.name],'Raw CSV hash mismatch')
        df=pd.read_csv(path,usecols=KEY+['x','y'])
        if split=='train':
            designated=obs.loc[obs.week==week,KEY[:2]].drop_duplicates();df=df.merge(designated,on=KEY[:2],how='inner',validate='many_to_one')
        chunks.append(df.assign(week=week))
    truth=ordered(pd.concat(chunks));require(truth[KEY+['week']].equals(obs[KEY+['week']]),'Raw key/week mismatch')
    n,g,p=(498849,240,12544) if split=='train' else (62758,32,1559)
    require((len(obs),obs.game_id.nunique(),len(obs[KEY[:2]].drop_duplicates()))==(n,g,p),'Wrong official cohort');return truth


def envelope(receipt, frozen):
    require(receipt.get('assignment_sha256')==ASSIGNMENT and receipt.get('rows')==498849 and receipt.get('games')==240,'Expected a complete three-fold release receipt')
    records=receipt.get('fold_receipts',[]);require(isinstance(records,list) and len(records)==3 and {v['fold'] for v in records}=={1,2,3},'Missing or duplicate full folds')
    for f in frozen['folds']:
        n=f['fold']; rec=next(v for v in records if v['fold']==n); fit_plays=12544-f['held_out_plays']; steps=fit_plays//64
        expected={'schema':'crossfit-fold-predictions-v1','fold':n,'smoke':False,'final_pass':120,'assignment_sha256':ASSIGNMENT,'normalization_sha256':NORMALIZATIONS[n],'model_kind':'ema','raw_verified':True,'held_out_plays':f['held_out_plays'],'training_plays':fit_plays,'rows':f['held_out_rows'],'prediction_keys_sha256':f['held_out_keys_sha256'],'optimizer_updates':120*steps,'ema_updates':90*steps}
        for k,v in expected.items(): require(type(rec.get(k)) is type(v) and rec[k]==v,f'Fold {n} fails full-run provenance: {k}')
        for k in ('identity_sha256','predictions_sha256','state_sha256'):require(isinstance(rec.get(k),str) and re.fullmatch('[0-9a-f]{64}',rec[k]),f'Invalid fold {k}')
        require(all(np.isfinite(rec.get(k,np.nan)) for k in ('raw_rmse_yards','cached_rmse_yards')),'Invalid fold score')
    for k in ('identity_sha256','predictions_sha256','state_sha256'):require(len({r[k] for r in records})==3,'Reused fold artifact')


def verified_teacher(path,receipt_path,native,truth,trusted_receipt=None,runs=None):
    raw_receipt=receipt_path.read_bytes()
    rec_digest=hashlib.sha256(raw_receipt).hexdigest()
    if trusted_receipt is not None:require(rec_digest==trusted_receipt,'Trusted merge receipt digest differs')
    receipt=json.loads(raw_receipt);frozen=plan();envelope(receipt,frozen)
    with path.open('rb') as stream:
        require(hashlib.file_digest(stream,'sha256').hexdigest()==receipt['teacher_sha256'],'Merged teacher checksum differs');stream.seek(0);merged=pd.read_parquet(stream)
    require(list(merged)==folds.COLUMNS and all(merged[k].dtype==np.int64 for k in KEY+['week','fold']),'Teacher schema differs from producer')
    merged=ordered(merged);require(merged[KEY+['week']].equals(truth[KEY+['week']]) and folds.key_hash(merged)==frozen['cohort_forecast_keys_sha256'],'Teacher does not cover the exact original keys')
    # The receipt and row hashes cannot, by themselves, attest model training.
    # Verify the live producer's published release, including original full states.
    cmd=[str(HERE/'after_merge.sh'),'--verify-only']
    if runs is not None:
        cmd+=['--fold-runs', *map(str,runs)]
    verified=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True)
    require(verified.returncode==0,'Full fold state verification failed: '+verified.stderr[-1000:])
    proof=json.loads(verified.stdout.strip().splitlines()[-1])
    require(proof['verified_merge_receipt_sha256']==rec_digest and proof['teacher_sha256']==receipt['teacher_sha256'],'Teacher differs from the state-verified supervisor release')
    for f in frozen['folds']:
        n=f['fold']; mask=truth.game_id.isin(f['held_out_games']);expected=truth.loc[mask].reset_index(drop=True); frame=merged.loc[mask].reset_index(drop=True)
        folds.verify_frame(frame,expected,n); rec=next(r for r in receipt['fold_receipts'] if r['fold']==n)
        require(folds.key_hash(frame)==rec['prediction_keys_sha256'] and set(frame.game_id)==set(f['held_out_games']) and set(f['held_out_games']).isdisjoint(f['training_games']),'Wrong held-out game membership')
        xy=frame[['pred_x','pred_y']].to_numpy(dtype='float64');require(not np.array_equal(xy,native.loc[mask,['pred_x','pred_y']].to_numpy()),'Native predictions are reused as a held-out fold')
        rmse=float(np.sqrt(np.mean((xy-expected[['x','y']].to_numpy())**2)));require(abs(rmse-rec['raw_rmse_yards'])<=1e-12 and abs(rmse-rec['cached_rmse_yards'])<=2e-6,'Independent fold RMSE differs')
    return merged[PRED],dict(teacher_sha256=receipt['teacher_sha256'],merge_receipt_sha256=rec_digest,assignment_sha256=ASSIGNMENT,fold_receipts=receipt['fold_receipts'],verification='frozen_supervisor_release_full_state_replay',producer_release=proof['producer'])
