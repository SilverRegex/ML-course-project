"""Run one registered fit per process and score all sealed outputs using the registered primitives."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

STUDY = Path(__file__).resolve().parents[1]/'end_to_end_path_energy'
sys.path.insert(0,str(STUDY))
import experiment as exp


def worker(arm,mode,output):
    plan,ck,cache,contract=exp.resources(None); budget=plan[mode]
    exp.require(arm in plan['arms'], 'Arm not in fixed plan')
    train=cache['training'].head(budget['train_plays']); dev=cache['validation'].head(budget['development_plays'])
    exp.require(len(train)==budget['train_plays'] and len(dev)==budget['development_plays'] and set(train.game_id).isdisjoint(dev.game_id), 'Wrong fit or evaluation cohort')
    encoder=exp.serving.SourceEncoder(contract)
    ds=exp.LeadingPlayDataset(encoder.reference,encoder.config,train,{k:cache['data'][k] for k in train.game_play_id},train=False)
    print(f'Fitting {arm}: {len(train)} plays, {budget["updates"]} updates, CPU {sorted(os.sched_getaffinity(0))}',flush=True)
    fit=exp.fit_arm(arm,exp.create(ck),ds,plan,budget,output)
    exp.require(all(row['requested_rows']==(498849 if mode=='production' else len(ds.source.valid_df)) for row in fit['history']), 'Wrong exposure')
    checkpoint=output/(arm+'.pt'); exp.require(exp.file_hash(checkpoint)==fit['checkpoint_sha256'],'Checkpoint bytes changed')
    saved=exp.torch.load(checkpoint,map_location='cpu',weights_only=True);model=exp.create(ck);model.load_state_dict(saved['state'],strict=True)
    exp.require(exp.model_hash(model)==fit['model_state_sha256'] and saved['arm']==arm and saved['updates']==budget['updates'], 'Wrong EMA reload')
    plays=exp.release_plays(cache,dev,ck['conditions']['cache_manifest']['dataset_files']);del ds,cache
    frame,diag=exp.predict(arm,model,plays,encoder);path=output/(arm+'.parquet');frame.to_parquet(path,index=False)
    seal=dict(arm=arm,mode=mode,plan=exp.PLAN_SHA,fit=fit,diagnostics=diag,forecast=exp.file_hash(path),cpu=sorted(os.sched_getaffinity(0)))
    exp.dump(output/(arm+'.json'),seal)


def score(mode,output):
    plan,ck,cache,_=exp.resources(None);budget=plan[mode];dev=cache['validation'].head(budget['development_plays']);train=cache['training'].head(budget['train_plays']);del cache
    arms=plan['arms']; fits={};diags={};sealed={}; errors={}; energies={};cpus={}
    for arm in arms:
        rec=json.loads((output/(arm+'.json')).read_bytes());exp.require((rec['arm'],rec['mode'],rec['plan'])==(arm,mode,exp.PLAN_SHA),'Invalid member seal')
        fits[arm]=rec['fit'];diags[arm]=rec['diagnostics'];sealed[arm]=rec['forecast'];cpus[arm]=rec['cpu']
        exp.require(exp.file_hash(output/(arm+'.parquet'))==sealed[arm] and exp.file_hash(output/(arm+'.pt'))==fits[arm]['checkpoint_sha256'],'Member artifacts changed')
    exp.require(all(len({v[k] for v in fits.values()})==1 for k in ('initial_sha256','shuffle_sha256','updates','parameters')), 'Unmatched fits')
    truth,raw=exp.read_raw(exp.serving.RAW,dev,ck['conditions']['cache_manifest']['dataset_files'],mode=='preflight'); y=truth[['x','y']].to_numpy()
    exp.require(exp.file_hash(exp.ARCHIVE)=='e3fe643d963f90ff79939d697a14221053c93704dc7256f9f1d7930ee870c3c2','Frozen role forecast changed')
    base=exp.normalize_keys(exp.pd.read_parquet(exp.ARCHIVE),'original').set_index(exp.KEYS).loc[exp.pd.MultiIndex.from_frame(truth[exp.KEYS])].reset_index()
    exp.require(exp.np.array_equal(base[['x','y']],y),'Raw weekly labels differ from archive')
    for arm in arms:
        f=exp.pd.read_parquet(output/(arm+'.parquet'));exp.require(f[exp.KEYS+['week']].equals(truth[exp.KEYS+['week']]),'Raw keys differ')
        xy=f[['pred_x','pred_y']].to_numpy();errors[arm]=exp.squared_errors(xy-y);energies[arm]=exp.raw_energy(f,truth)
        if arm=='energy_frozen':
            delta=float(abs(xy-base[['pred_x','pred_y']].to_numpy()).max());exp.require(delta<=2e-4,'Frozen role parity failure')
    scores={k:exp.pooled_rmse(v) for k,v in errors.items()}; pairs={}
    if mode=='production':
        exp.require(len(truth)==62758 and truth.game_id.nunique()==32,'Incomplete development cohort')
        for ref in ('energy_frozen','mean_mse'):pairs['energy_end_to_end_vs_'+ref]=exp.paired_game_bootstrap(errors['energy_end_to_end'],errors[ref],truth.game_id,2000,0)
    exp.dump(output/'receipt.json',dict(mode=mode,execution_only=mode=='preflight',plan_sha256=exp.PLAN_SHA,protocol_sha256=plan['protocol_sha256'],
             source_checkpoint_sha256=plan['initial_checkpoint_sha256'],train_plays=len(train),dev_plays=len(dev),train_games=train.game_id.nunique(),dev_games=truth.game_id.nunique(),
             raw_dev_rows=len(truth),train_rows=fits[arms[0]]['history'][0]['requested_rows'],raw_dev_sha256=raw,forecasts_sha256=sealed,fits=fits,diagnostics=diags,
             raw_rmse_yards=scores,raw_player_energy_yards=energies,frozen_vs_verified_role_max_yards=delta,paired_game_gains=pairs,cpu_affinities=cpus,
             production_gain_vs_mse_at_least_0_005=(scores['mean_mse']-scores['energy_end_to_end']>=.005) if mode=='production' else None,
             production_point_target_met=(scores['energy_end_to_end']<=.45) if mode=='production' else None,
             implementation_sha256={k:exp.file_hash(STUDY/k) for k in ('model.py','experiment.py')}))
    print(json.dumps({'rmse_yards':scores,'mode':mode}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['fit','score']);parser.add_argument('mode',choices=['preflight','production']);parser.add_argument('output',type=Path);parser.add_argument('--arm',choices=['energy_frozen','energy_end_to_end','mean_mse']);a=parser.parse_args()
    if a.action=='fit':worker(a.arm,a.mode,a.output)
    else:score(a.mode,a.output)
