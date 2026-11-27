"""Read-only t_a800 consumer for the two fixed-pass coordinate encoders."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'research/role_priority')]
from analyze_leading import KEYS, align_predictions, paired_game_bootstrap, pooled_rmse, squared_errors
from diagnostics_routing import SNAPSHOT, SNAPSHOT_HASH, checked_bytes, read_truth

COMMIT = '5c817def2f9c008d4110490c97f64fb4fa903bc9'
REMOTE = f'/AIRvePFS/dair/zcy-data/nfl-trajectory/releases/pass-frame-{COMMIT}/out/neural/pass_frame_pair'
OUT = ROOT/'runtime/pass_frame_comparison'; MODELS = ('pass_frame_pass','pass_frame_field')
HUBER = ROOT/'runtime/blend_capacity/replays/champion_temporal_huber/final_predictions.parquet'
HUBER_SHA = '77b1aaec7ef4a8a741517faaf5acd4093fa3b0b7b38f5a4de244953bf6941bae'
SPLIT = 'd15003dd4e0f0648ae03092247cff70a6dd62e38a3004abcfb47663e3fe488bd'


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def check(ok,msg):
    if not ok: raise ValueError(msg)


def read(p): return json.loads(p.read_bytes())


def write(p,value): p.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def fetch(relative):
    # All paths are assembled from fixed literals; host and operation are read-only.
    return subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8','t_a800','cat',REMOTE+'/'+relative],
                          capture_output=True,check=True,timeout=90).stdout


def collect(folder,phase):
    for name in (phase+'_acceptance.json',): (folder/name).write_bytes(fetch(name))
    for model in MODELS:
        d=folder/model;d.mkdir()
        for name in ('final_evaluation.json','final_predictions.parquet'):
            (d/name).write_bytes(fetch(f'replay/{phase}/{model}/evaluation/{name}'))


def assess(folder,phase):
    small = phase=='preflight'; cap=1205 if small else 62758; epochs=2 if small else 120
    cpu=HERE/'deployed_cpu_receipt.json';spec=ROOT/'research/pass_frame_registry/training_plan.json'
    check(sha(cpu)=='d94d6e880d85165e7f0dccf18ef35496a8bc1a46a3b8ea5c53059cb16dca7d62' and sha(spec)==read(cpu)['training_plan_sha256'],'Frozen CPU source/plan mismatch')
    baseline={k['job']:k['evaluation'] for k in read(cpu)['jobs']}; acceptance=folder/(phase+'_acceptance.json'); accepted=read(acceptance)
    check([k['name'] for k in accepted]==list(MODELS),'Wrong accepted pair')
    truth,raw_hashes=read_truth(json.loads(checked_bytes(SNAPSHOT,SNAPSHOT_HASH)));errors={};receipts={}
    for row in accepted:
        name=row['name'];d=folder/name;r=read(d/'final_evaluation.json');p=d/'final_predictions.parquet';ref=baseline[name]
        check(sha(d/'final_evaluation.json')==row['report_sha256'] and sha(p)==r['prediction_sha256'] and row['parameter_count']==5006220
              and row['raw_sha256']==r['raw_target_sha256'] and row['split']==r['run_split_sha256']==(ref['run_split_sha256'] if small else SPLIT)
              and r['training_commit']==COMMIT and r['training_source_sha256']==ref['training_source_sha256'] and r['scorer_sha256']==ref['scorer_sha256']
              and (r['model'],r['controls'],r['selection'],r['model_kind'],r['seed'],r['epoch'],r['batch_size'],r['preflight'],r['training_backend'],r['evaluation_backend'])==
                  ('discovery_pass_frame',{'frame':name.rsplit('_',1)[1]},'fixed_final_pass','ema',0,epochs,64,small,'cuda','cpu')
              and r['normalization_contract_sha256']==ref['normalization_contract_sha256'] and r['cache_sha256']==ref['cache_sha256']
              and row['rows']==r['raw_target_rows']==cap and r['validation_plays']==(32 if small else 1559),'Mismatched training, selection, population or source')
        t=pd.read_parquet(p)
        if small and name==MODELS[0]:
            selected=t[KEYS[:2]].drop_duplicates().astype('int64');check(len(selected)==32,'Preflight request scope')
            truth=truth.merge(selected,on=KEYS[:2],validate='many_to_one').sort_values(KEYS,ignore_index=True)
        check(len(truth)==cap and row['raw_sha256']=={f'output_2023_w{w}.csv':raw_hashes[f'data/raw/train/output_2023_w{w}.csv'] for w in truth.week.unique()},'Raw weekly checksums differ')
        _,delta,_=align_predictions(truth,t,name);errors[name]=squared_errors(delta)
        check(abs(pooled_rmse(errors[name])-r['replay_rmse_yards'])<1e-12 and r['replay_rmse_yards']==row['score'],'Raw replay disagreement')
        receipts[name]=dict(evaluation_sha256=row['report_sha256'],prediction_sha256=r['prediction_sha256'],checkpoint_sha256=r['checkpoint_sha256'])
    check(sha(HUBER)==HUBER_SHA,'Changed champion reference');base=pd.read_parquet(HUBER)
    if small: base=base.assign(**{k:base[k].astype('int64') for k in KEYS}).merge(truth[KEYS],on=KEYS,validate='one_to_one')
    _,resid,_=align_predictions(truth,base,'champion_huber');errors['champion_huber']=squared_errors(resid)
    masks={'all':np.ones(len(truth),bool)} if small else dict(all=np.ones(len(truth),bool),week17=truth.week.eq(17),week18=truth.week.eq(18),
             receivers=truth.player_role.eq('Targeted Receiver'),late_defenders=truth.player_role.eq('Defensive Coverage') & truth.frame_id.gt(10))
    slices={};parts=[]
    for scope,m in masks.items():
        g=pd.DataFrame(dict(game_id=truth.game_id[m],rows=1,**{n:v[m] for n,v in errors.items()})).groupby('game_id').sum();pairs={}
        if not small:
            for a,b in [(MODELS[0],MODELS[1]),(MODELS[0],'champion_huber'),(MODELS[1],'champion_huber')]:
                pairs[a+'_vs_'+b]=dict(**paired_game_bootstrap(errors[a][m],errors[b][m],truth.game_id[m],2000,0),games_won=int((g[a]<g[b]).sum()))
        slices[scope]=dict(rows=int(m.sum()),rmse={n:pooled_rmse(v[m]) for n,v in errors.items()},paired=pairs);parts.append(g.reset_index().assign(scope=scope))
    pd.concat(parts).to_csv(folder/'games.csv',index=False,float_format='%.17g');write(folder/'result.json',dict(stage=phase,execution_only=small,epoch=epochs,seed=0,batch_size=64,training_commit=COMMIT,
       acceptance_sha256=sha(acceptance),champion_reference_sha256=HUBER_SHA,forecast_receipts=receipts,scores=slices,games_sha256=sha(folder/'games.csv'),script_sha256=sha(Path(__file__))))


def publish(phase):
    dest=OUT/phase;check(not dest.exists(),'Existing result, refusing to replace')
    with TemporaryDirectory(dir=OUT) as tmp:
        d=Path(tmp)/'published';d.mkdir();collect(d,phase);assess(d,phase);d.rename(dest)
    return read(dest/'result.json')


def watch():
    def beat(stage,**extra):
        tmp=OUT/'status.new';write(tmp,dict(stage=stage,utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),**extra));tmp.replace(OUT/'status.json')
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);check(not (OUT/'full').exists(),'Already complete')
        pin=sha(Path(__file__));check(read(OUT/'preflight/result.json')['script_sha256']==pin,'Preflight bound to a different verifier');failures=0
        try:
            while True:
                check(sha(Path(__file__))==pin,'Comparison source changed')
                try: state=json.loads(fetch('status.json'))
                except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as e:
                    failures+=1;beat('remote_read_unavailable',consecutive_failures=failures,error=type(e).__name__);time.sleep(60);continue
                failures=0; stage=state['stage'];check(stage!='failed',f'Remote controller failed: {state}')
                if stage=='complete':
                    check(state['fixed_pass']==120 and state['jobs']==list(MODELS),'Unexpected final status');beat('checking_final_coordinates');r=publish('full');p=r['scores']['all']['paired'][MODELS[0]+'_vs_'+MODELS[1]]
                    check(abs(p['improvement_yards']-state['field_minus_pass_rmse_yards'])<1e-12,'Remote aggregate disagrees');beat('complete',result_sha256=sha(OUT/'full/result.json'));return
                beat('waiting_for_full_pair',remote_stage=stage);time.sleep(60)
        except Exception as e: beat('failed',error=repr(e));raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=('preflight','watch','replay'));parser.add_argument('--folder',type=Path);args=parser.parse_args();OUT.mkdir(exist_ok=True)
    if args.action=='preflight': print(publish('preflight')['scores']['all'])
    elif args.action=='watch': watch()
    else: assess(args.folder,'full')
