"""Audit the paired CPU fits against frozen unadapted predictions and both raw weeks."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts')]
from analyze_leading import KEYS, load_truth, align_predictions, squared_errors, pooled_rmse, paired_game_bootstrap

SOURCE_PRED = '77b1aaec7ef4a8a741517faaf5acd4093fa3b0b7b38f5a4de244953bf6941bae'


def digest(path):
    with path.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


def compare(a):
    if digest(a.source) != SOURCE_PRED or a.report.exists():raise ValueError('Require pinned source predictions and a fresh report')
    truth,provenance = load_truth(ROOT/'data/cache/leading_reference/data.pkl')
    if len(truth)!=62758 or truth.game_id.nunique()!=32:raise ValueError('Incomplete development universe')
    records={};errors={}
    for name in ('source','mixed','true'):
        if name=='source': path=a.source
        else:
            d=a.root/name; path=d/'predictions.parquet';r=json.loads((d/'result.json').read_bytes());records[name]=r
            if (r['arm']!=name or r['prediction_sha256']!=digest(path) or r['model_sha256']!=digest(d/'model.pt')
                    or r['optimizer_updates']!=588 or r['script_sha256'] not in (digest(Path(__file__).with_name('run.py')),'9293faa8faf9c953775f5f95859298425b56f27d82caa356d392332ce588f807') or r.get('loss','mse')!='mse'):raise ValueError('Training receipt mismatch: '+name)
        _,res,_=align_predictions(truth,pd.read_parquet(path),name);errors[name]=squared_errors(res)
        if name in records and abs(pooled_rmse(errors[name])-records[name]['rmse_yards'])>1e-12:raise ValueError('Saved score mismatch')
    t,m=records['true'],records['mixed']
    if t['total_parameters']!=m['total_parameters'] or t['trainable_parameters']!=m['trainable_parameters'] or t['changed_tensors']!=m['changed_tensors']:
        raise ValueError('Mismatch in candidate/control optimization scope')
    if len(t['training'])!=3 or len(m['training'])!=3:raise ValueError('Incomplete passes')
    for p,q in zip(t['training'],m['training'],strict=True):
        shared=['pass_number','order_sha256','candidate_shift_sha256','candidate_positives']
        if (any(p[k]!=q[k] for k in shared) or p['target_rows']!=498849 or q['target_rows']<=p['target_rows']
                or p['actual_shift_sha256']!=hashlib.sha256(np.zeros(12544,dtype=np.int64).tobytes()).hexdigest()
                or q['actual_shift_sha256']!=q['candidate_shift_sha256']):raise ValueError('Mismatch in paired update order or origin exposure')
    mask=truth.player_role.eq('Defensive Coverage');late=truth.frame_id.gt(10);slices={'all':np.ones(len(truth),bool),'defender':mask,'late_defender':mask&late,'receiver':~mask,'week17':truth.week.eq(17),'week18':truth.week.eq(18)}
    scores={k:{label:pooled_rmse(e[s]) for label,s in slices.items()} for k,e in errors.items()}
    comps={}
    for k,b in [('mixed','source'),('true','source'),('true','mixed')]:
        delta=pd.Series(errors[b]-errors[k]).groupby(truth.game_id).sum()
        comps[k+'_vs_'+b]=dict(**paired_game_bootstrap(errors[k],errors[b],truth.game_id,resamples=2000,seed=0),games_won=int((delta>0).sum()),games_tied=int((delta==0).sum()))
    report=dict(protocol_commit='e3b30e8',source_prediction_sha256=SOURCE_PRED,raw_files=provenance['raw_target_files'],scores=scores,paired_games=comps,
                same_candidate_shift_and_play_order=True,rounded_axis_hashes_match=[p['field_axes_rounded_sha256']==q['field_axes_rounded_sha256'] for p,q in zip(t['training'],m['training'])],
                trainable_parameters=t['trainable_parameters'],total_parameters=t['total_parameters'],training_updates_per_arm=588,wall_seconds={k:v['wall_seconds'] for k,v in records.items()},
                prediction_sha256={k:v['prediction_sha256'] for k,v in records.items()},meets_practical_screen=scores['source']['all']-scores['true']['all']>=.005 and scores['true']['all']<scores['mixed']['all'])
    with a.report.open('x') as f:json.dump(report,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({'scores':scores,'paired':comps,'screen':report['meets_practical_screen']},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--root',type=Path,required=True);p.add_argument('--report',type=Path,required=True);compare(p.parse_args())
