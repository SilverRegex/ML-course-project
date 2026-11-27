"""Verify the mixed-origin MSE and Huber fits used the same data and updates."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from compare import ROOT, SOURCE_PRED, digest, load_truth, align_predictions, squared_errors, pooled_rmse, paired_game_bootstrap


def compare(root, source, output):
    if output.exists() or digest(source)!=SOURCE_PRED:
        raise ValueError('Use a fresh output and the verified pass-120 Huber baseline')
    truth, provenance=load_truth(ROOT/'data/cache/leading_reference/data.pkl')
    names={'mse':'mixed','huber':'matched_huber'}
    rec={}; errors={}; paths={'source':source}
    for objective,directory in names.items():
        d=root/directory
        r=json.loads((d/'result.json').read_bytes())
        if (r.get('loss','mse')!=objective or r['arm']!='mixed' or r['optimizer_updates']!=588
                or digest(d/'model.pt')!=r['model_sha256'] or digest(d/'predictions.parquet')!=r['prediction_sha256']):
            raise ValueError('Wrong fit or corrupted artifact: '+objective)
        rec[objective]=r;paths[objective]=d/'predictions.parquet'
    m,h=rec['mse'],rec['huber']
    if h['protocol']!='db9d8cc' or m['protocol']!='e3b30e8' or h['script_sha256']!=digest(HERE.parent/'run.py'):
        raise ValueError('Unrecognized loss protocol')
    if any(h[k]!=m[k] for k in ('source_sha256','changed_tensors','trainable_parameters','total_parameters','raw_sha256','validation_rows','games')):
        raise ValueError('Unmatched fit or evaluation conditions')
    matched_keys=('pass_number','order_sha256','actual_shift_sha256','candidate_shift_sha256','candidate_positives','target_rows','field_axes_rounded_sha256')
    if len(h['training'])!=3 or any(any(a[k]!=b[k] for k in matched_keys) for a,b in zip(h['training'],m['training'],strict=True)):
        raise ValueError('Different examples, ordering or geometric draws')
    for k,path in paths.items():
        _,res,_=align_predictions(truth,pd.read_parquet(path),k);errors[k]=squared_errors(res)
        if k in rec and abs(pooled_rmse(errors[k])-rec[k]['rmse_yards'])>1e-12:raise ValueError('Cannot reproduce '+k)
    if len(truth)!=62758 or truth.game_id.nunique()!=32:raise ValueError('Expected full development universe')
    mask=truth.player_role.eq('Defensive Coverage');late=truth.frame_id.gt(10)
    sub={'all':np.ones(len(truth),bool),'late_defender':mask & late,'receiver':~mask,'week17':truth.week.eq(17),'week18':truth.week.eq(18)}
    scores={k:{n:pooled_rmse(v[idx]) for n,idx in sub.items()} for k,v in errors.items()}
    pairs={}
    for a,b in [('mse','huber'),('mse','source'),('huber','source')]:
        diff=pd.Series(errors[b]-errors[a]).groupby(truth.game_id).sum()
        pairs[f'{a}_vs_{b}']={**paired_game_bootstrap(errors[a],errors[b],truth.game_id,resamples=2000,seed=0),'games_won':int((diff>0).sum()),'games_tied':int((diff==0).sum())}
    report={'protocol_commit':'db9d8cc','same_training_rows_and_geometry':True,'same_optimizer_updates':588,'scores':scores,'paired':pairs,'predictions_sha256':{k:digest(p) for k,p in paths.items()},'raw_week_files':provenance['raw_target_files']}
    with output.open('x') as f:json.dump(report,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--report',type=Path,required=True);a=p.parse_args();compare(a.root,a.source,a.report)
