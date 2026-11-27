"""Independently rescore both fixed fits, and reject mismatched training receipts."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
from analyze_leading import load_truth, align_predictions, squared_errors, pooled_rmse, paired_game_bootstrap
from evaluate_discovery_final import file_hash as digest

SOURCE_PRED='77b1aaec7ef4a8a741517faaf5acd4093fa3b0b7b38f5a4de244953bf6941bae'


def main(args):
    truth,provenance=load_truth(ROOT/'data/cache/leading_reference/data.pkl')
    if len(truth)!=62758 or truth.game_id.nunique()!=32 or set(truth.week)!={17,18}:
        raise ValueError('Unexpected development split')
    paths={'champion':ROOT/'runtime/discovery_slices/champion_temporal_huber/evaluation/final_predictions.parquet'}
    hashes={'champion':SOURCE_PRED};records={}
    for arm in ('real','virtual'):
        d=args.root/arm;rec=json.loads((d/'result.json').read_bytes());records[arm]=rec
        if rec['arm']!=arm or rec['updates']!=588 or digest(d/'model.pt')!=rec['model_sha256']:
            raise ValueError('Unknown or incomplete fit')
        for path,expected in rec['dependencies'].items():
            if digest(ROOT/path)!=expected:raise ValueError('Training source changed: '+path)
        paths[arm]=d/'predictions.parquet';hashes[arm]=rec['prediction_sha256']
    r,v=records.values()
    for k in ('source_sha256','eligible','changes','normalization_sha256','original_target_hashes','cache_sha256','dependencies'):
        if r[k]!=v[k]:raise ValueError('Unmatched '+k)
    if len(r['training'])!=3 or [e['epoch'] for e in r['training']]!=[121,122,123]: raise ValueError('Wrong pass count')
    for a,b in zip(r['training'],v['training'],strict=True):
        for k in ('epoch','main_order','main_geometry_and_shift','main_rows','extra_design'):
            if a[k]!=b[k]:raise ValueError('Unmatched exposures: '+k)
    errors={};scores={}
    masks={'all':np.ones(len(truth),dtype=bool),'late_defender':truth.player_role.eq('Defensive Coverage')&truth.frame_id.gt(10),
           'receiver':truth.player_role.eq('Targeted Receiver'),'week17':truth.week.eq(17),'week18':truth.week.eq(18)}
    for k,path in paths.items():
        if digest(path)!=hashes[k]:raise ValueError('Saved forecast hash mismatch')
        _,resid,_=align_predictions(truth,pd.read_parquet(path),k);errors[k]=squared_errors(resid)
        scores[k]={n:pooled_rmse(errors[k][m]) for n,m in masks.items()}
        if k in records and abs(scores[k]['all']-records[k]['rmse'])>1e-12:raise ValueError('Raw replay differs')
    pairs={}
    for a,b in [('virtual','real'),('real','champion'),('virtual','champion')]:
        game_delta=pd.Series(errors[b]-errors[a]).groupby(truth.game_id).sum()
        pairs[a+'_vs_'+b]={**paired_game_bootstrap(errors[a],errors[b],truth.game_id,2000,0),'games_improved':int((game_delta>0).sum())}
    report=dict(rows=len(truth),games=truth.game_id.nunique(),scores=scores,pairs=pairs,forecasts=hashes,
                training_receipts={k:digest(args.root/k/'result.json') for k in records},raw_targets=provenance['raw_target_files'])
    with args.output.open('x') as f:json.dump(report,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({'scores':scores,'paired':pairs},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);main(p.parse_args())
