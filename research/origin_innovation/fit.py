"""Fit rotation-consistent corrections to direct forecasts; never fit on the development weeks."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src'),str(ROOT/'research/role_priority')]
from analyze_leading import KEYS,paired_game_bootstrap,pooled_rmse,squared_errors
from fold_shared_readout import sha
from evaluate_discovery_final import read_raw


def data(directory,name,rows):
    a=directory/(name+'_features.parquet');b=directory/(name+'_labels.parquet');f=pd.read_parquet(a).sort_values(KEYS).reset_index(drop=True);l=pd.read_parquet(b).sort_values(KEYS).reset_index(drop=True)
    if len(f)!=rows or f.duplicated(KEYS).any() or not f[KEYS].equals(l[KEYS]) or any(k in f for k in ('x','y','target','target_mask')):raise ValueError('Feature/label universe mismatch')
    if f.eligible.dtype!=bool or not f.eligible.any() or set(f.player_role)!= {'Defensive Coverage','Targeted Receiver'}:raise ValueError('Unexpected role or eligibility')
    def vec(root):return f[[root+'_x',root+'_y']].to_numpy('float64')
    t=f.frame_id.to_numpy()[:,None]*.1
    base=vec('pred'); early=vec('earlier'); i2,i4=vec('innov_2'),vec('innov_4');x=np.stack([early-base,i4*(t/.4),(i4-i2)*(t/.2)],axis=-1)
    y=l[['x','y']].to_numpy('float64');eligible=f.eligible.to_numpy()
    if not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isfinite(base).all() or x[~eligible].any():raise ValueError('Nonfinite forecast inputs, or invalid fallback')
    return f,base,x,y,eligible,{'features_sha256':sha(a),'labels_sha256':sha(b)}


def fit(x,res):
    design=x.reshape(-1,x.shape[-1]); normal=design.T@design
    return np.linalg.solve(normal+.01*np.diag(np.maximum(normal.diagonal(),1e-12)),design.T@res.reshape(-1))


def apply_update(base, x, c):
    return base + x[:, :, :len(c)] @ c


def run(a):
    if a.output.exists() or not (a.extraction/'manifest.json').is_file():raise ValueError('Complete extraction and fresh result directory required')
    manifest=json.loads((a.extraction/'manifest.json').read_bytes())
    if (manifest['protocol_sha256']!=sha(Path(__file__).with_name('protocol.md'))
            or manifest['checkpoint_sha256']!='940b9bc75f61819462a847648acb86b6cf967d907684b1cc17dc2b50a82ebd2c'
            or manifest['shift']!=4 or manifest['epoch']!=120):raise ValueError('Extraction protocol or champion reference changed')
    def verify_artifacts(name, hashes):
        if any(manifest['artifacts'][f'{name}_{suffix}.parquet']!=hashes[suffix+'_sha256'] for suffix in ('features','labels')):
            raise ValueError('An extracted table differs from its published manifest')
    ft,base,x,y,eligible,th=data(a.extraction,'train',498849)
    verify_artifacts('train',th)
    if set(ft.week)!=set(range(1,17)) or ft.game_id.nunique()!=240:raise ValueError('Invalid training split')
    train_games=set(ft.game_id);nt=int(eligible.sum());coef={n:fit(x[eligible,:,:k],(y-base)[eligible]) for n,k in [('earlier_only',1),('observed_prefix_update',3)]}
    f,base,x,y,eligible,dh=data(a.extraction,'dev',62758)
    verify_artifacts('dev',dh)
    if train_games & set(f.game_id) or set(f.week)!={17,18} or f.game_id.nunique()!=32:raise ValueError('Invalid development split')
    validation=f[['game_id','play_id','week']].drop_duplicates();m=json.loads((ROOT/'data/cache/leading_reference/manifest.json').read_bytes());raw,hashes=read_raw(ROOT/'data/raw/train',validation,m['dataset_files'],False)
    if not raw[KEYS].equals(f[KEYS]) or not np.array_equal(raw[['x','y']],y):raise ValueError('Development truth differs from original weekly CSVs')
    p={'direct':base,'raw_earlier':base+x[:,:,0],**{k:apply_update(base,x,c) for k,c in coef.items()}};e={k:squared_errors(v-y) for k,v in p.items()}
    if abs(pooled_rmse(e['direct'])-.47903334227097266)>2e-6:raise ValueError('Direct champion does not reproduce fixed score')
    slices={'all':np.ones(len(f),bool),'eligible':eligible,'week17':f.week.eq(17),'week18':f.week.eq(18),'defender_late':f.player_role.eq('Defensive Coverage')&f.frame_id.gt(10),'receiver':f.player_role.eq('Targeted Receiver')}
    scores={k:{n:pooled_rmse(err[sel]) for n,sel in slices.items()} for k,err in e.items()}
    comps={(k+'_vs_'+b):paired_game_bootstrap(e[k],e[b],f.game_id,resamples=2000,seed=0) for k,b in [('earlier_only','direct'),('observed_prefix_update','direct'),('observed_prefix_update','earlier_only')]}
    table=f[KEYS+['week','eligible','player_role']].copy();table[['x','y']]=y
    for k,v in p.items():table[[k+'_x',k+'_y']]=v
    a.output.mkdir(parents=True);dest=a.output/'predictions.parquet';table.to_parquet(dest,index=False)
    result=dict(protocol='a1530d1',fit_code_sha256=sha(Path(__file__)),extraction_manifest_sha256=sha(a.extraction/'manifest.json'),raw_truth_sha256=hashes,inputs={'train':th,'dev':dh},eligible_train=nt,eligible_dev=int(eligible.sum()),train_rows=len(ft),dev_rows=len(f),scores=scores,paired=comps,coefficients={k:v.tolist() for k,v in coef.items()},prediction_sha256=sha(dest),promotion=(scores['direct']['all']-scores['observed_prefix_update']['all']>=.005 and scores['observed_prefix_update']['all']<scores['earlier_only']['all']))
    (a.output/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(scores),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--extraction',type=Path,required=True);p.add_argument('--output',type=Path,required=True);run(p.parse_args())
