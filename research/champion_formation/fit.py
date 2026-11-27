"""Fit the ordinary control and the extended head on original training rows only."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor

from extract import HERE,ROOT,RUN,FROZEN,ORIGINAL,original,pinned,sha,write_json
from serving import KEY


def frame_inputs(split, table, columns, info):
    path=RUN/f'{split}.npz';pinned(path,info['splits'][split]['features_sha256'])
    with np.load(path) as data:
        rows=data['features']; cut=int(data['cut']);keys=data['keys']; base=data['base'];sign=data['sign']
    mask=keys[:,4].astype(bool);index=pd.MultiIndex.from_arrays(keys[mask,:3].T,names=KEY[:3]);idx=table.index.get_indexer(index)
    if min(idx)<0 or len(index.unique())!=len(table) or cut!=31 or len(columns)!=22:raise ValueError('Unmatched formation cohort or unexpected feature width')
    formed=table[columns].to_numpy(np.float32)[idx]; ordinary=rows[:,:cut]
    return {'ordinary':ordinary,'formation':np.column_stack((ordinary,formed))},keys,base,sign,mask


def fit():
    start=time.monotonic(); prior=original(); report=json.loads((ORIGINAL/'result.json').read_bytes())
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or os.environ.get('OMP_NUM_THREADS')!='1' or sklearn.__version__!=report['sklearn'] or prior.CONFIG!=report['config']:
        raise ValueError('Unexpected fitting environment')
    info=json.loads((HERE/'extraction.json').read_bytes()); form=json.loads((HERE/'formation_inputs.json').read_bytes())
    if info['protocol_sha256']!=FROZEN or form['protocol_sha256']!=FROZEN:raise ValueError('Feature freeze mismatch')
    pinned(RUN/'formation.parquet',form['formation_sha256']); pinned(RUN/'training_targets.npy',info['training_targets_sha256'])
    columns=form['columns'];table=pd.read_parquet(RUN/'formation.parquet').set_index(KEY[:3],verify_integrity=True)
    train,tk,tp,ts,tm=frame_inputs('training',table[table.week<=16],columns,info)
    dev,dk,dp,ds,dm=frame_inputs('validation',table[table.week>=17],columns,info)
    if set(tk[:,0])&set(dk[:,0]):raise ValueError('Training and development games overlap')
    t=tk[tm,3]*.1; y=(np.load(RUN/'training_targets.npy')-tp)[tm]*ts[tm,None]/t[:,None];w=t**2
    arms=['ordinary','formation']
    def train_one(task):
        arm,axis=task
        model=HistGradientBoostingRegressor(**prior.CONFIG).fit(train[arm],y[:,axis],sample_weight=w)
        if model.n_iter_!=80:raise ValueError('Iteration count differs')
        print(f'Finished {arm} axis {axis}',flush=True)
        return task,model
    with ThreadPoolExecutor(max_workers=4) as pool:
        models=dict(pool.map(train_one,[(arm,axis) for arm in arms for axis in (0,1)]))
    pred=pd.DataFrame(dk[:,:4],columns=KEY);pred['defender']=dm;pred[['champion_x','champion_y']]=dp
    for arm in arms:
        path=dp.copy();z=np.column_stack([models[arm,j].predict(dev[arm]) for j in range(2)])
        path[dm]+=z*ds[dm,None]*(dk[dm,3,None]*.1);pred[[arm+'_x',arm+'_y']]=path
    pred.sort_values(KEY).to_parquet(RUN/'forecasts.parquet',index=False)
    joblib.dump(dict(models=[models['formation',j] for j in range(2)],formation_columns=columns,features=53,
                estimator=prior.CONFIG,champion_sha256=prior.CK,protocol_sha256=FROZEN,sklearn=sklearn.__version__),RUN/'formation_head.joblib',compress=3)
    write_json(HERE/'fit_receipt.json',dict(protocol_sha256=FROZEN,fit_source_sha256=sha(HERE/'fit.py'),parent_source_sha256=sha(ORIGINAL/'screen.py'),
        feature_checksums={k:sha(HERE/k) for k in ('extraction.json','formation_inputs.json')},fit_rows=len(y),feature_counts={k:v.shape[1] for k,v in train.items()},
        estimators=prior.CONFIG,sklearn=sklearn.__version__,head_sha256=sha(RUN/'formation_head.joblib'),forecasts_sha256=sha(RUN/'forecasts.parquet'),seconds=time.monotonic()-start))
    print('Froze full predictions and deployable head before scoring.',flush=True)


if __name__=='__main__':fit()
