"""Cross-check source-derived training batches against independent one-play raw release inference."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import torch


def long_encode(native,play,norm):
    from nfl_route_history import FEATURES,landmark_histories
    data=native(play,norm);receiver,=np.flatnonzero(play.roles=='Targeted Receiver')
    center=[norm['feature_mean'][name] for name in FEATURES];scale=[norm['feature_std'][name] for name in FEATURES]
    data['dynamic'][0,...,4:8]=torch.from_numpy(landmark_histories(play.motion[...,:2],play.ball,receiver,center,scale)[...,:4]);return data


@torch.inference_mode()
def verify(state,ctx):
    dataset=state['val_data'];train=state['train_data'];trainer=ctx.trainer
    from nfl_leading_dataset import LeadingPlayDataset
    native=LeadingPlayDataset(train.reference,train.configuration,train.frame,train.data,train=True,seed=train.seed)
    native.epoch=train.epoch;changed=0;shifted=0
    for index in range(32):
        first=native[index];second=train[index];assert first.keys()==second.keys() and all(torch.equal(first[k],second[k]) for k in first if k!='dynamic')
        assert torch.equal(first['dynamic'][...,:4],second['dynamic'][...,:4]) and torch.equal(first['dynamic'][...,8:],second['dynamic'][...,8:])
        changed+=int(not torch.equal(first['dynamic'][...,4:8],second['dynamic'][...,4:8]));shifted+=int(second['forecast_shift']!=0)
    assert changed and shifted
    root=Path(__file__).resolve().parents[3];sys.path.insert(0,str(root))
    from research.role_corridor_serving import predictor as serving
    ck=torch.load(ctx.output/'final.pt',weights_only=False,map_location='cpu');norm=ck['conditions']['normalization']
    model=trainer.make_model(ck['model'],ck['hidden_dim'],**ck['controls']).eval();model.load_state_dict(ck['state_dict'],strict=True)
    frame=trainer.evaluate(state['ema'].module,state['val_loader'],dataset,state['device'])[1].astype({key:'int64' for key in serving.KEYS});errors=[]
    for week,group in frame.groupby('week'):
        raw=pd.read_csv(root/f'data/raw/train/input_2023_w{int(week):02d}.csv',usecols=serving.HISTORY).merge(group[serving.KEYS[:2]].drop_duplicates())
        history=raw.groupby(serving.KEYS[:2]);mean=np.array([norm['target_mean'][k] for k in ('dx','dy')]);std=np.array([norm['target_std'][k] for k in ('dx','dy')])
        for key,requests in group.groupby(serving.KEYS[:2]):
            play=serving.parse_play(requests[serving.KEYS],history.get_group(key));data=long_encode(serving.encode,play,norm)
            pred=model(data)['mean'][0,:play.targets,:play.horizon].numpy().astype(float)
            xy=(play.release[:play.targets,None]+(-1 if play.left else 1)*(pred*std+mean)).reshape(-1,2)[play.take]
            errors.append(xy-requests[['pred_x','pred_y']].to_numpy())
    error=np.concatenate(errors);assert error.shape==(1205,2) and np.abs(error).max()<.0002 and np.isfinite(error).all()
    report=dict(raw_rows=len(error),max_coordinate_difference=float(np.abs(error).max()),changed_channels_examples=changed,shifted_examples=shifted)
    (ctx.output/'admission.json').write_text(json.dumps(report,indent=2)+'\n');print(report,flush=True)
