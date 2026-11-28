"""Independent original-class versus standalone raw serving comparisons."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch
from common import HERE,ROOT,RUN,KEYS,read,put,sha,require,raw_week,forecast_view


def load_original():
    frozen=RUN/'source';sys.path[:0]=[str(frozen),str(frozen/'src'),str(frozen/'scripts'),str(frozen/'research/final_ensemble')]
    from research.final_ensemble.heads import ForecastPredictor
    from research.final_ensemble.train import make_model,play_predict,reflected
    decision=read(RUN/'selection/decision/decision.json');models={};heads={};norm=read(RUN/'normalization/fold_0.json')
    for family,weight in zip(decision['family_order'],decision['selected_weights'],strict=True):
        if weight<=0:continue
        models[family]=[]
        for seed in (0,1,2):
            path=RUN/'all18'/f'{family}_seed{seed}'
            if family=='role':heads[seed]=ForecastPredictor(path/'final.pt',path/'heads');continue
            ck=torch.load(path/'final.pt',map_location='cpu',weights_only=True)
            model=make_model(family).eval().requires_grad_(False);model.load_state_dict(ck['state_dict'],strict=True);models[family].append(model)
    def predict(req,obs):
        def original(raw):
            out=np.zeros((len(req),2),float)
            for family,weight in zip(decision['family_order'],decision['selected_weights'],strict=True):
                if weight<=0:continue
                if family=='role':values=[heads[s].predict(req,raw).to_numpy() for s in (0,1,2)]
                else:values=[play_predict(m,norm,family,req,raw) for m in models[family]]
                out+=weight*np.mean(values,axis=0)
            return out
        point=original(obs)
        if decision['reflection_average']:
            flip=original(reflected(obs));flip[:,1]=53.3-flip[:,1];point=(point+flip)*.5
        return point
    return predict


def verify(payload,output,all_plays=False,precreated=False):
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU delivery verification only')
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    if precreated:require(output.is_dir() and not any(output.iterdir()),'Precreated isolated output must be empty')
    else:output.mkdir(parents=True,exist_ok=False)
    before=time.monotonic();source_predict=load_original()
    sys.path.insert(0,str(payload.resolve()))
    import adapter
    delivered=adapter.predictor()
    manifest=read(ROOT/'data/cache/leading_reference/manifest.json');split=read(ROOT/'data/cache/leading_reference/split.json')
    roster=pd.concat([pd.DataFrame(split[k]) for k in ('training','validation')],ignore_index=True).astype({'game_id':'int64','play_id':'int64','week':'int64'})
    # Cover all 272 games, both play directions and the full 18-week population.
    if not all_plays:roster=roster.sort_values(['game_id','play_id']).groupby('game_id',sort=True).head(1).reset_index(drop=True)
    rows=[];max_delta=0.;seen=0
    for week,group in roster.groupby('week'):
        raw=raw_week('input',week,group,manifest)
        for (game,play),obs in raw.groupby(KEYS[:2],sort=False):
            meta=obs.loc[obs.player_to_predict].drop_duplicates('nfl_id').sort_values('nfl_id');h=int(meta.num_frames_output.iloc[0])
            req=pd.DataFrame(dict(game_id=game,play_id=play,nfl_id=np.repeat(meta.nfl_id,h),frame_id=np.tile(np.arange(1,h+1),len(meta))))
            order=np.random.default_rng(int(play)).permutation(len(req));req=req.iloc[order].reset_index(drop=True)
            expected=source_predict(req,obs);actual=delivered.predict(req,obs).to_numpy()
            max_delta=max(max_delta,float(np.abs(actual-expected).max()));require(max_delta<3e-5,'Standalone coordinates differ from original model classes')
            req[['pred_x','pred_y']]=actual;req[['reference_x','reference_y']]=expected;rows.append(req);seen+=1
        print(f'delivery parity week {week}, {seen} plays, max delta {max_delta}',flush=True)
    table=pd.concat(rows,ignore_index=True).sort_values(KEYS,ignore_index=True);table.to_parquet(output/'points.parquet',index=False)
    put(output/'acceptance.json',dict(accepted=True,plays=seen,games=int(table.game_id.nunique()),rows=len(table),all_plays=all_plays,
       maximum_coordinate_delta_yards=max_delta,raw_keys_unique=not table.duplicated(KEYS).any(),
       points_sha256=sha(output/'points.parquet'),manifest_sha256=sha(payload/'manifest.json'),seconds=time.monotonic()-before,
       label_reads=False,scope='Independent raw-observation single-play original-class vs standalone serving; not accuracy evaluation'))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('payload',type=Path);ap.add_argument('output',type=Path);ap.add_argument('--all-plays',action='store_true');a=ap.parse_args()
    require(a.payload.resolve()==(RUN/'delivery/payload').resolve() and a.output.resolve()==(RUN/'delivery/verified').resolve() and not a.all_plays,
            'Use the registered isolated final-delivery fixture')
    os.execv(sys.executable,[sys.executable,'-I','-B',str(HERE/'isolate_delivery.py')])
