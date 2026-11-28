"""Real raw-observation parity and fixed-final state checks for admission."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from common import ROOT,KEYS,load_view,raw_week,require,read,put,sha
from train import make_model,play_predict,landmarks,selected
from nfl_leading_dataset import LeadingPlayDataset
from nfl_training_state import load_training_state
from research.role_corridor_serving import predictor as serving


@torch.inference_mode()
def accept(directory):
    torch.set_num_threads(2)
    checkpoint=torch.load(directory/'final.pt',weights_only=True,map_location='cpu')
    id_=read(directory/'identity.json');fit=read(directory/'fit.json')
    require(id_['smoke'] and id_['epochs']==2 and fit['updates']==fit['ema_updates']==4,'Not a four-update smoke')
    manifest,fitrows,held,data,contract,ref,cfg=load_view(id_['fold'],True)
    require(set(fitrows.game_id).isdisjoint(held.game_id),'Held game entered fit')
    require(checkpoint['normalization']==contract,'Wrong export normalization')
    dataset=LeadingPlayDataset(ref,cfg,held,data,train=False,include_route_history=id_['model']=='long')
    model=make_model(id_['model']).eval();model.load_state_dict(checkpoint['state_dict'],strict=True)
    state=load_training_state(directory/'state/latest.json',id_)
    require(all(torch.equal(v,state['ema']['state'][k]) for k,v in model.state_dict().items()),'Export differs from final EMA')
    loc,scale=(np.array([contract[k][v] for v in ('dx','dy')]) for k in ('target_mean','target_std'))
    lookup={str(k):i for i,k in enumerate(held.game_play_id)};worst=0.;worstxy=0.;rows=0
    for week,roster in held.groupby('week'):
        raw=raw_week('input',week,roster,manifest)
        for (game,play),obs in raw.groupby(KEYS[:2]):
            meta=obs.loc[obs.player_to_predict].drop_duplicates('nfl_id').sort_values('nfl_id');h=int(meta.num_frames_output.iloc[0])
            req=pd.DataFrame(dict(game_id=game,play_id=play,nfl_id=np.repeat(meta.nfl_id,h),frame_id=np.tile(np.arange(1,h+1),len(meta))))
            parsed=serving.parse_play(req,obs);encoded=serving.encode(parsed,contract)
            if id_['model']=='long':encoded['route_landmarks']=landmarks(parsed,contract)
            index=lookup[f'{game}_{play}'];sample=dataset[index]
            cached={k:v[None] for k,v in sample.items()};a,b=selected(encoded,id_['model']),selected(cached,id_['model'])
            for k in a:
                if a[k].dtype==torch.bool:require(torch.equal(a[k],b[k]),f'Raw/cache mask mismatch {k}')
                else:worst=max(worst,float((a[k]-b[k]).abs().max()))
            direct=play_predict(model,contract,id_['model'],req,obs)
            means=model(b)['mean'][0,:parsed.targets,:h].double().numpy()
            expected=parsed.release[:parsed.targets,None]+(-1 if parsed.left else 1)*(means*scale+loc)
            worstxy=max(worstxy,float(np.abs(direct-expected.reshape(-1,2)[parsed.take]).max()));rows+=len(req)
    require(worst<2e-5 and worstxy<2e-4,'Real raw/cache input or output mismatch')
    put(directory/'gate_acceptance.json',dict(passed=True,model=id_['model'],rows=rows,held_plays=len(held),
        max_input_delta=worst,max_coordinate_delta=worstxy,final_sha256=sha(directory/'final.pt'),updates=4))
    print(read(directory/'gate_acceptance.json'),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('directory',type=Path);args=ap.parse_args();accept(args.directory)
