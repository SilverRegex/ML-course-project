"""Verify standalone multi-family serving on real short-fit checkpoints before final fits finish."""
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd
import torch
from common import ROOT,RUN,HERE,read,put,sha,raw_week,forecast_view,KEYS,require
from package import pick,jsonbytes,packed
from train import play_predict,make_model
from heads import ForecastPredictor


def main():
    torch.set_num_threads(2)
    output=RUN/'delivery_smoke';output.mkdir(exist_ok=False)
    frozen=RUN/'source';files={}
    header='from collections.abc import Mapping\nfrom copy import deepcopy\nimport torch\nfrom torch import Tensor,nn\nfrom torch.nn import functional as F\n'
    groups=[('src/nfl_champion.py','_Block _ResBlock _SequenceStem _PlayerAttentionLayer _PlayerEncoder _Head ChampionModel'),
      ('src/nfl_champion_context.py','ChampionObservationEncoder:_source_padding'),('src/nfl_exploration_common.py','request_mask'),
      ('src/nfl_role_decomposition.py','RoleDecompositionModel:__init__,forward'),('research/joint_energy_decoder/scene.py','require SceneHead')]
    files['networks.py']=(header+'\n\n'+'\n\n'.join(pick(frozen/p,s) for p,s in groups)).encode()
    geom_header='from dataclasses import dataclass\nimport numpy as np\nimport pandas as pd\nimport polars as pl\nimport torch\nfrom torch.nn import functional as F\nfrom scipy.special import expit\n'
    groups=[('research/flight_corridor/features.py','AN require contact anchor opponent_indices make_features'),
      ('research/role_corridor_serving/predictor.py','KEYS PHYSICAL META HISTORY ROLES DYNAMIC FIELD select_columns positive_ints Play parse_play encode CorridorInputs correct')]
    files['geometry.py']=(geom_header+'\n\n'+'\n\n'.join(pick(frozen/p,s) for p,s in groups)).encode()
    files['adapter.py']=(HERE/'adapter.py').read_bytes();models={}
    for family in ('native','long','role'):
        path=RUN/'gates'/f'cpu_{family}'/'final.pt';checkpoint=torch.load(path,map_location='cpu',weights_only=True)
        norm=checkpoint['normalization'];names={family+'_seed0':checkpoint['state_dict']}
        if family=='role':
            for suffix,name in (('moving','moving'),('energy','player_energy')):
                names[f'role_seed0_{suffix}']=torch.load(RUN/'gates/heads_smoke'/f'{name}.pt',map_location='cpu',weights_only=True)['state_dict']
        else:
            models[family]=make_model(family).eval();models[family].load_state_dict(checkpoint['state_dict'])
        for name,state in names.items():
            arrays={}
            for key,value in state.items():
                b=io.BytesIO();np.save(b,value.numpy(),allow_pickle=False);arrays[key+'.npy']=b.getvalue()
            files[name+'.npz']=packed(arrays,zipfile.ZIP_STORED)
    files['normalization.json']=jsonbytes(norm)
    import hashlib
    manifest=dict(families=['native','long','role'],weights=[.25,.25,.5],seeds=[0],reflection_average=False,
        files={k:hashlib.sha256(v).hexdigest() for k,v in files.items()})
    files['manifest.json']=jsonbytes(manifest)
    for name,value in files.items():(output/name).write_bytes(value)
    sys.path.insert(0,str(output));import adapter
    delivered=adapter.Ensemble();role=ForecastPredictor(RUN/'gates/cpu_role/final.pt',RUN/'gates/heads_smoke')
    id_=read(RUN/'gates/cpu_role/identity.json');metadata,roster=forecast_view(id_);maximum=0.;reflected_maximum=0.;count=0
    with torch.inference_mode():
        for week,group in roster.groupby('week'):
            raw=raw_week('input',week,group,metadata)
            for (game,play),obs in raw.groupby(KEYS[:2]):
                meta=obs.loc[obs.player_to_predict].drop_duplicates('nfl_id').sort_values('nfl_id');h=int(meta.num_frames_output.iloc[0])
                req=pd.DataFrame(dict(game_id=game,play_id=play,nfl_id=np.repeat(meta.nfl_id,h),frame_id=np.tile(np.arange(1,h+1),len(meta))))
                req=req.iloc[::-1].reset_index(drop=True)
                expected=.25*play_predict(models['native'],norm,'native',req,obs)+.25*play_predict(models['long'],norm,'long',req,obs)+.5*role.predict(req,obs).to_numpy()
                actual=delivered.predict(req,obs).to_numpy();maximum=max(maximum,float(np.abs(actual-expected).max()));count+=len(req)
                from train import reflected
                flipped=reflected(obs)
                fp=.25*play_predict(models['native'],norm,'native',req,flipped)+.25*play_predict(models['long'],norm,'long',req,flipped)+.5*role.predict(req,flipped).to_numpy()
                fp[:,1]=53.3-fp[:,1];delivered.manifest['reflection_average']=True
                actual=delivered.predict(req,obs).to_numpy();reflected_maximum=max(reflected_maximum,float(np.abs(actual-(expected+fp)*.5).max()))
                delivered.manifest['reflection_average']=False
    require(maximum<3e-5 and reflected_maximum<3e-5,'Standalone serving differs on real short-trained weights')
    put(output/'acceptance.json',dict(passed=True,rows=count,maximum_coordinate_delta_yards=maximum,request_order='reversed',
          reflected_maximum_coordinate_delta_yards=reflected_maximum,
          adapter_sha256=sha(HERE/'adapter.py'),scope='Real four-update weights and full12/8 head fit; all three standalone families'))
    print(read(output/'acceptance.json'),flush=True)


if __name__=='__main__':main()
