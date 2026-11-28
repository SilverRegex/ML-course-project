"""Single-play synchronized-time Gaussians with the frozen role/corridor/energy forecast."""
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import polars as pl
import torch

ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from nfl_route_clock import RouteClockModel
from research.role_energy_serving.predictor import RoleEnergyPredictor, serving
from research.route_clock_serving.fetch import COMMIT, HERE, SEEDS, check, sha


def time_landmarks(positions,ball,receiver,center,scale):
    observed=positions[:,-39:].astype(np.float64);players,length=observed.shape[:2];slots=min(20,length)
    times=np.linspace(0,length-1,slots);lower=np.floor(times).astype(int);fraction=(times-lower)[:,None]
    sampled=observed[:,lower]+fraction*(observed[:,np.minimum(length-1,lower+1)]-observed[:,lower])
    offsets=np.concatenate((ball-sampled,sampled[receiver]-sampled),axis=-1)
    result=np.zeros((22,20,4),dtype=np.float32);result[:players,-slots:]=(offsets-center)/scale
    return result


class ReleasePredictor:
    def __init__(self):
        self.role=RoleEnergyPredictor();self.norm=self.role.corridor.norm;self.models=[]
        self.center,self.scale=[np.array([self.norm[key][name] for name in serving.DYNAMIC[4:8]]) for key in ('feature_mean','feature_std')]
        self.training_sources=[];self.training_states=[]
        for seed,token in enumerate(SEEDS):
            archive=serving.load_pinned(HERE/f'seed{seed}.pt',token);conditions=archive['conditions'];sources=conditions['training_identity']['source_sha256']
            check((archive['model'],archive['controls'],archive['model_kind'],archive['selection'],archive['epoch'],conditions['arguments']['seed'],
                   conditions['git_commit'],conditions['training_plays'],conditions['validation_plays'],conditions['parameter_count'])==
                  ('discovery_route_clock',{'clock':'time'},'ema','fixed_final_pass',120,seed,COMMIT,12544,1559,5005452),'Wrong checkpoint identity')
            check(conditions['normalization']==self.norm and self.norm['contract_sha256']==serving.NORM_SHA,'Wrong normalization')
            for name in ('src/nfl_champion.py','src/nfl_route_clock.py','src/nfl_route_history.py','src/nfl_leading_dataset.py'):
                check(sha(ROOT/name)==sources[name],'Changed campaign source: '+name)
            with torch.random.fork_rng(devices=[]):model=RouteClockModel(clock='time',hidden_dim=archive['hidden_dim']).cpu().eval().requires_grad_(False)
            model.load_state_dict(archive['state_dict'],strict=True);self.models.append(model);self.training_sources.append(sources);self.training_states.append(archive['source_training_state_sha256'])

    def landmarks(self,play):
        receiver,=np.flatnonzero(play.roles=='Targeted Receiver');return time_landmarks(play.motion[...,:2],play.ball,receiver,self.center,self.scale)

    @torch.inference_mode()
    def members(self,requests,observations):
        play=serving.parse_play(requests,observations);inputs=serving.encode(play,self.norm);routes=torch.from_numpy(self.landmarks(play))[None]
        inputs['route_landmarks']=torch.cat((routes,torch.zeros_like(routes)),-1);values=[];sign=-1 if play.left else 1
        for model in self.models:
            mean=model(inputs)['mean'][0,:play.targets,:play.horizon].double().numpy()
            physical=play.release[:play.targets,None]+sign*(mean*self.role.corridor.std+self.role.corridor.mean);values.append(physical.reshape(-1,2)[play.take])
        return *values,self.role.predict(requests,observations).to_numpy()

    def predict(self,requests,observations):
        first,second,role=self.members(requests,observations);points=((first+second)*.5+role)*.5
        check(points.shape==(len(requests),2) and np.isfinite(points).all(),'Invalid ordered prediction');frame=pd.DataFrame(points,columns=['x','y'])
        return pl.from_pandas(frame) if isinstance(requests,pl.DataFrame) else frame


@lru_cache(maxsize=1)
def predictor():return ReleasePredictor()


def predict(test,test_input):return predictor().predict(test,test_input)
