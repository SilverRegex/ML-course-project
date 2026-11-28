"""Standalone final all-week ensemble serving; no training data dependency."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from threading import Lock

import numpy as np
import pandas as pd
import polars as pl
import torch
from networks import ChampionModel,RoleDecompositionModel,SceneHead
import geometry as serving

HERE=Path(__file__).resolve().parent


class Ensemble:
    def __init__(self):
        self.manifest=json.loads((HERE/'manifest.json').read_bytes())
        for name,value in self.manifest['files'].items():
            with (HERE/name).open('rb') as f:
                if hashlib.file_digest(f,'sha256').hexdigest()!=value:raise ValueError('Changed inference file '+name)
        self.norm=json.loads((HERE/'normalization.json').read_bytes());self.models={};self.heads={}
        self.mean,self.std=(np.array([self.norm[k][v] for v in ('dx','dy')]) for k in ('target_mean','target_std'))
        self.loc,self.scale=(np.array([self.norm[k][v] for v in serving.DYNAMIC[4:8]]) for k in ('feature_mean','feature_std'))
        self.lock=Lock()
        def state(name):
            with np.load(HERE/(name+'.npz'),allow_pickle=False) as arrays:
                return {key:torch.from_numpy(arrays[key]) for key in arrays.files}
        def restore(model,name):
            model.load_state_dict(state(name),strict=True);return model.cpu().eval().requires_grad_(False)
        with torch.random.fork_rng(devices=[]):
            for family,weight in zip(self.manifest['families'],self.manifest['weights'],strict=True):
                if weight<=0:continue
                self.models[family]=[]
                for seed in self.manifest['seeds']:
                    name=f'{family}_seed{seed}'
                    model=RoleDecompositionModel(mode='role') if family=='role' else ChampionModel()
                    self.models[family].append(restore(model,name))
                    if family=='role':self.heads[seed]=(state(name+'_moving'),restore(SceneHead(),name+'_energy'))

    def long_inputs(self,p,batch):
        observed=p.motion[:,-39:,:2].astype(float);n,t=observed.shape[:2];slots=min(t,20)
        times=np.linspace(0,t-1,slots);lo=np.floor(times).astype(int);a=(times-lo)[None,:,None]
        pos=observed[:,lo]+a*(observed[:,np.minimum(lo+1,t-1)]-observed[:,lo]);r,=np.flatnonzero(p.roles=='Targeted Receiver')
        raw=np.concatenate((p.ball-pos,pos[r]-pos),-1);routes=torch.zeros(1,22,20,4)
        routes[0,:n,-slots:]=torch.from_numpy(((raw-self.loc)/self.scale).astype('float32'))
        return dict(batch,dynamic=torch.cat((batch['dynamic'][...,:4],routes,batch['dynamic'][...,8:]),-1))

    @torch.inference_mode()
    def one(self,requests,observations):
        p=serving.parse_play(requests,observations);batch=serving.encode(p,self.norm)
        sign=-1 if p.left else 1;points=np.zeros((len(requests),2),float)
        for family,weight in zip(self.manifest['families'],self.manifest['weights'],strict=True):
            if weight<=0:continue
            encoded=self.long_inputs(p,batch) if family=='long' else batch
            values=[]
            for seed,model in zip(self.manifest['seeds'],self.models[family],strict=True):
                captured=[];hook=None
                if family=='role':hook=model.backbone.encoder.register_forward_hook(lambda _m,_a,out:captured.append(out))
                try:mean=model(encoded)['mean'][0,:p.targets,:p.horizon].double().numpy()
                finally:
                    if hook is not None:hook.remove()
                xy=p.release[:p.targets,None]+sign*(mean*self.std+self.mean)
                if family=='role':
                    moving,energy=self.heads[seed];xy=serving.correct(p,xy,moving)
                    normalized=(sign*(xy-p.release[:p.targets,None])-self.mean)/self.std
                    at=np.minimum([0,7,15,31,47,p.horizon-1],p.horizon-1)
                    features=np.column_stack((captured[0][0,:p.targets].numpy(),normalized[:,at].reshape(p.targets,12),
                                              np.full(p.targets,p.horizon/48))).astype('float32')
                    lengths=torch.full((1,p.targets),p.horizon,dtype=torch.long)
                    atoms,logits,_=energy(torch.from_numpy(features)[None],lengths)
                    probabilities=logits[0].double().softmax(-1).numpy()
                    xy=xy+sign*np.einsum('k,kphc->phc',probabilities,atoms[0].numpy())
                values.append(xy.reshape(-1,2)[p.take])
            points+=weight*np.mean(values,axis=0)
        return points

    def predict(self,requests,observations):
        with self.lock:
            output=self.one(requests,observations)
            if self.manifest['reflection_average']:
                raw=serving.select_columns(observations,serving.HISTORY,'observations')
                raw['y']=53.3-raw.y;raw['ball_land_y']=53.3-raw.ball_land_y
                raw['dir']=(180.-raw.dir)%360.;raw['o']=(180.-raw.o)%360.
                flip=self.one(requests,raw);flip[:,1]=53.3-flip[:,1];output=(output+flip)*.5
        if output.shape!=(len(requests),2) or not np.isfinite(output).all():raise ValueError('Invalid finite ordered forecast')
        table=pd.DataFrame(output,columns=['x','y'])
        return pl.from_pandas(table) if isinstance(requests,pl.DataFrame) else table


@lru_cache(maxsize=1)
def predictor():return Ensemble()


def predict(test,test_input):return predictor().predict(test,test_input)
