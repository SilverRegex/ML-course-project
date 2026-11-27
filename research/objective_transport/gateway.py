"""One-play inference for the fixed equal mean of the integrated and Gaussian forecasts."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import torch

from research.role_energy_serving.predictor import RoleEnergyPredictor, serving
from nfl_champion import ChampionModel

ROOT=Path(__file__).resolve().parents[2]
GAUSSIAN_SHA='47b38b40dd9e846b0511098536053cfa253751ab9ae4a45d6b17b679cc30d84c'


class EqualMeanPredictor:
    def __init__(self):
        self.integrated=RoleEnergyPredictor()
        ck=serving.load_pinned(ROOT/'runtime/weight_interpolation/champion_gaussian_final.pt', GAUSSIAN_SHA)
        args=ck['conditions']['arguments']; self.norm=ck['conditions']['normalization']
        if (ck['model'],ck['epoch'],ck['model_kind'],ck['selection'],args['loss'],args['seed']) != ('champion',120,'ema','fixed_final_pass','gaussian',0):
            raise ValueError('Wrong Gaussian member or training selection')
        if self.norm!=self.integrated.corridor.norm:
            raise ValueError('Expected the same training-only normalization for both members')
        with torch.random.fork_rng(devices=[]):
            self.gaussian=ChampionModel(hidden_dim=ck['hidden_dim']).cpu().eval().requires_grad_(False)
        self.gaussian.load_state_dict(ck['state_dict'],strict=True)

    @torch.inference_mode()
    def members(self, test, test_input):
        integrated=self.integrated.predict(test,test_input).to_numpy()
        play=serving.parse_play(test,test_input); inputs=serving.encode(play,self.norm)
        pred=self.gaussian(inputs)['mean'][0,:play.targets,:play.horizon].double().numpy()
        corridor=self.integrated.corridor
        gaussian=(play.release[:play.targets,None]+(-1 if play.left else 1)*(pred*corridor.std+corridor.mean)).reshape(-1,2)[play.take]
        if gaussian.shape!=integrated.shape or not np.isfinite(gaussian).all():raise ValueError('Incomplete Gaussian forecast')
        return integrated,gaussian

    def predict(self,test,test_input):
        i,g=self.members(test,test_input);return pd.DataFrame((i+g)*.5,columns=['x','y'])


@lru_cache(maxsize=1)
def predictor():return EqualMeanPredictor()


def predict(test,test_input):
    table=predictor().predict(test,test_input)
    return pl.from_pandas(table) if isinstance(test,pl.DataFrame) else table
