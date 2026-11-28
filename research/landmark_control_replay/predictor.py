"""Serve two Gaussian seeds and the fixed integrated role forecast from one release."""
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import polars as pl
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
from nfl_landmark_dropout import LandmarkDropoutModel
from research.landmark_control_replay.fetch import CHECKPOINT, COMMIT, SEED1, check, sha
from research.objective_transport.gateway import EqualMeanPredictor, serving


class ReleasePredictor:
    def __init__(self):
        self.original = EqualMeanPredictor()
        ck = serving.load_pinned(CHECKPOINT, SEED1)
        conditions = ck['conditions']
        check((ck['model'], ck['controls'], ck['epoch'], ck['model_kind'], ck['selection'], conditions['git_commit'],
               conditions['arguments']['seed'], conditions['training_plays']) ==
              ('discovery_landmark_dropout', {'landmarks':'continuous'}, 120, 'ema', 'fixed_final_pass', COMMIT, 1, 12544),
              'Wrong seed-1 model or selection')
        check(conditions['normalization'] == self.original.norm, 'Training normalization differs')
        for name in ('src/nfl_champion.py','src/nfl_landmark_dropout.py'):
            check(sha(ROOT/name) == conditions['training_identity']['source_sha256'][name], 'Changed inference source')
        self.second = LandmarkDropoutModel(hidden_dim=ck['hidden_dim'], **ck['controls']).eval().requires_grad_(False)
        self.second.load_state_dict(ck['state_dict'], strict=True)

    @torch.inference_mode()
    def members(self, requests, observations):
        net = self.original
        role = net.integrated.predict(requests, observations).to_numpy()
        play = serving.parse_play(requests, observations)
        inputs = serving.encode(play, net.norm)
        sign = -1 if play.left else 1
        def physical(model):
            mu = model(inputs)['mean'][0, :play.targets, :play.horizon].double().numpy()
            delta = mu*net.integrated.corridor.std+net.integrated.corridor.mean
            return (play.release[:play.targets, None]+sign*delta).reshape(-1, 2)[play.take]
        return physical(net.gaussian), physical(self.second), role

    def predict(self, requests, observations):
        seed0, seed1, integrated = self.members(requests, observations)
        points = (((seed0+seed1)*.5)+integrated)*.5
        check(points.shape == (len(requests), 2) and np.isfinite(points).all(), 'Invalid submitted coordinates')
        result = pd.DataFrame(points, columns=['x','y'])
        return pl.from_pandas(result) if isinstance(requests, pl.DataFrame) else result


@lru_cache(maxsize=1)
def predictor():
    return ReleasePredictor()


def predict(test, test_input):
    return predictor().predict(test, test_input)
