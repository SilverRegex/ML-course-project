"""Load the standalone CPU ensemble from tensor-only NumPy archives."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from threading import Lock
from types import SimpleNamespace

import numpy as np
import torch

import release
from networks import RoleDecompositionModel, RouteClockModel, SceneHead
from release import RoleEnergyPredictor, ReleasePredictor, serving

HERE = Path(__file__).resolve().parent


@lru_cache(maxsize=1)
def predictor():
    if torch.get_num_threads() != 1:
        raise RuntimeError('Set torch.set_num_threads(1) for the verified CPU callback')
    manifest = json.loads((HERE/'manifest.json').read_bytes())
    for name, expected in manifest['files'].items():
        with (HERE/name).open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
                raise ValueError('Changed bundle file: '+name)
    norm = json.loads((HERE/'normalization.json').read_bytes())

    def state(name):
        with np.load(HERE/(name+'.npz'), allow_pickle=False) as archive:
            return {key: torch.from_numpy(archive[key]) for key in archive.files}

    def restored(model, name):
        model.load_state_dict(state(name), strict=True)
        return model.cpu().eval().requires_grad_(False)

    with torch.random.fork_rng(devices=[]):
        corridor = SimpleNamespace(model=restored(RoleDecompositionModel(mode='role'), 'role'),
                                   weights=state('corridor'), norm=norm,
                                   mean=np.array([norm['target_mean'][key] for key in ('dx','dy')]),
                                   std=np.array([norm['target_std'][key] for key in ('dx','dy')]))
        integrated = RoleEnergyPredictor()
        integrated.energy = restored(SceneHead(), 'energy')
        integrated.corridor = corridor
        integrated._capture_lock = Lock()
        ensemble = ReleasePredictor()
        ensemble.role, ensemble.norm = integrated, norm
        ensemble.models = [restored(RouteClockModel(clock='time'), f'time{seed}') for seed in range(2)]
        ensemble.center, ensemble.scale = [np.array([norm[key][name] for name in serving.DYNAMIC[4:8]])
                                           for key in ('feature_mean','feature_std')]
    return ensemble


def predict(test, test_input):
    return predictor().predict(test, test_input)
