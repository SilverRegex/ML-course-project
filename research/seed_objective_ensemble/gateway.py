"""One-play expected trajectories from three fixed role models and one Gaussian."""
from pathlib import Path
from threading import Lock
from types import SimpleNamespace

import numpy as np
import pandas as pd
import polars as pl
import torch

from research.objective_transport.gateway import EqualMeanPredictor
from research.role_energy_serving.predictor import RoleEnergyPredictor, SceneHead, PROTOCOL, serving


class SeedRolePredictor(RoleEnergyPredictor):
    """Load independently hash-bound model components without changing global paths."""
    def __init__(self, seed, role_path, role_sha, corridor_path, corridor_sha, energy_path, energy_sha):
        ck=serving.load_pinned(role_path,role_sha); mv=serving.load_pinned(corridor_path,corridor_sha); en=serving.load_pinned(energy_path,energy_sha)
        identity=(ck['model'],ck['epoch'],ck['model_kind'],ck['selection'],ck['controls'],ck['conditions']['arguments']['seed'])
        if identity!=('discovery_role_decomposition',120,'ema','fixed_final_pass',{'mode':'role'},seed):raise ValueError('Incorrect fixed-pass role seed')
        norm=ck['conditions']['normalization']; binding=(en['protocol_sha256'],en['arm'],en['role_sha256'],en['corridor_sha256'])
        if norm['contract_sha256']!=serving.NORM_SHA or norm['feature_names']!=serving.DYNAMIC or (mv['arm'],mv['inputs'])!=('moving',29) or binding!=(PROTOCOL,'player_energy',role_sha,corridor_sha):raise ValueError('Incorrect corridor, energy or feature binding')
        with torch.random.fork_rng(devices=[]):
            model=serving.RoleDecompositionModel(hidden_dim=ck['hidden_dim'],mode='role').cpu().eval().requires_grad_(False);self.energy=SceneHead().cpu().eval().requires_grad_(False)
        model.load_state_dict(ck['state_dict'],strict=True);self.energy.load_state_dict(en['state_dict'],strict=True)
        self.corridor=SimpleNamespace(model=model,weights=mv['state_dict'],norm=norm,mean=np.array([norm['target_mean'][a] for a in ('dx','dy')]),std=np.array([norm['target_std'][a] for a in ('dx','dy')]))
        self._capture_lock=Lock()


class FourMemberPredictor:
    def __init__(self, manifest):
        if [v['seed'] for v in manifest]!=[1,2] or len({v['role_sha'] for v in manifest}|{serving.ROLE_SHA})!=3:raise ValueError('Two independent additional role backbones required')
        self.pair=EqualMeanPredictor();self.additional=[SeedRolePredictor(**b) for b in manifest]

    def members(self,req,history):
        role0,g=self.pair.members(req,history);roles=[role0,*[m.predict(req,history).to_numpy() for m in self.additional]]
        return [*roles,g]

    def predict(self,req,history):
        point=np.stack(self.members(req,history)).mean(0);f=pd.DataFrame(point,columns=['x','y']);return pl.from_pandas(f) if isinstance(req,pl.DataFrame) else f


def binding(seed,receipt,folder):
    b=receipt['inputs'];return dict(seed=seed,role_path=Path(b['role']),role_sha=b['role_sha256'],corridor_path=Path(b['moving']),corridor_sha=b['moving_sha256'],energy_path=folder/'fit/player_energy.pt',energy_sha=receipt['artifacts_sha256']['fit/player_energy.pt'])
