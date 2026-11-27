"""One-play CPU inference for the verified four-path role/corridor model."""
from dataclasses import dataclass
from threading import Lock

import numpy as np
import pandas as pd
import torch

from research.role_corridor_energy.release_data import PROTOCOL, RUNTIME, SceneHead, integrated_batch, serving

ENERGY_PATH = RUNTIME / 'fit/player_energy.pt'
ENERGY_SHA = '6a7ec161ab2b55374875ebe44707b0c444b5bcd50324da29b3f5e4c9be79527d'


@dataclass
class Forecast:
    coordinates: pd.DataFrame
    native: np.ndarray
    probabilities: np.ndarray
    offsets: np.ndarray  # [requested row, path, xy] in original field directions


class RoleEnergyPredictor:
    def __init__(self, role_path=serving.ROLE_PATH, corridor_path=serving.HEAD_PATH, energy_path=ENERGY_PATH):
        checkpoint = serving.load_pinned(energy_path, ENERGY_SHA)
        if (checkpoint['arm'], checkpoint['protocol_sha256'], checkpoint['role_sha256'], checkpoint['corridor_sha256']) != (
                'player_energy', PROTOCOL, serving.ROLE_SHA, serving.HEAD_SHA):
            raise ValueError('Energy head provenance mismatch')
        with torch.random.fork_rng(devices=[]):
            self.energy = SceneHead().cpu().eval().requires_grad_(False)
        self.energy.load_state_dict(checkpoint['state_dict'], strict=True)
        self.corridor = serving.RoleCorridorPredictor(role_path, corridor_path)
        # The upstream representation capture temporarily hooks this model's encoder.
        self._capture_lock = Lock()

    @torch.inference_mode()
    def forecast(self, test, test_input):
        play = serving.parse_play(test, test_input)
        with self._capture_lock:
            # Game, play and week here label an upstream Release; they do not enter its features.
            release, = integrated_batch(self.corridor, [(None, None, play)], week=None)
        features = torch.from_numpy(release.features)[None]
        durations = torch.full((1, play.targets), play.horizon, dtype=torch.long)
        atoms, logits, _ = self.energy(features, durations)
        weights = logits[0].double().softmax(-1).numpy()
        sign = -1 if play.left else 1
        offsets = (sign * atoms[0].numpy()).reshape(4, -1, 2).transpose(1, 0, 2)
        native = release.native.reshape(-1, 2)
        point = native + np.einsum('k,rkd->rd', weights, offsets)
        if not np.isfinite(point).all():
            raise FloatingPointError('Nonfinite energy forecast')
        return Forecast(pd.DataFrame(point[play.take], columns=['x', 'y']), native[play.take], weights, offsets[play.take])

    def predict(self, test, test_input):
        return self.forecast(test, test_input).coordinates
