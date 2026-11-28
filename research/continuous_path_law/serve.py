"""One-play analytic mean using only the trained location projection."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from research.role_corridor_energy import release_data


class ContinuousPointPredictor:
    def __init__(self, parent, checkpoint, digest):
        self.parent = parent
        payload = release_data.serving.load_pinned(Path(checkpoint), digest)
        if payload['arm'] != 'continuous':
            raise ValueError('Expected the ending continuous-energy checkpoint')
        state = payload['state']
        self.embed_weight = state['embed.0.weight'].numpy().astype(float)
        self.embed_bias = state['embed.0.bias'].numpy().astype(float)
        self.location_weight = state['controls.weight'][:8].numpy().astype(float)
        self.location_bias = state['controls.bias'][:8].numpy().astype(float)

    @torch.inference_mode()
    def predict(self, requests, observations):
        play = release_data.serving.parse_play(requests, observations)
        record, = release_data.integrated_batch(self.parent, [(None,None,play)], None)
        hidden = record.features @ self.embed_weight.T + self.embed_bias
        hidden *= np.exp(-np.logaddexp(0.,-hidden))
        controls = (hidden @ self.location_weight.T + self.location_bias).reshape(play.targets,4,2)
        clock = np.arange(1,play.horizon+1)
        phase = clock/play.horizon
        basis = np.column_stack(((1-phase)**3,3*phase*(1-phase)**2,3*phase**2*(1-phase),phase**3))
        mean = np.einsum('ht,ntc->nhc',basis,controls)*(clock/10.)[:,None]
        coordinates = record.native + (-mean if play.left else mean)
        return pd.DataFrame(coordinates.reshape(-1,2)[play.take],columns=['x','y'])
