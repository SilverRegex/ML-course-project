"""Champion observation encoder for paired mechanism experiments.

This is the source CNN/merge/player attention, with no forecast or loss heads.
It fits no statistics and reads no future labels. It does not provide causal
per-frame historical states: the unpadded CNN compresses history before attention.
"""

from collections.abc import Mapping

import torch
from torch import Tensor, nn

from nfl_champion import ChampionModel
from nfl_exploration_common import observation_inputs, validate_observations


class ChampionObservationEncoder(nn.Module):
    """Return context[B,P,D], active[B,P], observed[B,P,20], history=None.

    ``spatial=False`` bypasses the registered player-attention layers, retaining
    the same parameter schema. Default dimensions match the champion encoder.
    The forecast heads are never registered and do not count toward capacity.
    Finite source padding remains numerically present in BatchNorm/CNN, as in
    the reference; masked padding cannot receive input gradients. Nonfinite
    padding is zeroed. This is not a padding-independent training encoder.
    """

    def __init__(self, hidden_dim=256, spatial=True, heads=8, *,
                 feature_multiplier=64, layers=3, dropout=0.05):
        super().__init__()
        if type(spatial) is not bool:
            raise ValueError('spatial must be boolean')
        if (type(hidden_dim) is not int or type(heads) is not int
                or hidden_dim < 1 or heads < 1 or hidden_dim % heads):
            raise ValueError('Positive hidden width must be divisible by heads')
        self.hidden_dim, self.spatial = hidden_dim, spatial
        # Construct in the original initialization order, then retain only
        # encoder modules. Creating a local complete model consumes its original
        # RNG draws; paired heads must therefore be initialized under fixed seeds.
        source = ChampionModel(hidden_dim=hidden_dim, heads=heads,
                               feature_multiplier=feature_multiplier,
                               layers=layers, dropout=dropout)
        self.sequence_stem = source.sequence_stem
        self.feature_stem = source.feature_stem
        self.merge_layer = source.merge_layer
        self.encoder = source.encoder

    @staticmethod
    def _source_padding(value, valid):
        finite_padding = value.masked_fill(~torch.isfinite(value), 0.).detach()
        return torch.where(valid[..., None], value, finite_padding)

    def forward(self, batch: Mapping[str, Tensor]):
        observations = observation_inputs(batch)
        _, active, observed = validate_observations(observations)
        dynamic = self._source_padding(observations['dynamic'], observed)
        static = self._source_padding(observations['static'], active)
        b, p = active.shape
        temporal = self.sequence_stem(dynamic.permute(0, 1, 3, 2).reshape(b * p, 10, 20))
        feature = self.feature_stem(static.reshape(b * p, 12, 1))
        context = self.merge_layer(torch.cat((temporal[..., -1:], feature), 1))
        context = context.reshape(b, p, self.hidden_dim).contiguous()
        if self.spatial:
            safe = active.clone()
            safe[:, 0] |= ~safe.any(1)
            context = self.encoder(context, key_padding_mask=~safe)
        context = context.masked_fill(~active[..., None], 0.)
        return {'context': context, 'active': active, 'observed': observed,
                'history': None}


def copy_champion_encoder_state(destination, source):
    """Strict copy from a live ChampionModel; never deserialize a checkpoint."""
    if not isinstance(destination, ChampionObservationEncoder) or not isinstance(source, ChampionModel):
        raise TypeError('Expected ChampionObservationEncoder and ChampionModel')
    target = destination.state_dict()
    available = source.state_dict()
    missing = set(target) - set(available)
    mismatched = [name for name in target if name in available
                  and target[name].shape != available[name].shape]
    if missing or mismatched:
        raise ValueError(f'Encoder structures differ: missing={sorted(missing)}, shapes={mismatched}')
    destination.load_state_dict({name: available[name].detach().clone() for name in target}, strict=True)
    return {'copied_tensors': len(target),
            'copied_parameter_elements': sum(p.numel() for p in destination.parameters()),
            'checkpoint_loaded': False, 'history_contract': 'No per-frame causal history states'}
