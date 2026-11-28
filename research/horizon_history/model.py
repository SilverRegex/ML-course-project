"""Post-interaction cross-attention readout; the parent and its units stay untouched."""
import math

import torch
from torch import nn
from torch.nn import functional as functional


class HorizonHistory(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ('six_tokens', 'repeat_final'):
            raise ValueError('Unknown token layout')
        self.arm = arm
        self.query = nn.Linear(32, 32)
        self.key = nn.Linear(640, 32)
        self.value = nn.Linear(640, 32)
        self.hidden = nn.Linear(64, 32)
        self.correction = nn.Linear(32, 2)
        phase = torch.arange(6)[:, None] * (2 * math.pi / torch.arange(2, 18)[None])
        self.register_buffer('lag', torch.cat([phase.cos(), phase.sin()], dim=-1))
        nn.init.zeros_(self.correction.weight)
        nn.init.zeros_(self.correction.bias)

    def forward(self, decoder, tokens, valid):
        if self.arm == 'repeat_final':
            tokens = tokens[:, -1:].expand_as(tokens)
        tokens = functional.layer_norm(tokens, (640,))
        decoder = functional.layer_norm(decoder, (32,))
        query = self.query(decoder)
        key = self.key(tokens) * (1 + .25*self.lag) + self.lag
        value = self.value(tokens) * (1 + .25*self.lag) + self.lag
        logits = query @ key.transpose(1, 2) / math.sqrt(32)
        weights = logits.masked_fill(~valid[:, None], -torch.inf).softmax(-1)
        merged = torch.cat((decoder, weights @ value), -1)
        return self.correction(functional.silu(self.hidden(merged)))


@torch.no_grad()
def frozen_readout(parent, inputs):
    captures = {}
    def store(name):
        def capture(module, arguments, output):
            captures[name] = output
        return capture
    hooks = (parent.sequence_stem.register_forward_hook(store('tokens')),
             parent.head.model.register_forward_hook(store('states')))
    try:
        outputs = parent(inputs)
    finally:
        for hook in hooks:
            hook.remove()
    selected = inputs['requested_player_mask']
    count, players = selected.shape
    tokens = captures['tokens'].reshape(count, players, 640, 6)[selected].transpose(1, 2).contiguous()
    decoder = captures['states'].reshape(count, players, 32, 48)[selected].transpose(1, 2).contiguous()
    valid = inputs['history_mask'][:, None, -6:].expand(-1, players, -1)[selected]
    if not valid[:, -1].all() or (selected & ~inputs['player_mask']).any():
        raise ValueError('Requested a padding player or missing release')
    return decoder, tokens, valid, outputs['mean'][selected]
