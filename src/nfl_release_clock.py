"""Learn the forecast on either the observation clock or a shared release clock."""
from copy import deepcopy

import torch
from torch import nn

from nfl_champion import ChampionModel
from nfl_champion_context import ChampionObservationEncoder
from nfl_exploration_common import observation_inputs, request_mask
from nfl_leading_objectives import leading_objective
from nfl_motion_goal import PositionDecoder


def compose(prefix, flight, shift, release_clock):
    """Physical displacements [B,P,F,2]; frame zero is exactly zero displacement."""
    if (prefix.ndim != 4 or prefix.shape != flight.shape or prefix.shape[-1] != 2
            or shift.shape != (len(prefix),) or shift.device != prefix.device
            or shift.dtype not in (torch.int32,torch.int64) or (shift < 0).any()
            or (shift >= prefix.shape[2]).any()):
        raise ValueError('Invalid prefix, flight or shift')
    b,p,h,_ = prefix.shape
    frame = torch.arange(1,h+1,device=shift.device)[None,:].expand(b,-1)
    boundary = shift.long()[:,None]
    anchor = prefix.gather(2,(boundary-1).clamp_min(0)[:,None,:,None].expand(-1,p,-1,2))
    anchor = torch.where((boundary > 0)[:,None,:,None],anchor,0.)
    clock = frame-boundary if release_clock else frame
    future = flight.gather(2,(clock-1).clamp_min(0)[:,None,:,None].expand(-1,p,-1,2))
    return torch.where((frame <= boundary)[:,None,:,None],prefix,anchor+future)


class ReleaseClockModel(nn.Module):
    def __init__(self, hidden_dim=256, *, clock='release', horizon=48, feature_multiplier=64,
                 decoder_dim=32, layers=3, heads=8, dropout=.05):
        super().__init__()
        if clock not in ('release','origin'):
            raise ValueError('clock must be release or origin')
        self.clock,self.horizon=clock,horizon
        base=ChampionModel(hidden_dim=hidden_dim,horizon=horizon,feature_multiplier=feature_multiplier,
                           decoder_dim=decoder_dim,layers=layers,heads=heads,dropout=dropout)
        self.temporal,self.static,self.merge,self.interaction=base.sequence_stem,base.feature_stem,base.merge_layer,base.encoder
        self.flight=PositionDecoder(base.pred_sequence_layer,base.head.model,base.head.head_mu,decoder_dim,horizon)
        self.prefix=deepcopy(self.flight)

    def forward(self, batch):
        b=observation_inputs(batch); mask=request_mask(b,self.horizon); active=b['player_mask']; n,p=active.shape
        shift=b['forecast_shift']; limit=b['forecast_horizon']
        if shift.shape!=limit.shape or (shift>=limit).any(): raise ValueError('Shift must precede the last requested frame')
        dyn=ChampionObservationEncoder._source_padding(b['dynamic'],active[:,:,None]&b['history_mask'][:,None,:]);static=ChampionObservationEncoder._source_padding(b['static'],active)
        if not torch.isfinite(dyn).all() or not torch.isfinite(static).all(): raise ValueError('Nonfinite observed features')
        z=self.temporal(dyn.permute(0,1,3,2).reshape(n*p,10,20))[...,-1:];s=self.static(static.reshape(n*p,12,1))
        ctx=self.interaction(self.merge(torch.cat((z,s),1)).reshape(n,p,-1).contiguous(),key_padding_mask=~active)
        center,scale=b['target_mean'],b['target_std']
        if center.shape!=(2,) or scale.shape!=(2,) or not torch.isfinite(center).all() or not torch.isfinite(scale).all() or (scale<=0).any():raise ValueError('Invalid physical scaling')
        # Readouts have zero physical origin, not two independent copies of the normalization mean.
        disp=compose(self.prefix(ctx)*scale,self.flight(ctx)*scale,shift,self.clock=='release')
        return {'mean':((disp-center)/scale).masked_fill(~mask[...,None],0.)}

    def training_objective(self,batch,generator=None):
        observations=observation_inputs(batch);mask=request_mask(observations,self.horizon)
        if not torch.equal(mask,batch['target_mask']): raise ValueError('Supervision differs from requests')
        return leading_objective(self(observations),batch,kind='temporal_huber',delta_yards=.5,time_decay=.03)
