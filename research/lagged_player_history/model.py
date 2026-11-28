"""Causal cross-player reads before any temporal compression in the Gaussian champion."""
import torch
from torch import nn
from torch.nn import functional as functional

from nfl_champion import ChampionModel

ARMS=('synchronous','delayed')


class OpponentHistory(nn.Module):
    def __init__(self,clock):
        super().__init__()
        if clock not in ARMS:raise ValueError('Expected synchronous or delayed clock')
        self.clock=clock;self.values=nn.ModuleList([nn.Linear(4,8) for _ in range(3)])
        self.router=nn.Sequential(nn.Linear(4+4+3*4,16),nn.SiLU(),nn.Linear(16,3));self.write=nn.Linear(8,10,bias=False);nn.init.zeros_(self.write.weight)

    def reads(self,inputs):
        velocity=inputs['velocities'].transpose(1,2);position=inputs['positions'].transpose(1,2);time=inputs['history_mask'];active=inputs['player_mask'];roles=inputs['static'][...,:4]
        valid=time[:,:,None]&active[:,None,:];velocity=torch.where(valid[...,None],velocity,0.);position=torch.where(valid[...,None],position,0.)
        previous=functional.pad(velocity[:,:-1],(0,0,0,0,1,0));speed=velocity.norm(dim=-1);old_speed=previous.norm(dim=-1);reliable=(speed>=.2)&(old_speed>=.2)
        unit=velocity/speed.clamp_min(.2)[...,None];old_unit=previous/old_speed.clamp_min(.2)[...,None];sine=old_unit[...,0]*unit[...,1]-old_unit[...,1]*unit[...,0];cosine=(old_unit*unit).sum(-1)-1
        motion=torch.cat((velocity/10,torch.where(reliable,sine,0.)[...,None],torch.where(reliable,cosine,0.)[...,None]),-1)
        defense=roles[...,0]>0.5;opposite=(defense[:,:,None]!=defense[:,None,:])&active[:,:,None]&active[:,None,:]
        dist=(position.unsqueeze(-2)-position.unsqueeze(-3)).square().sum(-1);weights=(-dist/32).masked_fill(~opposite[:,None],-1e9).softmax(-1)*opposite[:,None]
        source=[];availability=[]
        for delay in (0,2,4):
            index=(torch.arange(time.shape[1],device=time.device)-delay);ready=(index>=0)&time[:,index.clamp_min(0)]
            actual=index if self.clock=='delayed' else index+delay
            source.append(weights@motion.index_select(1,actual.clamp_min(0)));availability.append(ready[:,:,None]&valid&opposite.any(-1)[:,None])
        eligible=torch.stack(availability,-1);pooled=torch.stack(source,-2).masked_fill(~eligible[...,None],0.);return motion,roles,pooled,eligible

    def forward(self,inputs):
        own,roles,pooled,eligible=self.reads(inputs);roles=roles[:,None].expand(-1,own.shape[1],-1,-1)
        logits=self.router(torch.cat((own,roles,pooled.flatten(-2)),-1));mix=logits.masked_fill(~eligible,-1e9).softmax(-1)*eligible
        values=torch.stack([layer(pooled[...,slot,:]).tanh() for slot,layer in enumerate(self.values)],-2)
        return (.25*self.write((mix[...,None]*values).sum(-2)).tanh()).transpose(1,2)


class HistoryChampion(ChampionModel):
    def __init__(self,clock,**options):
        super().__init__(**options)
        with torch.random.fork_rng(devices=[]):self.opponents=OpponentHistory(clock)

    def forward(self,inputs):
        return super().forward(dict(dynamic=inputs['dynamic']+self.opponents(inputs),static=inputs['static'],player_mask=inputs['player_mask']))
