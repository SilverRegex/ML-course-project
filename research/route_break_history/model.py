"""Select an observed early scene and fuse it into an otherwise frozen champion."""
import numpy as np
import torch
from torch import nn


def end_indices(motion, receiver):
    total = motion.shape[1]
    first, last = max(6,total-41), total-21
    if first>last:return None
    e=np.arange(first,last+1); xy=motion[receiver,:,:2].astype(np.float64)
    change=(xy[e]-2*xy[e-3]+xy[e-6])/.3
    score=np.square(change).sum(1)
    if not np.isfinite(score).all():raise ValueError('Invalid observed chord')
    event=int(e[-1-int(np.argmax(score[::-1]))]);return (first+last)//2,event


class HistoryUpdate(nn.Module):
    def __init__(self):
        super().__init__();self.norm=nn.LayerNorm(256,elementwise_affine=False)
        self.up=nn.Sequential(nn.Linear(256,16),nn.SiLU(),nn.Linear(16,256));nn.init.zeros_(self.up[-1].weight);nn.init.zeros_(self.up[-1].bias)

    def forward(self,now,earlier,ok,active):
        mask=(ok[:,None]&active)[...,None]
        diff=torch.where(mask,earlier-now,0.)
        return now+torch.where(mask,.25*self.up(self.norm(diff)).tanh(),0.)
