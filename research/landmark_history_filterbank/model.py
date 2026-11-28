import numpy as np
import torch
from torch import nn

from nfl_champion import ChampionModel
from nfl_leading_dataset import LeadingPlayDataset

ARMS = ('innovation', 'slow_proxy')


def histories(positions, ball, receiver, center, scale):
    positions = np.asarray(positions, dtype=np.float64)[:, -39:]
    ball, center, scale = [np.asarray(value,dtype=np.float64) for value in (ball,center,scale)]
    players, frames, channels = positions.shape
    if not (1 <= players <= 22 and 2 <= frames <= 39 and channels == 2 and 0 <= receiver < players and
            ball.shape == (2,) and center.shape == scale.shape == (4,) and (scale > 0).all() and
            all(np.isfinite(item).all() for item in (positions,ball,center,scale))):
        raise ValueError('Invalid physical landmark history')
    slots = min(frames,20)
    values = np.concatenate((ball-positions,positions[receiver]-positions),axis=2)
    times = np.linspace(0.,1.,slots)*(frames-1)
    left = times.astype(np.intp)
    alpha = (times-left)[:,None]
    coarse = values[:,left]+alpha*(values[:,np.minimum(left+1,frames-1)]-values[:,left])
    result = np.zeros((22,20,12),dtype=np.float32)
    result[:players,-slots:,:4] = (coarse-center)/scale
    if frames > slots:
        native = np.arange(frames-slots,frames)
        fractional = native*(slots-1)/(frames-1)
        interval = np.minimum(fractional.astype(np.intp),slots-2)
        weight = (fractional-interval)[:,None]
        interpolated = coarse[:,interval]+weight*(coarse[:,interval+1]-coarse[:,interval])
        result[:players,:,4:8] = values[:,native]-interpolated
        curvature = np.pad(np.diff(coarse,n=2,axis=1),((0,0),(1,1),(0,0)),mode='edge')
        result[:players,:,8:] = (.25*weight*(weight-1))*(curvature[:,interval]+curvature[:,interval+1])
    return result


class FilterDataset(LeadingPlayDataset):
    def __getitem__(self,index):
        sample = super().__getitem__(index)
        if self.train:
            history, ball = self.source.last_geometry
        else:
            raw = self.data[self.frame.game_play_id.iloc[index]]
            history, ball = raw['i_data'], raw['ball_land_xy']
        receiver, = np.flatnonzero(sample['static'][:len(history),1].numpy()==1)
        sample['bands'] = torch.from_numpy(histories(history[...,:2],ball,receiver,self.source.feat_mean[4:8],self.source.feat_std[4:8]))
        return sample


class FilterChampion(ChampionModel):
    def __init__(self,arm):
        super().__init__(hidden_dim=256)
        if arm not in ARMS:
            raise ValueError('Unknown landmark signal')
        self.arm = arm
        with torch.random.fork_rng(devices=[]):
            self.detail = nn.Sequential(nn.Conv1d(4,16,3,bias=False),nn.SiLU(),nn.Flatten(),nn.Linear(16*18,256,bias=False))
            nn.init.zeros_(self.detail[-1].weight)

    def forward(self,batch):
        dynamic, bands, active = batch['dynamic'], batch['bands'], batch['player_mask']
        count, players = active.shape
        valid = active[...,None] & batch['history_mask'][:,None,:]
        bands = bands.masked_fill(~valid[...,None],0.)
        source = torch.cat((dynamic[...,:4],bands[...,:4],dynamic[...,8:]),dim=-1)
        source = source.permute(0,1,3,2).reshape(count*players,10,20)
        slow = self.sequence_stem(source)[:,:,-1:]
        static = self.feature_stem(batch['static'].reshape(count*players,12,1))
        merged = self.merge_layer(torch.cat((slow,static),dim=1)).squeeze(-1)
        offset = 4 if self.arm=='innovation' else 8
        fast = bands[...,offset:offset+4].permute(0,1,3,2).reshape(count*players,4,20)
        hidden = (merged+self.detail(fast)).reshape(count,players,self.hidden_dim).contiguous()
        encoded = self.encoder(hidden,key_padding_mask=~active)
        forecast = self.pred_sequence_layer(encoded.reshape(count*players,self.hidden_dim,1))
        outputs = self.head(forecast.reshape(count*players,self.decoder_dim,self.horizon))
        return {name:value.reshape(count,players,-1,self.horizon).permute(0,1,3,2).contiguous() for name,value in
                zip(('mean','raw_variance','auxiliary_mean','auxiliary_raw_variance'),outputs,strict=True)}
