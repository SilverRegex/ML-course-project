"""Window boundaries, causal isolation, teacher channel separation, all-player exposure."""
import numpy as np
import torch

from motion import Windows, latent, projection, schedule
from pack import MOTION_COLUMNS
from nfl_champion import ChampionModel


def sample():
    windows=Windows.__new__(Windows);windows.device='cpu';windows.meta=np.array([[4,8,2,25,0],[6,1,1,27,50]])
    windows.gmeta=torch.as_tensor(windows.meta);windows.motion=torch.arange(77*6,dtype=torch.float32).reshape(-1,6)/10
    windows.center=torch.zeros(6);windows.scale=torch.ones(6);return windows


def test_cuts_include_all_players_but_end_before_release():
    windows=sample();assert set(MOTION_COLUMNS)==set('game_id play_id nfl_id frame_id play_direction x y s dir o'.split())
    for epoch in (1,2,3,4):
        order,cut,tag=schedule(windows.meta,epoch);assert sorted(order)==[0,1] and len(tag)==64
        assert (8<=cut).all() and (cut+15<windows.meta[order,3]).all()
        assert len(windows.batch(order,cut)[0])==3


def test_replacing_unknown_suffix_cannot_change_prefix():
    windows=sample();order=np.array([0,1]);cuts=np.array([8,10]);prefix,later,coordinate=windows.batch(order,cuts)
    for offset,cut in ((0,8),(25,8),(50,10)):
        windows.motion[offset+cut:offset+cut+15]+=123
    altered,suffix,labels=windows.batch(order,cuts);assert torch.equal(altered,prefix) and not torch.equal(labels,coordinate) and not torch.equal(later,suffix)
    assert (prefix[:,4:8]==0).all() and (suffix[:,4:8]==0).all() and (prefix[0,:,:12]==0).all()
    torch.testing.assert_close(later[0,:2,5:].T-prefix[0,:2,-1],coordinate[0].reshape(15,2))


def test_teacher_motion_channels_ignore_absolute_location_and_cannot_use_padding():
    torch.manual_seed(45);teacher=ChampionModel().sequence_stem.eval().requires_grad_(False);matrix=projection('cpu')
    inputs=torch.randn(2,10,20);baseline=latent(teacher,inputs,matrix);other=inputs.clone();other[:,:2]+=700;other[:,4:8]-=400;other[:,:,:5]+=10
    torch.testing.assert_close(baseline,latent(teacher,other,matrix),rtol=0,atol=0)
    other[:,8:,-5:]+=3;assert not torch.equal(baseline,latent(teacher,other,matrix))
