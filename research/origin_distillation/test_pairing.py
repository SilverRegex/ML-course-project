"""Check the direction of distillation and the two origins in raw field coordinates."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch

from paired import decode_postrelease, manifest, origins
from research.origin_distillation.fit import losses


@pytest.mark.parametrize('sign',[1.,-1.])
def test_four_frame_alignment_and_origin_anchor(sign):
    # Choose different physical anchors. Each forecast describes the same absolute future.
    truth=torch.tensor([[[22.,31.],[27.,29.]]],dtype=torch.float64)
    anchors=[torch.tensor([[10.,10.]]),torch.tensor([[6.,4.]])]
    mu=torch.tensor([2.,-.5]);sigma=torch.tensor([1.5,7.])
    for s,anchor in zip((0,4),anchors):
        raw=torch.full((1,s+2,2),float('nan'),dtype=torch.float64)
        raw[:,s:]=((truth-anchor[:,None,:])*sign-mu)/sigma
        got=decode_postrelease(raw,s,anchor,torch.tensor([sign]),mu,sigma)
        torch.testing.assert_close(got,truth)


def test_teacher_has_no_release_gradient_or_prefix_padding_supervision():
    rng=torch.Generator().manual_seed(18)
    release=torch.randn(3,48,2,generator=rng,dtype=torch.float64,requires_grad=True)
    early_steps=torch.randn(2,48,2,generator=rng,dtype=torch.float64,requires_grad=True)
    truth=torch.randn(3,48,2,generator=rng,dtype=torch.float64)
    teacher=torch.randn(3,48,2,generator=rng,dtype=torch.float64,requires_grad=True)
    h=torch.tensor([3,48,6]);mask=torch.arange(48)[None,:]<h[:,None];eligible=torch.tensor([True,False,True]);truth[~mask]=torch.nan
    direct_grad=[];early_grad=[]
    for arm in (False,True):
        value=losses(release,early_steps[:,4:],truth,teacher,mask,eligible,arm)
        np.testing.assert_equal(torch.isfinite(value).item(),True)
        g_release,g_early,g_teacher=torch.autograd.grad(value,(release,early_steps,teacher),allow_unused=True)
        assert g_teacher is None
        direct_grad.append(g_release);early_grad.append(g_early)
        assert g_release[~mask].count_nonzero()==0 and g_early[:,:4].count_nonzero()==0
        assert g_early[:,4:][~mask[eligible,:44]].count_nonzero()==0
    torch.testing.assert_close(direct_grad[0],direct_grad[1],rtol=0,atol=0)
    assert not torch.equal(early_grad[0],early_grad[1])
    perturbed=teacher.detach().clone();perturbed[~eligible]=torch.nan;perturbed[~mask]=torch.nan
    a=losses(release,early_steps[:,4:],truth,teacher,mask,eligible,True)
    b=losses(release,early_steps[:,4:],truth,perturbed,mask,eligible,True)
    torch.testing.assert_close(a,b,rtol=0,atol=0)


def test_early_student_cannot_see_last_four_observations():
    record=manifest(); checkpoint=origins.load_checkpoint(origins.CHECKPOINT)
    cache,contract=origins.load_inputs(origins.CACHE,checkpoint['conditions'],origins.norm)
    rows=cache['training'].head(8);week=int(rows.week.iloc[0]);assert rows.week.eq(week).all()
    raw=pd.read_csv(origins.RAW/f'input_2023_w{week:02d}.csv', usecols=origins.KEYS+['player_to_predict','player_role','play_direction','num_frames_output','x','y'])
    obs={k:origins.observation_fields(cache['data'][k]) for k in rows.game_play_id};del cache
    plays=[p for p in origins.make_plays(raw,rows,obs,week) if p.eligible]
    assert plays and record['shift']==4
    encoder=origins.SourceEncoder(contract);clean=encoder.inputs(plays,4)
    perturbed=[]
    for p in plays:
        history=p.history.copy();history[:,-4:,:2]+=10.
        perturbed.append(replace(p,history=history))
    dirty=encoder.inputs(perturbed,4)
    assert set(clean)==set(dirty)=={'dynamic','static','player_mask'}
    for name in clean:torch.testing.assert_close(clean[name],dirty[name],rtol=0,atol=0)
    assert not torch.equal(encoder.inputs(plays)['dynamic'],encoder.inputs(perturbed)['dynamic'])
