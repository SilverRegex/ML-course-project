"""CPU tests for the signed physical target correction and its boundary at inference."""
import numpy as np
import pytest
import torch

from train import ChampionModel, OBS, context, packed_mean, roles_and_mask, yard_adjustment


def example():
    rng = torch.Generator().manual_seed(74)
    selected = torch.tensor([[True, False, True, True],[False, True, True, False]])
    role = torch.tensor([[0,2,1,0],[2,0,1,3]])
    static = torch.zeros(2,4,12)
    static[:,:,:4] = torch.nn.functional.one_hot(role,4).float()
    horizons = torch.tensor([3,2])
    mask = selected[:,:,None] & (torch.arange(48)<horizons[:,None,None])
    return dict(static=static,dynamic=torch.randn(2,4,20,10,generator=rng),player_mask=torch.ones(2,4,dtype=torch.bool),
                requested_player_mask=selected,history_mask=torch.ones(2,20,dtype=torch.bool),forecast_horizon=horizons,
                forecast_shift=torch.zeros(2,dtype=torch.long),target_mask=mask,target_std=torch.tensor([2.5,7.5]),
                target=torch.randn(2,4,48,2,generator=rng))


def test_physical_absolute_positions_and_key_alignment():
    b = example()
    # Different slot for the second receiver; even its same-numbered opposing slot is a defender.
    b['static'][1,[1,2]] = b['static'][1,[2,1]]
    _,valid,rx,defenders = roles_and_mask(b)
    target = b['target'].clone()
    frozen = torch.ones(2,48,2)*torch.arange(2.)[:,None,None]
    true_rx = target[rx]
    true_rx[0,0] = torch.tensor([3.,-6.])
    target[rx] = true_rx
    target[~valid] = torch.nan;frozen[~valid[rx]]=torch.nan
    scale = b['target_std']
    adjustment = yard_adjustment(target,scale,valid,rx,defenders,frozen)
    release = torch.arange(16,dtype=torch.float64).reshape(2,4,2)*1.25
    mean = torch.tensor([2.,-.5])
    student = torch.ones_like(target)*.3
    error = (student[valid]-target[valid])*scale+adjustment
    expected = []
    for i,j,t in valid.nonzero().tolist():
        rd = rx[i].nonzero().item()
        real_abs = target[i,j,t].double()*scale+mean+release[i,j]
        pred_abs = student[i,j,t].double()*scale+mean+release[i,j]
        actual_rx = target[i,rd,t].double()*scale+mean+release[i,rd]
        frozen_rx = frozen[i,t].double()*scale+mean+release[i,rd]
        if defenders[i,j]:
            real_abs -= .35*(actual_rx-frozen_rx)
        expected.append(pred_abs-real_abs)
    np.testing.assert_allclose(error,torch.stack(expected),rtol=1e-6,atol=3e-6)
    i,j,_ = valid.nonzero(as_tuple=True)
    assert torch.count_nonzero(adjustment[rx[i,j]])==0
    # Perturb one receiver label; only that play's defenders at this frame should move.
    modified = target.clone();modified[1,1,1,0]+=1
    delta = yard_adjustment(modified,scale,valid,rx,defenders,frozen)-adjustment
    expected_delta = torch.zeros_like(delta)
    p,s,t=valid.nonzero(as_tuple=True)
    expected_delta[(p==1)&defenders[p,s]&(t==1),0]=.35*scale[0]
    torch.testing.assert_close(delta,expected_delta)


@pytest.mark.parametrize('fault',['shift','receiver_gap','duplicate_receiver','missing_receiver'])
def test_rejects_inconsistent_supervision(fault):
    b = example()
    if fault=='shift': b['forecast_shift'][0]=1
    if fault=='receiver_gap': b['target_mask'][0,2,1]=False
    if fault=='duplicate_receiver': b['static'][0,0,:4]=torch.tensor([0,1,0,0])
    if fault=='missing_receiver': b['static'][0,2,:4]=torch.tensor([1,0,0,0])
    with pytest.raises(ValueError):roles_and_mask(b)


def test_teacher_and_student_forecasts_only_consume_observations():
    b = example()
    _,valid,rx,defenders = roles_and_mask(b)
    teacher = ChampionModel().eval().requires_grad_(False)
    seen = []
    teacher.register_forward_pre_hook(lambda module,args:seen.append(set(args[0])))
    obs = {k:b[k] for k in OBS}
    with torch.no_grad():
        clean = teacher(obs)['mean']
        packed = packed_mean(teacher,context(teacher,obs),rx)
        torch.testing.assert_close(packed,clean[rx],atol=1e-5,rtol=0)
        original = yard_adjustment(b['target'],b['target_std'],valid,rx,defenders,packed)
        b['target'][rx] += 13
        changed = yard_adjustment(b['target'],b['target_std'],valid,rx,defenders,packed)
        assert not torch.equal(original,changed)
        torch.testing.assert_close(teacher({k:b[k] for k in OBS})['mean'],clean,atol=0,rtol=0)
    assert seen==[set(OBS),set(OBS)]
