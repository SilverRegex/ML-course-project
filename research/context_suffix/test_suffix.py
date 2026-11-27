"""Prove that no post-release coordinates of unrequested players enter supervision."""
from types import SimpleNamespace
from dataclasses import dataclass
import numpy as np
import pytest
import torch

from run import historical_deltas, origin, select_losses


@dataclass
class Fixture:
    motion: np.ndarray
    horizon: int
    release: np.ndarray
    left: bool


@pytest.mark.parametrize('left',[False,True])
def test_forecast_origin_excludes_its_entire_four_frame_suffix(left):
    motion=np.arange(3*13*6,dtype=np.float32).reshape(3,13,6);p=Fixture(motion,6,np.zeros((3,2)),left)
    earlier,valid=origin(p);assert valid and earlier.horizon==10
    poisoned=motion.copy();poisoned[:,-4:]=1e5;new,valid=origin(Fixture(poisoned,6,p.release,left))
    np.testing.assert_array_equal(earlier.motion,new.motion);np.testing.assert_array_equal(earlier.release,new.release)
    assert not np.shares_memory(earlier.motion,p.motion)
    np.testing.assert_array_equal(historical_deltas(motion),motion[:,-4:,:2]-motion[:,-5:-4,:2]);assert origin(Fixture(motion,45,p.release,left))[1] is False


@pytest.mark.parametrize('other',[False,True])
def test_early_supervision_on_real_observed_support_only(other):
    pred=torch.randn(3,48,2,requires_grad=True);requested=torch.tensor([True,False,True]);h=torch.tensor([5,5,2]);prefix=torch.randn(3,4,2);future=torch.full((3,48,2),torch.nan)
    for i in (0,2):future[i,:h[i]]=torch.randn(h[i],2)
    common=torch.tensor([True,True,False]);a,b,rows,short=select_losses(pred,requested,h,prefix,future,common,other)
    expected=[torch.cat((prefix[i],future[i,:h[i]]+prefix[i,-1:])) for i in (0,2)];manual=torch.cat([pred[i,:len(y)]-y for i,y in zip((0,2),expected,strict=True)]).square().mean()
    torch.testing.assert_close(a,manual);i=int(other);torch.testing.assert_close(b,(pred[i,:4]-prefix[i]).square().mean());assert (rows,short)==(15,4)
    (a+b).backward();assert pred.grad.isfinite().all() and (pred.grad[1,4:]==0).all() and (pred.grad[0,9:]==0).all() and (pred.grad[2,6:]==0).all()
