import numpy as np
import torch
from model import HistoryUpdate,end_indices


def test_selection_uses_only_receiver_prior_to_last_twenty():
    v=np.zeros((2,58,6));v[0,21:,0]=np.arange(37);mid,event=end_indices(v,0);assert (mid,event)==(27,24)  # The three-frame chord [21,24] first lies wholly after the change.
    v[1,:,:2]=np.nan;v[0,-20:,:2]=np.nan;assert end_indices(v,0)==(mid,event)
    assert end_indices(np.zeros((1,26,6)),0) is None
    assert end_indices(np.zeros((1,27,6)),0)==(6,6)
    assert end_indices(np.zeros((1,58,6)),0)==(27,37)


def test_inactive_fallback_and_differentiation():
    torch.manual_seed(37);net=HistoryUpdate();now=torch.randn(2,3,256);old=torch.randn_like(now);active=torch.tensor([[1,1,0],[1,0,0]],dtype=torch.bool);ok=torch.tensor([True,False]);assert torch.equal(net(now,old,ok,active),now)
    with torch.no_grad():net.up[-1].weight.normal_(0,.025)
    old=old.masked_fill(~(ok[:,None]&active)[...,None],torch.nan).requires_grad_();res=net(now,old,ok,active);mask=ok[:,None]&active;assert torch.equal(res[~mask],now[~mask]) and (res[mask]-now[mask]).abs().max()<=.250001;res.square().sum().backward();assert torch.isfinite(old.grad).all() and not old.grad[~mask].any() and old.grad[mask].abs().sum()>0
