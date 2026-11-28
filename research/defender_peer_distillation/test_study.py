import numpy as np
import torch

from research.defender_peer_distillation.study import choose, losses, common, teacher


def test_pair_distinct_defenders_ties_and_empty():
    roles=np.array(['Targeted Receiver','Defensive Coverage','Defensive Coverage','Passer','Defensive Coverage','Defensive Coverage','Defensive Coverage'])
    ids=np.array([70,99,10,11,80,12,20]);xy=np.column_stack(([0,2,-2,0,-1,1,3],np.zeros(7)))
    a,b=choose(ids,roles,3,xy,np.zeros(2));assert ids[a].tolist()==[10,99] and ids[b].tolist()==[12,80]
    assert all(len(v)==0 for v in choose(ids,roles,1,xy,np.zeros(2)))


def test_masked_and_empty_pseudo_loss():
    p=torch.ones(2,3,2,requires_grad=True);y=torch.full_like(p,float('nan'));t=y.clone();r=torch.zeros(2,3,dtype=torch.bool);u=r.clone();r[0,0]=True;u[1,:2]=True;y[r]=2.;t[u]=3.
    l=losses(p,y,t,r,u);torch.testing.assert_close(l,torch.tensor(1.6));l.backward();assert p.grad.isfinite().all() and p.grad[~(r|u)].eq(0).all()
    torch.testing.assert_close(losses(p,y,t,r,torch.zeros_like(u)),torch.tensor(.8))


def test_checkpoint_roles_and_packing():
    student,norm=common.gaussian();mentor=teacher(norm);assert all(not p.requires_grad for p in mentor.parameters());g=torch.Generator().manual_seed(1);b=dict(dynamic=torch.randn(2,5,20,10,generator=g),static=torch.randn(2,5,12,generator=g),player_mask=torch.tensor([[True,True,True,False,False],[True,True,True,True,True]]));sel=b['player_mask']
    with torch.no_grad():
        for model in (student,mentor):torch.testing.assert_close(common.predict_packed(model,common.frozen_features(model,b),sel,sel),model(b)['mean'][sel],rtol=1e-5,atol=1e-5)
