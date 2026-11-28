from types import SimpleNamespace
import numpy as np
import torch
from research.basketball_group_prior.screen import assemble,models,encode


def test_nba_slots_history_proxy_and_roster_fallback():
    roles=['Targeted Receiver']+['Other Route Runner']*4+['Passer']+['Defensive Coverage']*5;motion=np.zeros((11,20,6),dtype=np.float32);motion[:,:,0]=np.arange(11)[:,None];motion[:,:,1]=np.arange(20)[None,:];p=SimpleNamespace(roles=np.array(roles),ids=np.arange(11),targets=1,horizon=8,ball=np.ones(2),motion=motion);(scene,slots),_=assemble(p);assert slots.tolist()==[0,1,2,3,4,6,7,8,9,10];np.testing.assert_allclose(scene[0,:,1],np.asarray([-16,-12,-8,-4,0])*.9144+7.5,rtol=1e-6);np.testing.assert_allclose(scene[10,-1],[14.+5*.9144,7.5]);p.motion=motion[:,:16];assert assemble(p)[0] is None


def test_past_encoder_is_deterministic_and_uses_weights():
    nets,receipt=models();x=np.random.default_rng(618).normal(size=(2,11,5,2)).astype('float32');torch.set_num_threads(1)
    with torch.inference_mode():
        a,b=[encode(m,x) for m in nets];same=encode(nets[1],x);alone=encode(nets[1],x[:1]);assert torch.equal(same,b) and b.shape==(2,11,256) and torch.isfinite(b).all() and (a-b).abs().max()>1.e-3;torch.testing.assert_close(alone,b[:1],atol=2.e-4,rtol=2.e-4)
    assert receipt['encoder_tensor_count']>100
