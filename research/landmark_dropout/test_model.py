import pytest
import torch
from nfl_champion import ChampionModel
from nfl_landmark_dropout import LandmarkDropoutModel, hide_relative_history
from nfl_leading_objectives import leading_objective


def test_mask_scope_and_gradients():
    x=torch.arange(240.).reshape(2,2,6,10).requires_grad_();expected=x.detach().clone();expected[0,:,:,4:8]=0
    z=hide_relative_history(x,torch.tensor([True,False]));torch.testing.assert_close(z,expected);z.sum().backward();g=torch.ones_like(x);g[0,:,:,4:8]=0;torch.testing.assert_close(x.grad,g)
    assert torch.equal(x.detach(),torch.arange(240.).reshape_as(x))
    with pytest.raises(ValueError):hide_relative_history(x,torch.ones(2,2,dtype=torch.bool))


def test_exact_clean_gaussian_parity_and_reproducible_masks():
    kw=dict(hidden_dim=16,heads=2,feature_multiplier=4,decoder_dim=4,layers=1,horizon=6)
    torch.manual_seed(77);ref=ChampionModel(**kw);torch.manual_seed(77);new=LandmarkDropoutModel(landmarks='continuous',**kw)
    b=dict(dynamic=torch.randn(8,3,20,10),static=torch.randn(8,3,12),player_mask=torch.ones(8,3,dtype=torch.bool),target_mask=torch.ones(8,3,6,dtype=torch.bool),target=torch.randn(8,3,6,2),auxiliary_target=torch.randn(8,3,6,4)); b['target_mask'][:,2,3:]=False
    torch.manual_seed(55);v=leading_objective(ref(b),b,kind='gaussian')['loss'];v.backward();rng=torch.get_rng_state()
    torch.manual_seed(55);r=new.training_objective(b,torch.Generator().manual_seed(22));r['loss'].backward();assert torch.equal(rng,torch.get_rng_state()) and torch.equal(v,r['loss']) and r['hidden_play_fraction']==0
    assert ref.state_dict().keys()==new.state_dict().keys();assert all(torch.equal(v,new.state_dict()[k]) for k,v in ref.state_dict().items());assert all(torch.equal(a.grad,c.grad) for a,c in zip(ref.parameters(),new.parameters(),strict=True))
    new.landmarks='intermittent';gen=torch.Generator().manual_seed(22);p=new.training_objective(b,gen)['hidden_play_fraction'];assert p==(torch.rand(8,generator=torch.Generator().manual_seed(22))<.5).float().mean() and 0<p<1
    new.eval();ref.eval();new.load_state_dict(ref.state_dict());assert torch.equal(new(b)['mean'],ref(b)['mean'])
