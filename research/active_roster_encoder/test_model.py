from copy import deepcopy

import pytest
import torch

from nfl_champion import ChampionModel
from nfl_leading_objectives import leading_objective
from nfl_active_roster import ActiveRosterChampion


SMALL = dict(hidden_dim=16, feature_multiplier=2, decoder_dim=4, layers=2, heads=2, horizon=7, dropout=0.)


def initialized(model_type, **kwargs):
    torch.manual_seed(23)
    return model_type(**SMALL, **kwargs).double()


def fixture(mask):
    gen = torch.Generator().manual_seed(19)
    targets = mask[:, :, None].expand(-1,-1,7).clone()
    targets[:,1::2] = False
    return dict(dynamic=torch.randn(*mask.shape,20,10,dtype=torch.float64,generator=gen,requires_grad=True),
                static=torch.randn(*mask.shape,12,dtype=torch.float64,generator=gen,requires_grad=True),
                player_mask=mask, target=torch.randn(*mask.shape,7,2,generator=gen),
                auxiliary_target=torch.randn(*mask.shape,7,4,generator=gen), target_mask=targets,
                auxiliary_mask=targets.roll(1, dims=-1))


def wider(batch, extra):
    changed = {}
    for key, value in batch.items():
        pad_values = value.new_full((len(value),extra,*value.shape[2:]), False if value.dtype==torch.bool else float('nan'))
        changed[key] = torch.cat((value.detach(),pad_values),dim=1)
        if key in ('dynamic','static'):
            changed[key][:,:value.shape[1]][~batch['player_mask']] = float('nan')
            changed[key].requires_grad_()
    return changed


def same_gradients_and_buffers(left, right):
    for (name, first),(other, second) in zip(left.named_parameters(),right.named_parameters(),strict=True):
        assert name == other and first.grad is not None and second.grad is not None
        torch.testing.assert_close(first.grad,second.grad,rtol=2e-7,atol=2e-9,msg=lambda message: name+' '+message)
    for (name, first),(other, second) in zip(left.named_buffers(),right.named_buffers(),strict=True):
        assert name == other
        torch.testing.assert_close(first,second,rtol=2e-10,atol=2e-12,msg=lambda message: name+' '+message)


@pytest.mark.parametrize('layout', ['padded','packed'])
def test_native_eval_initialization_and_request_independence(layout):
    mask = torch.tensor([[True,False,True,True], [False,True,True,False]])
    sample = fixture(mask)
    baseline = initialized(ChampionModel).eval()
    model = initialized(ActiveRosterChampion, layout=layout).eval()
    assert list(model.state_dict()) == list(baseline.state_dict())
    for key, value in baseline.state_dict().items():
        assert torch.equal(model.state_dict()[key],value)
    observations = {k:sample[k] for k in ('dynamic','static','player_mask')}
    outputs = model(observations)
    poisoned = dict(observations,target=None,target_mask=None,forecast_horizon=object(),requested_player_mask=object())
    changed = model(poisoned)
    for key, reference in baseline(observations).items():
        torch.testing.assert_close(outputs[key][mask],reference[mask],rtol=1e-10,atol=1e-12)
        assert torch.equal(changed[key],outputs[key])
        if layout == 'packed':
            assert not outputs[key][~mask].any()
        else:
            assert torch.equal(outputs[key],reference)


def test_packed_training_padding_invariance_and_all_bn_populations():
    mask = torch.tensor([[True,False,True,True],[True,True,False,False]])
    sample = fixture(mask)
    changed = wider(sample,3)
    first = initialized(ActiveRosterChampion).train()
    second = deepcopy(first)
    populations = []
    hooks = [m.register_forward_pre_hook(lambda _, args: populations.append(args[0].shape[0]))
             for m in second.modules() if isinstance(m,torch.nn.BatchNorm1d)]
    left = first(sample); right = second(changed)
    for hook in hooks:
        hook.remove()
    assert len(populations) == 17 and set(populations) == {int(mask.sum())}
    for key in left:
        torch.testing.assert_close(left[key][mask], right[key][changed['player_mask']],rtol=2e-10,atol=2e-12)
    for prediction, batch in ((left,sample),(right,changed)):
        leading_objective(prediction,batch,kind='gaussian')['loss'].backward()
    same_gradients_and_buffers(first,second)
    for name in ('dynamic','static'):
        torch.testing.assert_close(sample[name].grad[mask], changed[name].grad[changed['player_mask']],rtol=2e-7,atol=2e-9)
        assert torch.count_nonzero(changed[name].grad[~changed['player_mask']]) == 0


def test_all_active_training_matches_native_loss_gradients_and_buffers():
    mask = torch.ones(2,4,dtype=torch.bool)
    sample = fixture(mask)
    sample['auxiliary_mask'] = sample['target_mask'].clone()
    sample['auxiliary_mask'][:,:,::2] = False
    original = initialized(ChampionModel).train()
    active = initialized(ActiveRosterChampion).train()
    reference = original(sample)
    output = active(sample)
    for key in reference:
        torch.testing.assert_close(output[key],reference[key],rtol=2e-10,atol=2e-12)
    native = initialized(ChampionModel).train()
    packed = initialized(ActiveRosterChampion).train()
    loss = leading_objective(native(sample),sample,kind='gaussian')['loss']
    parts = packed.training_objective(sample)
    torch.testing.assert_close(parts['loss'],loss,rtol=0,atol=0)
    loss.backward(); parts['loss'].backward()
    same_gradients_and_buffers(native,packed)


def test_padded_control_running_statistics_respond_to_realistic_pad_changes():
    mask = torch.tensor([[True,True,False],[True,False,True]])
    sample = fixture(mask)
    other = dict(sample,static=sample['static'].detach().clone())
    other['static'][~mask] += 4
    padded = initialized(ActiveRosterChampion,layout='padded').train()
    twin = deepcopy(padded)
    padded(sample); twin(other)
    assert not torch.equal(padded.feature_stem[1].running_mean,twin.feature_stem[1].running_mean)


def test_singleton_eval_and_train_error_before_buffer_updates():
    item = fixture(torch.tensor([[True,False]]))
    model = initialized(ActiveRosterChampion).eval()
    assert torch.isfinite(model(item)['mean']).all()
    model.train()
    buffers = {k:v.clone() for k,v in model.named_buffers()}
    with pytest.raises(ValueError,match='at least two'):
        model(item)
    assert all(torch.equal(before,dict(model.named_buffers())[k]) for k,before in buffers.items())
    with pytest.raises(ValueError,match='observed player'):
        model(dict(item,player_mask=torch.zeros_like(item['player_mask'])))
