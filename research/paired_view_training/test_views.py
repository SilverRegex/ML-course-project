"""Check the paired objective, restoration of physical displacements and absent-label masking."""
import torch

from fit import batch_terms, common, terms


def test_midpoint_identity_and_two_sided_gradient():
    native = torch.tensor([[2., 4.], [3., -1.]], requires_grad=True)
    restored = torch.tensor([[5., -2.], [1., 2.]], requires_grad=True)
    truth = torch.tensor([[1., 7.], [0., 1.]])
    native_loss, other_loss, disagreement = terms(native, restored, truth)
    midpoint_error = ((native+restored)/2-truth).square().mean()
    torch.testing.assert_close(.5*(native_loss+other_loss), midpoint_error+.25*disagreement)
    first, second = torch.autograd.grad(.25*disagreement, (native, restored))
    torch.testing.assert_close(first, .5*(native-restored)/native.numel())
    torch.testing.assert_close(second, -first)


def test_restore_after_denormalizing_excludes_unrequested_and_trailing_targets(monkeypatch):
    choose = torch.tensor([[True, False], [True, True]])
    horizons = torch.tensor([1, 2])
    valid = choose[:, :, None] & (torch.arange(48) < horizons[:, None, None])
    truth = torch.full((2, 2, 48, 2), float('nan'))
    truth[valid] = torch.arange(10).reshape(5, 2).float()-3
    center, scale = torch.tensor([2., -3.]), torch.tensor([2., 4.])
    reflection = torch.tensor([1., -1.])
    features = torch.stack(((truth-center)/scale, (truth*reflection-center)/scale)).flatten(-2)
    def echo(_model, hidden, active, requested):
        assert torch.all(active[requested])
        return hidden[requested].reshape(-1, 48, 2)
    monkeypatch.setattr(common, 'predict_packed', echo)
    data = (features, torch.ones_like(choose), choose, horizons, truth)
    values, count = batch_terms(None, data, torch.tensor([1, 0]), center, scale, torch.arange(48), reflection)
    assert count == 5
    torch.testing.assert_close(values, torch.zeros(3))
