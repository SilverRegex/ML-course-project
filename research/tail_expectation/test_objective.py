"""Analytic checks on the two population objectives, atom signs and the physical scale."""
import numpy as np
import torch

from study import expectation, loss


def test_empirical_bayes_act_and_gradients_at_two_physical_scales():
    # Both tails and exact ties at the thresholds. The two axes have different skew.
    z = np.array([[-8, .5], [-1, 5], [-2, -.5], [0, -4], [3, 1], [6, 9]], dtype='float64')
    c = z.clip(-1, 1).mean(0); pr = np.stack([(z < -1).mean(0), (abs(z) <= 1).mean(0), (z > 1).mean(0)], -1)
    m = np.array([[(-v[v < -1]-1).mean(), (v[v > 1]-1).mean()] for v in z.T])
    natural = np.column_stack([np.arctanh(c), np.log(pr), np.log(np.expm1(m))]); b = torch.tensor([[.25, 2.0]], dtype=torch.float64)
    for arm in ('point_mse', 'conditional_tail'):
        raw = torch.tensor(natural, requires_grad=True); p = raw.expand(len(z), -1, -1); y = torch.from_numpy(z)*b
        torch.testing.assert_close(expectation(p, b)[0], y.mean(0), atol=1e-13, rtol=0)
        grad, = torch.autograd.grad(loss(arm, p, y, b), raw)
        assert grad.abs().max() < 1e-12


def test_no_conditional_magnitude_update_for_an_absent_tail():
    raw = torch.zeros(4, 2, 6, dtype=torch.float64, requires_grad=True); b = torch.ones(4, 1)
    y = torch.tensor([[3., -4.], [0., -1.], [1., 1.], [2., -.2]])
    grad, = torch.autograd.grad(loss('conditional_tail', raw, y, b), raw)
    assert torch.all(grad[:, 0, 4] == 0) and torch.all(grad[:, 1, 5] == 0)
    assert grad[0, 0, 5] < 0 and grad[0, 1, 4] < 0
    assert torch.all(expectation(raw, b) == 0)
