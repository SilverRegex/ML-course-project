"""Meaningful numerical and padding regressions for new objective dispatch."""

import math

import pytest
import torch

from nfl_leading_objectives import leading_objective
from nfl_losses import trajectory_loss


def fixture():
    target = torch.zeros(1, 2, 3, 2)
    mask = torch.tensor([[[True, True, True], [False, False, False]]])
    target[:, 1] = torch.nan
    prediction = torch.ones_like(target, requires_grad=True)
    batch = {'target': target, 'target_mask': mask,
             'target_mean': torch.tensor([2., -3.]),
             'target_std': torch.tensor([2., 4.]),
             'auxiliary_target': torch.zeros(1, 2, 3, 4)}
    output = {'mean': prediction, 'raw_variance': torch.zeros_like(target),
              'auxiliary_mean': torch.ones(1, 2, 3, 4),
              'auxiliary_raw_variance': torch.zeros(1, 2, 3, 4)}
    return output, batch


def test_gaussian_preserves_completed_common_recipe():
    output, batch = fixture()
    actual = leading_objective(output, batch, kind='gaussian')['loss']
    torch.testing.assert_close(actual, 0.2 * trajectory_loss(output, batch, auxiliary_weight=4.))


def test_temporal_huber_restores_anisotropic_yards_and_weights_once():
    output, batch = fixture()
    loss = leading_objective(output, batch, kind='temporal_huber', time_decay=.03)['loss']
    # Errors 2 and 4 yards, delta .5: penalties .875 and 1.875.
    expected = (0.875 + 1.875) * sum(math.exp(-.03 * t) for t in range(3)) / 6
    torch.testing.assert_close(loss, loss.new_tensor(expected))
    loss.backward()
    assert torch.isfinite(output['mean'].grad).all()
    assert torch.count_nonzero(output['mean'].grad[:, 1]) == 0


def test_temporal_huber_accepts_mixed_precision_heads():
    output, batch = fixture()
    output['mean'] = output['mean'].detach().half().requires_grad_()
    loss = leading_objective(output, batch, kind='temporal_huber')['loss']
    assert loss.dtype == torch.float32 and torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(output['mean'].grad).all()


def test_physical_mse_matches_raw_coordinate_squared_error_and_padding():
    output, batch = fixture()
    loss = leading_objective(output, batch, kind='physical_mse')['loss']
    # Same source-normalized unit error becomes [2,4] yards.
    torch.testing.assert_close(loss, loss.new_tensor((2 ** 2 + 4 ** 2) / 2))
    loss.backward()
    assert torch.count_nonzero(output['mean'].grad[:, 1]) == 0


@pytest.mark.parametrize('kwargs', [{'kind': 'unknown'}, {'delta_yards': 0},
                                   {'time_decay': -1}, {'delta_yards': float('nan')}])
def test_invalid_objective_conditions_fail(kwargs):
    output, batch = fixture()
    with pytest.raises(ValueError):
        leading_objective(output, batch, **kwargs)
