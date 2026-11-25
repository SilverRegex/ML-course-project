"""Trainer integration checks for observation boundaries and objective families."""

import pytest
import torch

from train_leading import compute_training_objective, validate_training_family


@pytest.mark.parametrize('model,loss,weight,device', [
    ('probabilistic', 'gaussian', 0., 'cpu'),
    ('generative', 'physical_mse', 0., 'cpu'),
    ('geometric', 'gaussian', 0., 'cpu'),
    ('path', 'gaussian', 0., 'cpu'),
    ('champion', 'probabilistic', 0., 'cpu'),
    ('champion', 'physical_mse', .1, 'cpu'),
    ('probabilistic', 'probabilistic', float('nan'), 'cpu'),
    ('generative', 'generative', 0., 'meta'),
])
def test_unsupported_training_recipe_fails_without_cuda_access(model, loss, weight, device, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('Recipe validation must not initialize CUDA')
    monkeypatch.setattr(torch.cuda, 'set_device', forbidden)
    with pytest.raises(ValueError):
        validate_training_family(model, loss, weight, device)


@pytest.mark.parametrize('model,loss,weight', [
    ('dynamic_relations', 'gaussian', 0.),
    ('geometric', 'physical_mse', 0.),
    ('path', 'temporal_huber', 0.),
    ('probabilistic', 'probabilistic', .1),
    ('generative', 'generative', 0.),
    ('engineered', 'gaussian', 0.),
])
def test_supported_training_recipes_are_explicit(model, loss, weight):
    validate_training_family(model, loss, weight, 'cpu')


def batch():
    mask = torch.tensor([[[True, True, False], [False, False, False]]])
    return dict(dynamic=torch.zeros(1, 2, 20, 10), player_mask=torch.ones(1, 2, dtype=torch.bool),
                history_mask=torch.ones(1, 20, dtype=torch.bool), forecast_horizon=torch.tensor([2]),
                requested_player_mask=torch.tensor([[True, False]]), target_mask=mask,
                target=torch.zeros(1, 2, 3, 2), target_mean=torch.tensor([2., -3.]),
                target_std=torch.tensor([2., 4.]), unknown_future=object())


class ObservationOnlyModel(torch.nn.Module):
    horizon = 3

    def __init__(self):
        super().__init__()
        self.offset = torch.nn.Parameter(torch.ones(1, 2, 3, 2))
        self.calls = 0

    def forward(self, inputs):
        assert not {'target', 'target_mask', 'unknown_future'} & inputs.keys()
        assert 'forecast_horizon' in inputs and 'requested_player_mask' in inputs
        self.calls += 1
        return {'mean': self.offset}


def test_common_dispatch_is_observation_only_and_physical_loss_has_correct_units():
    model = ObservationOnlyModel()
    result = compute_training_objective(model, batch(), family='dynamic_relations', kind='physical_mse')
    torch.testing.assert_close(result['loss'], torch.tensor(10.))
    result['loss'].backward()
    assert model.calls == 1
    assert torch.count_nonzero(model.offset.grad[:, 1]) == 0
    assert torch.count_nonzero(model.offset.grad[:, :, 2]) == 0


def test_mismatched_supervision_fails_before_model_forward():
    data = batch()
    data['target_mask'][0, 0, 1] = False
    model = ObservationOnlyModel()
    with pytest.raises(ValueError, match='explicit forecast request'):
        compute_training_objective(model, data, family='engineered', kind='physical_mse')
    assert model.calls == 0


def test_probabilistic_dispatch_uses_physical_mean_mse():
    from nfl_probabilistic import ProbabilisticTrajectoryModel, probabilistic_objective
    data = batch()
    data.update(static=torch.zeros(1, 2, 12), positions=torch.zeros(1, 2, 20, 2),
                velocities=torch.zeros(1, 2, 20, 2), orientation=torch.zeros(1, 2, 20, 2),
                ball=torch.zeros(1, 2))
    model = ProbabilisticTrajectoryModel(hidden_dim=8, horizon=3).eval()
    output = model({key: value for key, value in data.items() if key not in ('target', 'target_mask', 'unknown_future')})
    expected = probabilistic_objective(output, data, mean_mse_weight=.1, mean_mse_space='physical')
    actual = compute_training_objective(model, data, family='probabilistic', kind='probabilistic', mean_mse_weight=.1)
    torch.testing.assert_close(actual['loss'], expected['loss'], rtol=0, atol=0)
    physical = ((output['mean'][data['target_mask']].double() - data['target'][data['target_mask']].double())
                * data['target_std'].double()).square().mean()
    torch.testing.assert_close(actual['mean_mse'], physical, rtol=0, atol=0)


def test_probabilistic_mean_only_control_preserves_encoder_and_decoder():
    from nfl_probabilistic import ProbabilisticTrajectoryModel
    validate_training_family('probabilistic', 'physical_mse', 0., 'cpu')
    data = batch()
    data.update(static=torch.zeros(1, 2, 12), positions=torch.zeros(1, 2, 20, 2),
                velocities=torch.zeros(1, 2, 20, 2), orientation=torch.zeros(1, 2, 20, 2),
                ball=torch.zeros(1, 2))
    model = ProbabilisticTrajectoryModel(hidden_dim=8, horizon=3).eval()
    actual = compute_training_objective(model, data, family='probabilistic', kind='physical_mse')
    actual['loss'].backward()
    assert model.mean_head.weight.grad.abs().sum() > 0
    assert model.raw_variance_head.weight.grad is None


@pytest.mark.parametrize('component', [torch.tensor(float('nan')), torch.ones(2), 'invalid'])
def test_generative_dispatch_checks_every_named_component(component):
    class InvalidObjective(ObservationOnlyModel):
        def training_objective(self, data, generator):
            assert generator is not None
            return {'loss': self.offset.square().mean(), 'transport_loss': component}
    with pytest.raises(FloatingPointError, match='transport_loss'):
        compute_training_objective(InvalidObjective(), batch(), family='generative', kind='generative',
                                   noise_generator=torch.Generator().manual_seed(3))


@pytest.mark.parametrize('kind,beta,auxiliary', [('beta_nll', 0., .8), ('beta_nll', .5, 0.),
                                             ('physical_mse_aux', None, 0.)])
def test_mean_risk_dispatch_matches_standalone_and_has_masked_gradients(kind, beta, auxiliary):
    from nfl_mean_risk import beta_nll_objective, physical_mse_objective

    class RiskModel(ObservationOnlyModel):
        def forward(self, inputs):
            result = super().forward(inputs)
            mean = result['mean']
            return dict(mean=mean, raw_variance=torch.zeros_like(mean),
                        auxiliary_mean=mean.new_zeros(1, 2, 3, 4),
                        auxiliary_raw_variance=mean.new_zeros(1, 2, 3, 4))

    model, data = RiskModel(), batch()
    data.update(auxiliary_target=torch.zeros(1, 2, 3, 4), auxiliary_mask=data['target_mask'])
    result = compute_training_objective(model, data, family='parallel_relations', kind=kind,
                                        beta_nll_beta=beta, auxiliary_nll_weight=auxiliary,
                                        time_decay=0., precision='float32')
    output = model({k: v for k, v in data.items() if k not in ('target', 'target_mask', 'unknown_future')})
    expected = (beta_nll_objective(output, data, beta=beta, auxiliary_weight=auxiliary)
                if kind == 'beta_nll' else physical_mse_objective(output, data, auxiliary_weight=auxiliary))
    assert torch.equal(result['loss'], expected['loss'])
    result['loss'].backward()
    assert not model.offset.grad[~data['target_mask']].any()
    assert model.offset.grad[data['target_mask']].abs().sum() > 0


@pytest.mark.parametrize('model,kind,beta,auxiliary', [
    ('champion', 'beta_nll', None, .8), ('champion', 'beta_nll', 1.1, .8),
    ('champion', 'beta_nll', True, .8), ('champion', 'beta_nll', .5, None),
    ('champion', 'gaussian', .5, None), ('champion', 'gaussian', None, .8),
    ('champion', 'physical_mse_aux', None, -1.), ('path', 'physical_mse_aux', None, .8),
])
def test_mean_risk_invalid_or_unused_coefficients_fail_before_training(model, kind, beta, auxiliary):
    with pytest.raises(ValueError):
        validate_training_family(model, kind, 0., 'cpu', beta, auxiliary)
