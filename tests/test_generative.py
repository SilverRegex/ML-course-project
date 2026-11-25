"""Bounded CPU checks and opt-in remote CUDA checks; no score evidence."""

from collections.abc import Mapping
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import tempfile

import pytest
import torch
from torch import nn

from nfl_exploration_common import ObservedPlayEncoder, request_mask
from nfl_generative import GenerativeTrajectoryModel, ddim_step, training_objective


ALGORITHMS = ('flow_matching', 'diffusion')
PLAYER_FIELDS = ('dynamic', 'static', 'positions', 'velocities', 'orientation',
                 'raw_motion', 'player_mask', 'requested_player_mask', 'target', 'target_mask')


def generator(seed=31):
    return torch.Generator(device='cpu').manual_seed(seed)


@pytest.fixture(scope='module', autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def checkpoint_directory():
    # Independent of pytest's caller-chosen basetemp, with all checkpoints kept
    # in this worker's workspace. No global tmp_path directory is instantiated.
    root = Path(__file__).resolve().parents[1] / 'tests/.tmp/implementation_generative'
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root, prefix='checkpoint_') as directory:
        yield Path(directory)


@pytest.fixture(autouse=True)
def isolated_cpu_initialization():
    previous = torch.get_rng_state()
    torch.set_rng_state(generator(57).get_state())
    yield
    torch.set_rng_state(previous)


@pytest.fixture
def batch():
    g = generator(7)
    def normal(*shape):
        return torch.randn(shape, generator=g)
    data = {'dynamic': normal(2, 4, 20, 10), 'static': normal(2, 4, 12),
            'player_mask': torch.tensor([[True, True, False, True], [True, False, True, True]]),
            'history_mask': torch.arange(20)[None] >= torch.tensor([[12], [17]]),
            'positions': normal(2, 4, 20, 2), 'velocities': normal(2, 4, 20, 2),
            'orientation': normal(2, 4, 20, 2), 'raw_motion': normal(2, 4, 20, 6),
            'ball': torch.tensor([[50., 30.], [45., 15.]]),
            'target_mean': torch.tensor([0.7, -1.3]), 'target_std': torch.tensor([2., 5.]),
            'forecast_horizon': torch.tensor([5, 3]),
            'requested_player_mask': torch.tensor([[True, False, False, True], [False, False, True, False]])}
    data['target_mask'] = request_mask(data, 7)
    data['target'] = normal(2, 4, 7, 2)
    return data


def clone(batch):
    return {name: value.clone() for name, value in batch.items()}


def model(algorithm='flow_matching', **overrides):
    config = dict(hidden_dim=16, horizon=7, algorithm=algorithm, sample_count=3,
                  sampling_steps=4, diffusion_steps=16, beta_start=0.01, beta_end=0.08,
                  transport_depth=1)
    config.update(overrides)
    return GenerativeTrajectoryModel(**config)


def noise(batch, count=3):
    return torch.randn((count, 2, 4, 7, 2), generator=generator(23))


class ConstantTransport(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value
        self.calls = []

    def forward(self, noisy_path, context, physical_time, transport_time,
                valid_mask, forecast_duration):
        self.calls.append({'path': noisy_path.detach().clone(), 'physical': physical_time.clone(),
                           'transport': transport_time.clone(), 'valid': valid_mask.clone(),
                           'duration': forecast_duration.clone()})
        return torch.ones_like(noisy_path) * self.value


class LinearTransport(nn.Module):
    def forward(self, noisy_path, **kwargs):
        return noisy_path


class LabelForbidden(Mapping):
    def __init__(self, data):
        self.data = data

    def __getitem__(self, name):
        if name in ('target', 'target_mask', 'auxiliary_target'):
            raise AssertionError(f'Sampling accessed forbidden label: {name}')
        return self.data[name]

    def __iter__(self):
        return iter(self.data)

    def __len__(self):
        return len(self.data)


@pytest.mark.parametrize('algorithm', ALGORITHMS)
def test_default_size_factory_and_common_shapes(batch, algorithm):
    default = GenerativeTrajectoryModel(algorithm=algorithm)
    assert isinstance(default.encoder, ObservedPlayEncoder)
    assert sum(parameter.numel() for parameter in default.parameters()) <= 2_000_000
    small = model(algorithm)
    output = small(LabelForbidden(batch))
    valid = batch['target_mask']
    assert tuple(output) == ('mean', 'raw_variance', 'auxiliary_mean', 'auxiliary_raw_variance')
    for name, value in output.items():
        assert value.shape == (2, 4, 7, 4 if name.startswith('auxiliary') else 2)
        assert torch.isfinite(value).all()
        assert torch.count_nonzero(value[~valid]) == 0
        if name in small.dummy_output_fields:
            assert torch.count_nonzero(value) == 0
    assert not output['mean'].requires_grad


def test_constant_flow_exact_integration_physical_clock_and_no_input_mutation(batch):
    small = model(frame_seconds=0.2)
    small.transport = ConstantTransport(torch.tensor([0.4, -0.7]))
    initial = noise(batch)
    snapshot = initial.clone()
    actual = small.sample(LabelForbidden(batch), initial_noise=initial, steps=5)
    valid = batch['target_mask'][None, ..., None]
    expected = (initial + torch.tensor([0.4, -0.7])).masked_fill(~valid, 0)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(initial, snapshot, rtol=0, atol=0)
    for index, call in enumerate(small.transport.calls):
        torch.testing.assert_close(call['transport'], torch.full((6,), index / 5))
        torch.testing.assert_close(call['physical'], torch.arange(1, 8) * 0.2)
        torch.testing.assert_close(call['duration'], torch.tensor([1., 0.6]).repeat(3))
        assert torch.count_nonzero(call['path'][~call['valid']]) == 0
    assert not torch.equal(small.transport.calls[0]['physical'][:6],
                           small.transport.calls[0]['transport'])


def test_linear_flow_euler_formula_and_numerical_convergence(batch):
    small = model()
    small.transport = LinearTransport()
    initial = noise(batch)
    mask = batch['target_mask'][None, ..., None]
    errors = []
    for steps in (1, 4, 32):
        actual = small.sample(batch, steps=steps, initial_noise=initial)
        torch.testing.assert_close(actual, (initial * (1 + 1 / steps) ** steps).masked_fill(~mask, 0))
        exact = (initial * math.e).masked_fill(~mask, 0)
        errors.append(float((actual - exact).square().sum()))
    assert errors[0] > errors[1] > errors[2]


def test_exact_beta_cumulative_schedule_and_ddim_identity():
    small = model('diffusion', diffusion_steps=4, sampling_steps=4, beta_start=0.1, beta_end=0.4)
    betas = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float64)
    alpha = torch.tensor([1., 0.9, 0.72, 0.504, 0.3024], dtype=torch.float64)
    torch.testing.assert_close(small.diffusion_betas, betas, rtol=0, atol=1e-16)
    torch.testing.assert_close(small.diffusion_alpha_bar, alpha, rtol=0, atol=2e-16)
    truth = torch.tensor([[-2., 3.], [4., -1.]], dtype=torch.float64)
    epsilon = torch.tensor([[0.7, -0.4], [-0.3, 0.9]], dtype=torch.float64)
    noisy = alpha[4].sqrt() * truth + (1 - alpha[4]).sqrt() * epsilon
    same = ddim_step(noisy, epsilon, alpha[4], alpha[4])
    torch.testing.assert_close(same, noisy, rtol=1e-14, atol=1e-14)
    for current, previous in ((4, 2), (2, 1), (1, 0)):
        noisy = ddim_step(noisy, epsilon, alpha[current], alpha[previous])
        expected = alpha[previous].sqrt() * truth + (1 - alpha[previous]).sqrt() * epsilon
        torch.testing.assert_close(noisy, expected, rtol=1e-14, atol=1e-14)
    torch.testing.assert_close(noisy, truth, rtol=1e-14, atol=1e-14)


def test_diffusion_oracle_sampler_skipped_schedule_and_endpoint(batch):
    small = model('diffusion', diffusion_steps=10, sampling_steps=4)
    expected = batch['target'].masked_fill(~batch['target_mask'][..., None], 0)
    class Oracle(nn.Module):
        def __init__(self):
            super().__init__()
            self.times = []

        def forward(self, noisy_path, transport_time, **kwargs):
            index = (transport_time * 10).round().long()
            self.times.append(index.clone())
            alpha = small.diffusion_alpha_bar[index].float()[:, None, None, None]
            target = expected.repeat(3, 1, 1, 1)
            return (noisy_path - alpha.sqrt() * target) / (1 - alpha).sqrt()
    oracle = Oracle()
    small.transport = oracle
    actual = small.sample(batch, initial_noise=noise(batch))
    torch.testing.assert_close(actual, expected[None].expand_as(actual), atol=1e-6, rtol=1e-6)
    assert [int(time[0]) for time in oracle.times] == [10, 8, 5, 2]


@pytest.mark.parametrize('algorithm', ALGORITHMS)
def test_exact_training_noise_time_transform_and_masked_mse(batch, algorithm):
    small = model(algorithm)
    small.transport = ConstantTransport(0.25)
    valid = batch['target_mask']
    expected_generator = generator(43)
    # Independent analytic replay of the declared draw order, not a network
    # self-comparison. Anisotropic scales/nonzero center must not be applied again.
    epsilon = torch.zeros_like(batch['target'])
    epsilon[valid] = torch.randn((int(valid.sum()), 2), generator=expected_generator)
    truth = batch['target'].masked_fill(~valid[..., None], 0)
    if algorithm == 'flow_matching':
        time = torch.rand((2,), generator=expected_generator)
        s = time[:, None, None, None]
        noisy = (1 - s) * epsilon + s * truth
        desired = truth - epsilon
        key = 'flow_matching_loss'
    else:
        index = torch.randint(1, 17, (2,), generator=expected_generator)
        alpha = torch.tensor([math.prod(1 - (0.01 + k * 0.07 / 15) for k in range(int(i)))
                              for i in index], dtype=torch.float32)[:, None, None, None]
        time = index.float() / 16
        noisy = alpha.sqrt() * truth + (1 - alpha).sqrt() * epsilon
        desired = epsilon
        key = 'diffusion_loss'
    actual_generator = generator(43)
    output = training_objective(small, batch, generator=actual_generator)
    torch.testing.assert_close(small.transport.calls[0]['path'], noisy)
    torch.testing.assert_close(small.transport.calls[0]['transport'], time)
    torch.testing.assert_close(output['loss'], (0.25 - desired[valid]).square().mean())
    torch.testing.assert_close(output[key], output['loss'], rtol=0, atol=0)
    assert torch.equal(actual_generator.get_state(), expected_generator.get_state())


@pytest.mark.parametrize('algorithm', ALGORITHMS)
def test_isolated_rng_deterministic_forward_sample_loss_and_resume(batch, algorithm):
    small = model(algorithm).train()
    global_state = torch.get_rng_state().clone()
    actual = small.sample(LabelForbidden(batch), generator=generator(91))
    repeated = small.sample(LabelForbidden(batch), generator=generator(91))
    torch.testing.assert_close(actual, repeated, rtol=0, atol=0)
    expected_mean = small.sample(batch, generator=generator(0)).mean(0)
    for _ in range(2):
        torch.testing.assert_close(small(batch)['mean'], expected_mean, rtol=0, atol=0)
    first = small.training_objective(batch, generator=generator(29))['loss']
    second = small.training_objective(batch, generator=generator(29))['loss']
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    live = generator(17)
    small.sample(batch, generator=live)
    saved = live.get_state().clone()
    continuation = small.sample(batch, generator=live)
    restored = generator(0).set_state(saved)
    torch.testing.assert_close(small.sample(batch, generator=restored), continuation, rtol=0, atol=0)
    assert torch.equal(global_state, torch.get_rng_state())
    assert not torch.equal(actual, small.sample(batch, generator=generator(92)))


@pytest.mark.parametrize('algorithm', ALGORITHMS)
def test_no_global_rng_draw_with_provided_initial_noise(batch, algorithm):
    small = model(algorithm)
    initial = noise(batch)
    state = torch.get_rng_state().clone()
    small.sample(batch, initial_noise=initial)
    assert torch.equal(state, torch.get_rng_state())


@pytest.mark.parametrize('algorithm', ALGORITHMS)
def test_mean_formula_and_analytic_quadrature_convergence(batch, algorithm):
    small = model(algorithm)
    small.transport = ConstantTransport(torch.tensor([0.5, -0.2])) if algorithm == 'flow_matching' else ConstantTransport(0.)
    initial = noise(batch, count=5)
    samples = small.sample(batch, num_samples=5, initial_noise=initial)
    mean = small.predict_mean(batch, num_samples=5, initial_noise=initial)
    torch.testing.assert_close(mean, samples.sum(0) / 5, rtol=0, atol=0)
    # Deterministic paired quadrature, not a Monte Carlo performance claim.
    # The antithetic pair integrates the mean of these affine analytic fixtures.
    one = initial[:1]
    pair = torch.cat((one, -one), 0)
    paired = small.predict_mean(batch, num_samples=2, initial_noise=pair)
    if algorithm == 'flow_matching':
        exact = torch.zeros_like(mean) + torch.tensor([0.5, -0.2])
    else:
        exact = torch.zeros_like(mean)
    exact = exact.masked_fill(~batch['target_mask'][..., None], 0)
    torch.testing.assert_close(paired, exact, atol=3e-7, rtol=1e-6)
    assert (mean - exact).square().sum() > (paired - exact).square().sum()


@pytest.mark.parametrize('algorithm', ALGORITHMS)
def test_permutation_equivariance_with_corresponding_initial_noise(batch, algorithm):
    small = model(algorithm)
    perm = torch.tensor([2, 3, 0, 1])
    permuted = clone(batch)
    for name in PLAYER_FIELDS:
        permuted[name] = batch[name][:, perm]
    initial = noise(batch)
    expected = small.sample(batch, initial_noise=initial)
    actual = small.sample(permuted, initial_noise=initial[:, :, perm])
    torch.testing.assert_close(actual, expected[:, :, perm], atol=3e-6, rtol=1e-5)


@pytest.mark.parametrize('algorithm', ALGORITHMS)
def test_poisoned_padding_and_labels_cannot_change_sampling_or_loss(batch, algorithm):
    small = model(algorithm)
    poisoned = clone(batch)
    observed = batch['player_mask'][..., None] & batch['history_mask'][:, None]
    for name in ('dynamic', 'positions', 'velocities', 'orientation', 'raw_motion'):
        poisoned[name].masked_fill_(~observed[..., None], float('nan'))
    poisoned['static'].masked_fill_(~batch['player_mask'][..., None], float('inf'))
    poisoned['target'].masked_fill_(~batch['target_mask'][..., None], float('nan'))
    initial = noise(batch)
    poisoned_noise = initial.masked_fill(~batch['target_mask'][None, ..., None], float('nan'))
    expected = small.sample(batch, initial_noise=initial)
    torch.testing.assert_close(small.sample(poisoned, initial_noise=poisoned_noise), expected, rtol=0, atol=0)
    torch.testing.assert_close(small.training_objective(batch, generator=generator())['loss'],
                               small.training_objective(poisoned, generator=generator())['loss'], rtol=0, atol=0)
    poisoned['target'][:] = float('nan')
    poisoned['target_mask'][:] = False
    torch.testing.assert_close(small.sample(LabelForbidden(poisoned), initial_noise=initial), expected, rtol=0, atol=0)


@pytest.mark.parametrize('algorithm', ALGORITHMS)
def test_masked_label_and_history_gradients_exactly_zero_and_valid_gradients_nonzero(batch, algorithm):
    small = model(algorithm)
    data = clone(batch)
    observed = data['player_mask'][..., None] & data['history_mask'][:, None]
    data['dynamic'] = data['dynamic'].masked_fill(~observed[..., None], float('nan')).requires_grad_()
    data['static'] = data['static'].masked_fill(~data['player_mask'][..., None], float('nan')).requires_grad_()
    data['target'] = data['target'].masked_fill(~data['target_mask'][..., None], float('nan')).requires_grad_()
    small.training_objective(data, generator=generator())['loss'].backward()
    assert torch.count_nonzero(data['target'].grad[~data['target_mask']]) == 0
    assert data['target'].grad[data['target_mask']].abs().sum() > 0
    assert torch.count_nonzero(data['dynamic'].grad[~observed]) == 0
    assert torch.count_nonzero(data['static'].grad[~data['player_mask']]) == 0
    # Unlabelled observed players still contribute through context attention.
    context_only = data['player_mask'] & ~data['requested_player_mask']
    assert data['static'].grad[context_only].abs().sum() > 0
    for parameter in small.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


@pytest.mark.parametrize('algorithm', ALGORITHMS)
def test_unlabelled_observed_players_are_context_counterexample(batch, algorithm):
    small = model(algorithm)
    changed = clone(batch)
    context_only = changed['player_mask'] & ~changed['requested_player_mask']
    changed['static'][context_only] += torch.arange(12).float() * 0.3
    initial = noise(batch)
    baseline = small.sample(batch, initial_noise=initial)
    different = small.sample(changed, initial_noise=initial)
    assert not torch.allclose(baseline, different)
    assert torch.count_nonzero(different[:, ~batch['target_mask']]) == 0


@pytest.mark.parametrize('algorithm', ALGORITHMS)
@pytest.mark.parametrize('case', ('missing_player', 'extra_player', 'short_suffix', 'dtype'))
def test_request_target_agreement_failure_before_rng_draw(batch, algorithm, case):
    small = model(algorithm)
    data = clone(batch)
    if case == 'missing_player':
        data['target_mask'][0, 0] = False
    elif case == 'extra_player':
        data['target_mask'][0, 1, :5] = True
    elif case == 'short_suffix':
        data['target_mask'][0, 0, 4] = False
    else:
        data['target_mask'] = data['target_mask'].float()
    g = generator()
    state = g.get_state().clone()
    with pytest.raises(ValueError, match='exactly match target_mask'):
        small.training_objective(data, generator=g)
    assert torch.equal(g.get_state(), state)


@pytest.mark.parametrize('algorithm', ALGORITHMS)
@pytest.mark.parametrize('case', ('missing_horizon', 'missing_players', 'empty_players', 'inactive_player',
                                  'zero_horizon', 'excess_horizon', 'noninteger_horizon', 'no_history'))
def test_invalid_or_empty_request_raises(batch, algorithm, case):
    small = model(algorithm)
    data = clone(batch)
    if case == 'missing_horizon':
        del data['forecast_horizon']
    elif case == 'missing_players':
        del data['requested_player_mask']
    elif case == 'empty_players':
        data['requested_player_mask'][1] = False
    elif case == 'inactive_player':
        data['requested_player_mask'][0, 2] = True
    elif case == 'zero_horizon':
        data['forecast_horizon'][0] = 0
    elif case == 'excess_horizon':
        data['forecast_horizon'][0] = 8
    elif case == 'noninteger_horizon':
        data['forecast_horizon'] = data['forecast_horizon'].float()
    else:
        data['history_mask'][0] = False
    with pytest.raises(ValueError):
        small.sample(data, generator=generator())


@pytest.mark.parametrize('algorithm', ALGORITHMS)
def test_short_request_suffix_mask_and_poisoned_noise_invariance(batch, algorithm):
    small = model(algorithm)
    shorter = clone(batch)
    shorter['forecast_horizon'][:] = 1
    valid = request_mask(shorter, small.horizon)
    initial = noise(batch)
    poisoned = initial.masked_fill(~valid[None, ..., None], float('inf'))
    actual = small.sample(LabelForbidden(shorter), initial_noise=poisoned)
    expected = small.sample(LabelForbidden(shorter), initial_noise=initial)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.isfinite(actual).all()
    assert torch.count_nonzero(actual[:, ~valid]) == 0


@pytest.mark.parametrize('algorithm', ALGORITHMS)
def test_one_tiny_cpu_optimizer_step_finite_and_updates_parameters(batch, algorithm):
    small = model(algorithm)
    optimizer = torch.optim.SGD(small.parameters(), lr=1e-3, foreach=False, fused=False)
    before = small.transport.output.weight.detach().clone()
    objective = small.training_objective(batch, generator=generator(101))
    assert objective['loss'].ndim == 0 and torch.isfinite(objective['loss'])
    objective['loss'].backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
               for parameter in small.parameters())
    optimizer.step()
    assert not torch.equal(before, small.transport.output.weight)
    assert all(torch.isfinite(parameter).all() for parameter in small.parameters())


@pytest.mark.parametrize('algorithm', ALGORITHMS)
def test_checkpoint_sampler_configuration_seed_and_generator_state_roundtrip(batch, algorithm, checkpoint_directory):
    small = model(algorithm, sample_count=5, sampling_steps=3)
    small.evaluation_seed.fill_(314)
    g = generator(89)
    small.sample(batch, generator=g)
    checkpoint = checkpoint_directory / 'tiny_checkpoint.pt'
    torch.save({'model': small.state_dict(), 'generator': g.get_state()}, checkpoint)
    expected = small.sample(batch, generator=g)
    expected_forward = small(batch)['mean']
    restored = model(algorithm)
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    restored.load_state_dict(payload['model'])
    assert restored.sample_count == 5 and restored.sampling_steps == 3
    assert restored.evaluation_seed.item() == 314
    torch.testing.assert_close(restored(batch)['mean'], expected_forward, rtol=0, atol=0)
    resumed = generator(0).set_state(payload['generator'])
    torch.testing.assert_close(restored.sample(batch, generator=resumed), expected, rtol=0, atol=0)
    other_algorithm = model('diffusion' if algorithm == 'flow_matching' else 'flow_matching')
    with pytest.raises(ValueError, match='configuration mismatch: algorithm'):
        other_algorithm.load_state_dict(payload['model'])


@pytest.mark.parametrize('algorithm', ALGORITHMS)
def test_rng_policy_rejects_missing_or_global_generator(batch, algorithm):
    small = model(algorithm)
    for bad in (None, torch.default_generator):
        with pytest.raises(ValueError, match='isolated'):
            small.sample(batch, generator=bad)
        with pytest.raises(ValueError, match='isolated'):
            small.training_objective(batch, generator=bad)
    with pytest.raises(ValueError, match='not both'):
        small.sample(batch, initial_noise=noise(batch), generator=generator())


@pytest.mark.parametrize('algorithm', ALGORITHMS)
def test_float64_autograd_and_source_units_are_normalized_once(batch, algorithm):
    small = model(algorithm).double()
    data = {name: value.double() if value.is_floating_point() else value.clone()
            for name, value in batch.items()}
    loss = small.training_objective(data, generator=generator())['loss']
    loss.backward()
    assert loss.dtype == torch.float64 and torch.isfinite(loss)
    # A prescribed constant normalized path maps to d = mean + std * z;
    # no source rescaling/centering belongs inside the transport itself.
    small.transport = ConstantTransport(torch.tensor([1., -2.], dtype=torch.float64))
    if algorithm == 'flow_matching':
        initial = torch.zeros((1, 2, 4, 7, 2), dtype=torch.float64)
        normalized = small.predict_mean(data, num_samples=1, initial_noise=initial)
        physical = normalized * data['target_std'] + data['target_mean']
        torch.testing.assert_close(physical[data['target_mask']],
                                   torch.tensor([2.7, -11.3], dtype=torch.float64).expand(int(data['target_mask'].sum()), 2))


@pytest.mark.parametrize('config', ({'algorithm': 'diffusion_forcing'}, {'sample_count': 0},
                                   {'sampling_steps': True}, {'hidden_dim': 15}, {'frame_seconds': 0},
                                   {'beta_start': 0}, {'beta_end': 1}, {'beta_start': 0.3, 'beta_end': 0.2},
                                   {'algorithm': 'diffusion', 'diffusion_steps': 2, 'sampling_steps': 3},
                                   {'beta_start': 1e-12, 'beta_end': 1e-12},
                                   {'beta_start': 0.9, 'beta_end': 0.99}))
def test_invalid_constructor_configuration(config):
    with pytest.raises(ValueError):
        GenerativeTrajectoryModel(**config)


@pytest.mark.parametrize('alpha,previous', ((0., 1.), (0.9, 0.8), (0.8, 1.1), (float('nan'), 1.)))
def test_invalid_ddim_coefficients(alpha, previous):
    with pytest.raises(ValueError, match='DDIM requires'):
        ddim_step(torch.ones(2), torch.ones(2), torch.tensor(alpha), torch.tensor(previous))


@pytest.mark.parametrize('algorithm', ALGORITHMS)
def test_invalid_valid_noise_target_and_dtype_fail_fast(batch, algorithm):
    small = model(algorithm)
    initial = noise(batch)
    initial[0, 0, 0, 0, 0] = float('nan')
    with pytest.raises(ValueError, match='Nonfinite initial noise'):
        small.sample(batch, initial_noise=initial)
    data = clone(batch)
    data['target'][0, 0, 0, 0] = float('inf')
    with pytest.raises(ValueError, match='Nonfinite target'):
        small.training_objective(data, generator=generator())
    data = clone(batch)
    data['dynamic'] = data['dynamic'].double()
    with pytest.raises(ValueError, match='dtype must agree'):
        small.sample(data, generator=generator())
    with pytest.raises(ValueError, match='initial_noise must'):
        small.sample(batch, initial_noise=torch.zeros(1, 2, 4, 7, 2))


def test_mask_is_applied_before_every_step_even_for_poisoned_network_padding(batch):
    small = model()
    class PoisonPadding(ConstantTransport):
        def forward(self, noisy_path, valid_mask, **kwargs):
            result = super().forward(noisy_path=noisy_path, valid_mask=valid_mask, **kwargs)
            return result.masked_fill(~valid_mask[..., None], float('nan'))
    small.transport = PoisonPadding(0.5)
    actual = small.sample(batch, initial_noise=noise(batch))
    assert torch.isfinite(actual).all()
    for call in small.transport.calls:
        assert torch.count_nonzero(call['path'][~call['valid']]) == 0


@pytest.mark.parametrize('algorithm', ALGORITHMS)
def test_appending_poisoned_player_padding_cannot_change_requested_paths(batch, algorithm):
    small = model(algorithm)
    appended = clone(batch)
    for name in PLAYER_FIELDS:
        value = appended[name]
        extra_shape = (value.shape[0], 2, *value.shape[2:])
        fill = False if value.dtype == torch.bool else float('nan')
        appended[name] = torch.cat((value, torch.full(extra_shape, fill, dtype=value.dtype)), 1)
    initial = noise(batch)
    extra_noise = torch.full((3, 2, 2, 7, 2), float('nan'))
    actual = small.sample(appended, initial_noise=torch.cat((initial, extra_noise), 2))
    expected = small.sample(batch, initial_noise=initial)
    torch.testing.assert_close(actual[:, :, :4], expected, rtol=1e-5, atol=3e-6)
    assert torch.count_nonzero(actual[:, :, 4:]) == 0


@pytest.mark.parametrize('algorithm', ALGORITHMS)
def test_request_layout_uses_same_prefix_at_different_model_capacities(batch, algorithm):
    # Model capacity is padding, unlike requested duration, which is known
    # conditioning metadata and may legitimately affect an actual shorter task.
    small = model(algorithm, horizon=7)
    larger = model(algorithm, horizon=9)
    for name, parameter in small.named_parameters():
        dict(larger.named_parameters())[name].data.copy_(parameter.data)
    initial = noise(batch)
    extended = torch.cat((initial, torch.full((3, 2, 4, 2, 2), float('nan'))), 3)
    actual = larger.sample(LabelForbidden(batch), initial_noise=extended)
    expected = small.sample(LabelForbidden(batch), initial_noise=initial)
    torch.testing.assert_close(actual[:, :, :, :7], expected, atol=3e-6, rtol=1e-5)
    assert torch.count_nonzero(actual[:, :, :, 7:]) == 0


@pytest.mark.parametrize('algorithm', ALGORITHMS)
def test_default_22_player_48_frame_grid_bounded_sampling(algorithm):
    small = GenerativeTrajectoryModel(algorithm=algorithm)
    data = {'dynamic': torch.zeros(1, 22, 20, 10), 'static': torch.zeros(1, 22, 12),
            'player_mask': torch.ones(1, 22, dtype=torch.bool),
            'history_mask': torch.ones(1, 20, dtype=torch.bool),
            'positions': torch.zeros(1, 22, 20, 2), 'velocities': torch.zeros(1, 22, 20, 2),
            'orientation': torch.zeros(1, 22, 20, 2), 'ball': torch.zeros(1, 2),
            'target_mean': torch.tensor([0.7, -1.3]), 'target_std': torch.tensor([2., 5.]),
            'forecast_horizon': torch.tensor([48]),
            'requested_player_mask': torch.ones(1, 22, dtype=torch.bool)}
    actual = small.sample(data, num_samples=2, steps=2, generator=generator(73))
    assert actual.shape == (2, 1, 22, 48, 2)
    assert torch.isfinite(actual).all()


@pytest.mark.parametrize('algorithm', ALGORITHMS)
def test_outer_cpu_autocast_cannot_change_transport_precision(batch, algorithm):
    small = model(algorithm)
    expected_loss = small.training_objective(batch, generator=generator(71))['loss']
    expected_samples = small.sample(batch, generator=generator(72))
    with torch.autocast('cpu', dtype=torch.bfloat16):
        actual_loss = small.training_objective(batch, generator=generator(71))['loss']
        actual_samples = small.sample(batch, generator=generator(72))
    assert actual_loss.dtype == actual_samples.dtype == torch.float32
    torch.testing.assert_close(actual_loss, expected_loss, rtol=0, atol=0)
    torch.testing.assert_close(actual_samples, expected_samples, rtol=0, atol=0)


@pytest.mark.parametrize('algorithm', ALGORITHMS)
def test_device_and_low_precision_validation_before_random_draws(batch, algorithm):
    rng = generator(73)
    original_rng = rng.get_state().clone()
    small = model(algorithm)
    data = clone(batch)
    data['ball'] = data['ball'].to('meta')
    with pytest.raises(ValueError, match='metadata must share the model device'):
        small.training_objective(data, generator=rng)
    data = clone(batch)
    data['target'] = data['target'].to('meta')
    with pytest.raises(ValueError, match='model device and dtype'):
        small.training_objective(data, generator=rng)
    data = {name: value.half() if value.is_floating_point() else value.clone()
            for name, value in batch.items()}
    with pytest.raises(ValueError, match='dtype must agree'):
        small.half().training_objective(data, generator=rng)
    assert torch.equal(rng.get_state(), original_rng)


@pytest.mark.parametrize('algorithm', ALGORITHMS)
def test_cpu_execution_never_queries_or_initializes_cuda(batch, algorithm, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('CPU generative execution accessed CUDA')
    for name in ('is_available', 'init', '_lazy_init', 'current_device',
                 'get_rng_state', 'get_rng_state_all'):
        monkeypatch.setattr(torch.cuda, name, forbidden)
    small = model(algorithm)
    small.training_objective(batch, generator=generator())['loss'].backward()
    assert small.sample(LabelForbidden(batch), generator=generator()).device.type == 'cpu'
    assert small(LabelForbidden(batch))['mean'].device.type == 'cpu'


@pytest.fixture(scope='module')
def cuda_device():
    # Never query/init CUDA in ordinary CPU runs. Enable only on authorized
    # SSH host t_a800; the coordinator owns device allocation and deployment.
    if os.environ.get('RUN_GENERATIVE_CUDA_CHECKS') != '1':
        pytest.skip('Remote CUDA acceptance opt-in is disabled')
    assert os.environ.get('CUBLAS_WORKSPACE_CONFIG') in (':4096:8', ':16:8'), (
        'Set CUBLAS_WORKSPACE_CONFIG before CUDA initialization for exact replay')
    assert torch.cuda.is_available(), 'CUDA acceptance was enabled but CUDA is unavailable'
    device = torch.device(os.environ.get('GENERATIVE_CUDA_DEVICE', 'cuda:0'))
    assert device.type == 'cuda'
    device = torch.device('cuda', torch.cuda.current_device() if device.index is None else device.index)
    old = (torch.are_deterministic_algorithms_enabled(),
           torch.is_deterministic_algorithms_warn_only_enabled(),
           torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic,
           torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    original_rng = torch.cuda.get_rng_state(device)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield device
    finally:
        torch.cuda.set_rng_state(original_rng, device)
        torch.use_deterministic_algorithms(old[0], warn_only=old[1])
        torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = old[2:4]
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = old[4:]


@pytest.mark.parametrize('algorithm', ALGORITHMS)
def test_cuda_analytic_transport_cpu_rng_and_device_clocks(batch, algorithm, cuda_device):
    cpu_model = model(algorithm)
    cuda_model = model(algorithm).to(cuda_device)
    cpu_model.transport = ConstantTransport(0.25)
    cuda_model.transport = ConstantTransport(0.25)
    data = {name: value.to(cuda_device) for name, value in batch.items()}
    cpu_rng, cuda_rng = generator(43), generator(43)
    global_cpu = torch.get_rng_state().clone()
    global_cuda = torch.cuda.get_rng_state(cuda_device).clone()
    cpu_loss = cpu_model.training_objective(batch, generator=cpu_rng)['loss']
    cuda_loss = cuda_model.training_objective(data, generator=cuda_rng)['loss']
    torch.testing.assert_close(cuda_loss.cpu(), cpu_loss, rtol=2e-6, atol=2e-6)
    assert torch.equal(cpu_rng.get_state(), cuda_rng.get_state())
    cpu_call, cuda_call = cpu_model.transport.calls[0], cuda_model.transport.calls[0]
    for name in ('path', 'physical', 'transport', 'valid', 'duration'):
        assert cuda_call[name].device == cuda_device
        torch.testing.assert_close(cuda_call[name].cpu(), cpu_call[name], rtol=1e-6, atol=1e-6)
    # Generated initialization must equal the CPU requested-coordinate draw,
    # including its exact padding-independent RNG continuation.
    expected_rng, actual_rng = generator(23), generator(23)
    valid = data['target_mask'][None].expand(3, -1, -1, -1)
    expected_noise = torch.zeros(3, 2, 4, 7, 2)
    expected_noise[valid.cpu()] = torch.randn((int(valid.sum()), 2), generator=expected_rng)
    supplied = cuda_model.sample(LabelForbidden(data), initial_noise=expected_noise.to(cuda_device))
    generated = cuda_model.sample(LabelForbidden(data), generator=actual_rng)
    torch.testing.assert_close(generated, supplied, rtol=0, atol=0)
    assert torch.equal(expected_rng.get_state(), actual_rng.get_state())
    assert torch.count_nonzero(generated[~valid]) == 0
    assert torch.equal(global_cpu, torch.get_rng_state())
    assert torch.equal(global_cuda, torch.cuda.get_rng_state(cuda_device))


@pytest.mark.parametrize('algorithm', ALGORITHMS)
def test_cuda_loss_masks_rng_optimizer_and_sampler_roundtrip(
        batch, algorithm, cuda_device, checkpoint_directory):
    small = model(algorithm, sample_count=5, sampling_steps=3).to(cuda_device)
    small.evaluation_seed.fill_(314)
    data = {name: value.to(cuda_device) for name, value in batch.items()}
    observed = data['player_mask'][..., None] & data['history_mask'][:, None]
    data['dynamic'] = data['dynamic'].masked_fill(~observed[..., None], float('nan')).requires_grad_()
    data['static'] = data['static'].masked_fill(~data['player_mask'][..., None], float('nan')).requires_grad_()
    data['target'] = data['target'].masked_fill(~data['target_mask'][..., None], float('nan')).requires_grad_()
    for name in ('positions', 'velocities', 'orientation', 'raw_motion'):
        data[name].masked_fill_(~observed[..., None], float('nan'))
    optimizer = torch.optim.AdamW(small.parameters(), lr=1e-3, foreach=False, fused=False)
    rng = generator(101)
    global_cpu = torch.get_rng_state().clone()
    global_cuda = torch.cuda.get_rng_state(cuda_device).clone()

    def update(network, opt, draw_rng):
        opt.zero_grad(set_to_none=True)
        for name in ('dynamic', 'static', 'target'):
            data[name].grad = None
        loss = network.training_objective(data, generator=draw_rng)['loss']
        assert loss.device == cuda_device and torch.isfinite(loss)
        loss.backward()
        assert torch.count_nonzero(data['target'].grad[~data['target_mask']]) == 0
        assert torch.count_nonzero(data['dynamic'].grad[~observed]) == 0
        assert torch.count_nonzero(data['static'].grad[~data['player_mask']]) == 0
        assert data['target'].grad[data['target_mask']].abs().sum() > 0
        assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
                   for parameter in network.parameters())
        opt.step()
        return loss.detach()

    before = small.transport.output.weight.detach().clone()
    update(small, optimizer, rng)
    assert not torch.equal(before, small.transport.output.weight)
    expected_forward = small(LabelForbidden(data))['mean']
    initial = noise(batch, count=5).to(cuda_device)
    poisoned = initial.masked_fill(~data['target_mask'][None, ..., None], float('nan'))
    torch.testing.assert_close(small.sample(LabelForbidden(data), initial_noise=poisoned),
                               small.sample(LabelForbidden(data), initial_noise=initial), rtol=0, atol=0)
    checkpoint = checkpoint_directory / 'cuda_continuation.pt'
    torch.save({'model': small.state_dict(), 'optimizer': optimizer.state_dict(),
                'generator': rng.get_state()}, checkpoint)
    expected_loss = update(small, optimizer, rng)
    expected_samples = small.sample(LabelForbidden(data), generator=rng)
    assert torch.equal(global_cpu, torch.get_rng_state())
    assert torch.equal(global_cuda, torch.cuda.get_rng_state(cuda_device))
    # Constructing the restored model uses CPU initialization randomness, which
    # is separate from the caller's checkpointed training/sampling generator.
    restored = model(algorithm).to(cuda_device)
    restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=1e-3, foreach=False, fused=False)
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    restored.load_state_dict(payload['model'])
    restored_optimizer.load_state_dict(payload['optimizer'])
    resumed_rng = generator(0).set_state(payload['generator'])
    assert restored.evaluation_seed.item() == 314
    assert restored.sample_count == 5 and restored.sampling_steps == 3
    torch.testing.assert_close(restored(LabelForbidden(data))['mean'], expected_forward, rtol=0, atol=0)
    torch.testing.assert_close(update(restored, restored_optimizer, resumed_rng), expected_loss, rtol=0, atol=0)
    for actual, expected in zip(restored.parameters(), small.parameters(), strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(restored.sample(LabelForbidden(data), generator=resumed_rng),
                               expected_samples, rtol=0, atol=0)
    assert torch.equal(resumed_rng.get_state(), rng.get_state())
    assert torch.isfinite(expected_samples).all()
    assert torch.count_nonzero(expected_samples[:, ~data['target_mask']]) == 0


@pytest.mark.parametrize('algorithm', ALGORITHMS)
def test_cuda_outer_fp16_autocast_and_device_mismatches(batch, algorithm, cuda_device):
    small = model(algorithm).to(cuda_device)
    data = {name: value.to(cuda_device) for name, value in batch.items()}
    # Values beyond FP16's finite range expose accidental autocast in the path
    # projection; the declared FP32 transport must remain finite and identical.
    initial = torch.full((3, 2, 4, 7, 2), 70000., device=cuda_device)
    expected = small.sample(LabelForbidden(data), initial_noise=initial)
    expected_loss = small.training_objective(data, generator=generator(71))['loss']
    with torch.autocast('cuda', dtype=torch.float16):
        actual = small.sample(LabelForbidden(data), initial_noise=initial)
        actual_loss = small.training_objective(data, generator=generator(71))['loss']
    assert actual.dtype == actual_loss.dtype == torch.float32
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual_loss, expected_loss, rtol=0, atol=0)
    rng = generator(73)
    state = rng.get_state().clone()
    with pytest.raises(ValueError, match='device must agree'):
        small.sample(batch, generator=rng)
    invalid = dict(data, target=batch['target'])
    with pytest.raises(ValueError, match='model device and dtype'):
        small.training_objective(invalid, generator=rng)
    invalid = dict(data, target_mask=batch['target_mask'])
    with pytest.raises(ValueError, match='exactly match target_mask'):
        small.training_objective(invalid, generator=rng)
    invalid = dict(data, forecast_horizon=batch['forecast_horizon'])
    with pytest.raises(ValueError, match='metadata must share the model device'):
        small.sample(invalid, generator=rng)
    with pytest.raises(ValueError, match='model device and dtype'):
        small.sample(data, initial_noise=initial.cpu())
    with pytest.raises(ValueError, match='isolated'):
        small.sample(data, generator=torch.Generator(device=cuda_device).manual_seed(73))
    assert torch.equal(rng.get_state(), state)


@pytest.fixture(scope='module')
def existing_cache():
    """Opt-in integration evidence: checksum-pinned existing training data only."""
    if os.environ.get('RUN_GENERATIVE_CACHE_CHECKS') != '1':
        pytest.skip('Set RUN_GENERATIVE_CACHE_CHECKS=1 for bounded existing-cache checks')
    from nfl_reference_predict import SOURCE, SOURCE_SHA256, _load_reference

    root = Path(__file__).resolve().parents[1]
    cache_path = root / 'data/cache/leading_reference/data.pkl'
    manifest = json.loads(cache_path.with_name('manifest.json').read_text())
    with cache_path.open('rb') as stream:
        cache_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
    assert cache_hash == manifest['cache_sha256'], 'Existing cache checksum mismatch'
    assert manifest['source_sha256'] == SOURCE_SHA256
    with cache_path.open('rb') as stream:
        cache = pickle.load(stream)  # Existing local cache, verified before loading.
    reference, configuration = _load_reference(SOURCE)
    assert json.loads(json.dumps(dict(configuration))) == cache['source_configuration']
    # The same two training plays are used for every mechanism/optimizer. No
    # validation labels or full-season fitting enter these integration checks.
    frame = cache['training'].sort_values('game_play_id', kind='stable').head(2)
    assert len(frame) == 2
    return reference, configuration, frame, cache['data'], cache_hash


@pytest.mark.parametrize('algorithm', ALGORITHMS)
@pytest.mark.parametrize('optimizer_name', ('adamw', 'muon_adamw'))
@pytest.mark.parametrize('augmented', (False, True))
def test_existing_cache_optimizer_and_exact_continuation(
        existing_cache, algorithm, optimizer_name, augmented, checkpoint_directory):
    from nfl_leading_dataset import LeadingPlayDataset, leading_collate
    from nfl_muon import MuonAdamW, make_muon_groups

    reference, configuration, frame, data, cache_hash = existing_cache
    dataset = LeadingPlayDataset(reference, configuration, frame, data,
                                 train=augmented, seed=101)
    dataset.epoch = 3
    cached_batch = leading_collate([dataset[index] for index in range(2)])
    if augmented:
        unaugmented = LeadingPlayDataset(reference, configuration, frame, data, train=False)
        assert not torch.equal(cached_batch['positions'], leading_collate(
            [unaugmented[index] for index in range(2)])['positions'])
    small = model(algorithm, horizon=48, sample_count=2, sampling_steps=2)
    valid = request_mask(cached_batch, 48)
    assert torch.equal(valid, cached_batch['target_mask'])
    assert (cached_batch['player_mask'] & ~cached_batch['requested_player_mask']).any()
    # Source-missing futures remain unsupervised even when explicitly poisoned.
    cached_batch['target'] = cached_batch['target'].masked_fill(
        ~valid[..., None], float('nan')).requires_grad_()

    def make_optimizer(network):
        if optimizer_name == 'adamw':
            return torch.optim.AdamW(network.parameters(), lr=1e-3, weight_decay=1e-4,
                                     foreach=False, fused=False)
        groups = make_muon_groups(network, muon_lr=1e-3, adamw_lr=1e-3,
                                  muon_weight_decay=1e-4, adamw_weight_decay=1e-4,
                                  adamw_module_names=('transport.output',))
        assigned = [id(parameter) for group in groups for parameter in group['params']]
        assert len(assigned) == len(set(assigned)) == len(list(network.parameters()))
        assert {group['use_muon'] for group in groups} == {False, True}
        return MuonAdamW(groups, ns_steps=5, ns_dtype='float32', adjustment='original')

    def update(network, optimizer, rng):
        optimizer.zero_grad(set_to_none=True)
        cached_batch['target'].grad = None
        loss = network.training_objective(cached_batch, generator=rng)['loss']
        assert loss.ndim == 0 and torch.isfinite(loss)
        loss.backward()
        assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
                   for parameter in network.parameters())
        assert torch.count_nonzero(cached_batch['target'].grad[~valid]) == 0
        assert cached_batch['target'].grad[valid].abs().sum() > 0
        optimizer.step()
        assert all(torch.isfinite(parameter).all() for parameter in network.parameters())
        return loss.detach()

    optimizer = make_optimizer(small)
    rng = generator(101)
    before = small.transport.output.weight.detach().clone()
    loss = update(small, optimizer, rng)
    assert not torch.equal(before, small.transport.output.weight)
    checkpoint = checkpoint_directory / 'cached_continuation.pt'
    torch.save({'model': small.state_dict(), 'optimizer': optimizer.state_dict(),
                'generator': rng.get_state()}, checkpoint)
    expected_mean = small(LabelForbidden(cached_batch))['mean']
    expected_loss = update(small, optimizer, rng)
    expected_samples = small.sample(LabelForbidden(cached_batch), generator=rng)

    restored = model(algorithm, horizon=48)
    resumed_optimizer = make_optimizer(restored)
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    restored.load_state_dict(payload['model'])
    resumed_optimizer.load_state_dict(payload['optimizer'])
    resumed_rng = generator(0).set_state(payload['generator'])
    torch.testing.assert_close(restored(LabelForbidden(cached_batch))['mean'],
                               expected_mean, rtol=0, atol=0)
    resumed_loss = update(restored, resumed_optimizer, resumed_rng)
    torch.testing.assert_close(resumed_loss, expected_loss, rtol=0, atol=0)
    for actual, expected in zip(restored.parameters(), small.parameters(), strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(restored.sample(LabelForbidden(cached_batch), generator=resumed_rng),
                               expected_samples, rtol=0, atol=0)
    assert torch.equal(resumed_rng.get_state(), rng.get_state())
    print('GENERATIVE_CACHE_CHECK ' + json.dumps({
        'algorithm': algorithm, 'optimizer': optimizer_name, 'augmented': augmented,
        'dataset_seed': 101, 'dataset_epoch': 3, 'initialization_seed': 57,
        'training_rng_seed': 101, 'cache_sha256': cache_hash,
        'play_ids': frame.game_play_id.tolist(), 'batch': 2, 'players': 22, 'horizon': 48,
        'forecast_horizon': cached_batch['forecast_horizon'].tolist(),
        'observed_history_frames': cached_batch['history_mask'].sum(1).tolist(),
        'requested_players': cached_batch['requested_player_mask'].sum(1).tolist(),
        'valid_player_frames': int(valid.sum()), 'hidden_dim': 16, 'transport_depth': 1,
        'sample_count': 2, 'sampling_steps': 2, 'diffusion_steps': 16,
        'beta_start': 0.01, 'beta_end': 0.08, 'learning_rate': 0.001,
        'weight_decay': 0.0001, 'loss_first_step': float(loss),
        'loss_continuation': float(expected_loss), 'main_steps': 2, 'replayed_steps': 1,
        'exact_parameter_rng_sampler_continuation': True,
        'scope': 'finite CPU integration only; no forecasting-score evidence',
    }, sort_keys=True))
