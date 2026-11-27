"""Bounded CPU evidence for mechanisms and contracts; no accuracy evidence."""

import copy
import io

import pytest
import torch
from torch import nn

from nfl_champion_context import ChampionObservationEncoder
from nfl_discovery_generative import (DiscoveryGenerativeModel, training_objective,
                                      zero_origin_basis)
from nfl_exploration_common import observation_inputs, request_mask
from test_engineered import synthetic_batch
from train_champion_reference import ReferenceEma
import train_champion_reference


DIRECTIONS = DiscoveryGenerativeModel.directions
SMALL = dict(hidden_dim=16, horizon=7, heads=4, feature_multiplier=2, layers=1,
             dropout=0., residual_depth=1, basis_dim=3, diffusion_steps=16)


@pytest.fixture(autouse=True)
def isolated_cpu():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(903)
        yield
    torch.set_num_threads(threads)


def model(direction='mean_residual_flow', **changes):
    return DiscoveryGenerativeModel(direction=direction, **(SMALL | changes))


def batch():
    result = synthetic_batch(7)
    result['forecast_shift'] = torch.tensor([0, 7])
    result['target_mask'] = request_mask(result, 7)
    rng = torch.Generator(device='cpu').manual_seed(67)
    result['target'] = torch.randn((2, 4, 7, 2), generator=rng)
    result['target'][~result['target_mask']] = torch.nan
    return result


def rng(seed=44):
    return torch.Generator(device='cpu').manual_seed(seed)


class LabelGuard(dict):
    def __getitem__(self, key):
        if key in ('target', 'target_mask', 'auxiliary_target', 'auxiliary_mask'):
            raise AssertionError(f'label accessed in inference: {key}')
        return super().__getitem__(key)


class ConstantResidual(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value
        self.inputs = []

    def forward(self, noisy, context, mask, seconds, duration, time):
        self.inputs.append((noisy.detach().clone(), time.detach().clone(), seconds.detach().clone()))
        return torch.full_like(noisy, self.value).masked_fill(~mask[..., None], 0)


@pytest.mark.parametrize('direction', DIRECTIONS)
def test_forward_strong_encoder_no_labels_rng_or_sampler(direction):
    m = model(direction).eval()
    b = batch()
    assert isinstance(m.encoder, ChampionObservationEncoder)
    guarded = LabelGuard(b)
    global_state = torch.get_rng_state().clone()
    noise_state = m.get_extra_state()['noise_rng_state'].clone()
    with torch.no_grad():
        expected = m(observation_inputs(b))
        actual = m(guarded)
    for name in actual:
        assert torch.equal(actual[name], expected[name])
        assert torch.isfinite(actual[name]).all()
    assert actual['mean'].shape == (2, 4, 7, 2)
    assert not actual['mean'][~b['target_mask']].any()
    for name in m.dummy_output_fields:
        assert not actual[name].any()
    assert torch.equal(global_state, torch.get_rng_state())
    assert torch.equal(noise_state, m.get_extra_state()['noise_rng_state'])
    # Prediction is independent of generation, not a Monte Carlo mean.
    with torch.no_grad():
        for parameter in m.residual_head.parameters():
            parameter.add_(13)
        assert torch.equal(m(guarded)['mean'], expected['mean'])


@pytest.mark.parametrize('direction', DIRECTIONS)
def test_finite_backward_both_heads_and_source_encoder(direction):
    m = model(direction).train()
    b = batch()
    b['dynamic'].requires_grad_()
    result = training_objective(m, b, generator=rng())
    assert all(v.ndim == 0 and torch.isfinite(v) for v in result.values())
    torch.testing.assert_close(result['loss'], result['mean_mse_yards2'] + .1 * result['residual_training_loss'])
    result['loss'].backward()
    for parameter in (m.mean_head.output.weight, m.residual_head.output.weight,
                      m.encoder.sequence_stem.stem.weight,
                      m.encoder.encoder.layers[0].self_attn.in_proj_weight):
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0
    observed = b['player_mask'][..., None] & b['history_mask'][:, None]
    assert not b['dynamic'].grad[~observed].any()
    assert b['dynamic'].grad[observed].abs().sum() > 0
    for parameter in m.parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all()
    torch.optim.Adam(m.parameters(), lr=1e-3).step()
    assert torch.isfinite(m(observation_inputs(b))['mean']).all()


@pytest.mark.parametrize('direction', DIRECTIONS)
def test_auxiliary_trains_encoder_but_cannot_move_direct_mean_head(direction):
    m = model(direction).eval()
    result = m.training_objective(batch(), rng())
    result['residual_training_loss'].backward()
    assert all(p.grad is None for p in m.mean_head.parameters())
    assert m.encoder.sequence_stem.stem.weight.grad.abs().sum() > 0
    assert m.residual_head.output.weight.grad.abs().sum() > 0


@pytest.mark.parametrize('direction', DIRECTIONS)
def test_exact_physical_mean_loss_unequal_scales_and_masked_labels(direction):
    m = model(direction).eval()
    with torch.no_grad():
        m.mean_head.output.weight.zero_()
        m.mean_head.output.bias.copy_(torch.tensor([3., -2.]))
    b = batch()
    output = m(b)['mean']
    valid = b['target_mask']
    expected_normalized = (torch.tensor([3., -2.]) - b['target_mean']) / b['target_std']
    torch.testing.assert_close(output[valid], expected_normalized.expand(int(valid.sum()), 2))
    physical_target = b['target'][valid] * b['target_std'] + b['target_mean']
    expected_mse = (physical_target - torch.tensor([3., -2.])).square().mean()
    objective = m.training_objective(b, rng())
    torch.testing.assert_close(objective['mean_mse_yards2'], expected_mse)
    clean = copy.deepcopy(b)
    clean['target'][~valid] = 123456.
    other = m.training_objective(clean, rng())
    for name in objective:
        torch.testing.assert_close(other[name], objective[name], rtol=0, atol=0)


@pytest.mark.parametrize('direction', DIRECTIONS)
@pytest.mark.parametrize('issue', ['missing_label', 'extra_label', 'mask_type', 'requested_nan', 'short_label'])
def test_training_rejects_invalid_supervision(direction, issue):
    m, b = model(direction).eval(), batch()
    if issue == 'missing_label':
        b['target_mask'][0, 0, 0] = False
    elif issue == 'extra_label':
        b['target_mask'][0, 1, 0] = True
    elif issue == 'mask_type':
        b['target_mask'] = b['target_mask'].float()
    elif issue == 'requested_nan':
        b['target'][0, 0, 0, 0] = torch.nan
    else:
        b['target'] = b['target'][:, :, :-1]
    with pytest.raises(ValueError):
        m.training_objective(b, rng())


@pytest.mark.parametrize('direction', DIRECTIONS)
def test_cpu_rng_checkpoint_roundtrip_external_override_and_ema(direction, monkeypatch):
    monkeypatch.setattr(train_champion_reference, 'torch', torch, raising=False)
    m, b, external = model(direction).eval(), batch(), rng()
    global_before = torch.get_rng_state().clone()
    external_before = external.get_state().clone()
    m.training_objective(b, external)
    assert not torch.equal(external.get_state(), external_before)
    assert torch.equal(m.get_extra_state()['noise_rng_state'], external.get_state())
    assert torch.equal(torch.get_rng_state(), global_before)
    ema = ReferenceEma(m, decay=.9)
    # Advance RNG after constructing EMA: update must copy sampler metadata.
    m.training_objective(b)
    ema.update(m)
    stream = io.BytesIO()
    torch.save(m.state_dict(), stream)
    stream.seek(0)
    restored = model(direction).eval()
    restored.load_state_dict(torch.load(stream, weights_only=True))
    # Identical grad mode prevents attention fastpath differences between an
    # ordinary model and EMA's requires_grad_(False) parameters.
    with torch.no_grad():
        expected = m.training_objective(b)
        for candidate in (restored, ema.module):
            actual = candidate.training_objective(b)
            for name in expected:
                torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)
    for candidate in (restored, ema.module):
        assert torch.equal(candidate.get_extra_state()['noise_rng_state'], m.get_extra_state()['noise_rng_state'])


@pytest.mark.parametrize('direction', DIRECTIONS)
def test_sampling_centering_replay_and_inference_label_separation(direction):
    m, b = model(direction).eval(), batch()
    guarded = LabelGuard(b)
    state = copy.deepcopy(m.state_dict())
    global_before = torch.get_rng_state().clone()
    samples = m.sample(guarded, num_samples=4, steps=3)
    assert torch.equal(global_before, torch.get_rng_state())
    torch.testing.assert_close(samples.mean(0), m(guarded)['mean'], rtol=1e-5, atol=1e-6)
    assert not samples[:, ~b['target_mask']].any()
    assert samples[:, b['target_mask']].std(0).sum() > 0
    m.load_state_dict(state)
    repeated = m.sample(guarded, num_samples=4, steps=3)
    assert torch.equal(repeated, samples)
    raw = m.sample(guarded, num_samples=4, steps=3, generator=rng(), center=False)
    assert not torch.allclose(raw.mean(0), m(guarded)['mean'])


@pytest.mark.parametrize('direction', ['mean_residual_flow', 'latent_path_flow'])
def test_flow_constant_velocity_exact_euler_and_positive_physical_clock(direction):
    m, b = model(direction).eval(), batch()
    recorder = ConstantResidual(2.)
    m.residual_head = recorder
    prepared = m._prepare(b)
    valid, mask, basis = prepared[1], prepared[4], prepared[-1]
    initial = torch.zeros((2, *mask.shape, 2))
    initial[:, ~mask] = torch.nan
    before = initial.clone()
    actual = m.sample(LabelGuard(b), num_samples=2, steps=3, initial_noise=initial, center=False)
    if basis is None:
        physical_residual = torch.full_like(prepared[3], 10.)
        seconds = torch.arange(1, 8) * .1
        torch.testing.assert_close(recorder.inputs[0][2][0], seconds)
    else:
        physical_residual = torch.einsum('bhk,bpkc->bphc', basis, torch.ones((*mask.shape, 2))) * 10
        torch.testing.assert_close(recorder.inputs[0][2][0], torch.tensor([.7 / 3, 1.4 / 3, .7]))
    expected = ((prepared[3] + physical_residual - b['target_mean']) / b['target_std']).masked_fill(~valid[..., None], 0)
    torch.testing.assert_close(actual, expected[None].expand_as(actual), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(initial, before, equal_nan=True)
    assert len(recorder.inputs) == 6
    torch.testing.assert_close(recorder.inputs[1][1], torch.full((2,), 1 / 3))
    # Changing pass shift never changes the displacement clock or output.
    altered = dict(b, forecast_shift=b['forecast_shift'] + 80)
    shifted = m.sample(altered, num_samples=2, steps=3, initial_noise=initial, center=False)
    assert torch.equal(shifted, actual)


def test_diffusion_declared_schedule_clean_prediction_and_exact_final_step():
    m, b = model('mean_residual_diffusion').eval(), batch()
    alpha = m.diffusion_alpha_bar
    assert alpha[0] == 1 and (alpha[1:] < alpha[:-1]).all() and (alpha > 0).all()
    recorder = ConstantResidual(1.25)
    m.residual_head = recorder
    output = m.sample(b, num_samples=2, steps=4, generator=rng(), center=False)
    mean = m(b)['mean']
    expected = (mean + 1.25 * m.residual_scale_yards / b['target_std']).masked_fill(~b['target_mask'][..., None], 0)
    torch.testing.assert_close(output, expected[None].expand_as(output))
    objective = m.training_objective(b, rng())
    prepared = m._prepare(b)
    valid = b['target_mask']
    residual = ((b['target'][valid] * b['target_std'] + b['target_mean'] - prepared[3][valid]) / 5.)
    torch.testing.assert_close(objective['residual_denoising_loss'], (1.25 - residual).square().mean())
    assert 'residual_flow_matching_loss' not in objective


def test_flow_objective_is_residual_velocity_with_declared_physical_scaling():
    m, b = model().eval(), batch()
    recorder = ConstantResidual(.75)
    m.residual_head = recorder
    prepared = m._prepare(b)
    valid, mask = prepared[1], prepared[4]
    residual = ((b['target'] * b['target_std'] + b['target_mean'] - prepared[3].detach()) / 5.).masked_fill(~valid[..., None], 0)
    generator = rng()
    noise = m._noise(mask, residual.dtype, generator)
    time = torch.rand((2,), generator=generator)
    objective = m.training_objective(b, rng())
    expected = (.75 - (residual - noise))[valid].square().mean()
    torch.testing.assert_close(objective['residual_flow_matching_loss'], expected)
    torch.testing.assert_close(recorder.inputs[0][0], (1 - time[:, None, None, None]) * noise + time[:, None, None, None] * residual)


def test_zero_origin_basis_full_rank_short_requests_projection_and_sharp_path_limit():
    basis = zero_origin_basis(torch.tensor([7, 2, 1]), 7, 3)
    torch.testing.assert_close(basis[1, :2, :2], torch.eye(2))
    torch.testing.assert_close(basis[2, 0], torch.tensor([1., 0., 0.]))
    assert not basis[1, 2:].any() and not basis[1, :, 2:].any()
    # First frame linearly connects to implicit zero origin, no learned offset.
    torch.testing.assert_close(basis[0, 0], torch.tensor([3 / 7, 0., 0.]))
    eye = zero_origin_basis(torch.tensor([7]), 7, 7)
    torch.testing.assert_close(eye[0], torch.eye(7))
    coefficients = torch.tensor([[[[1., 2.], [4., -3.], [2., 1.]]]])
    trajectory = torch.einsum('bhk,bpkc->bphc', basis[:1], coefficients)
    reconstructed = torch.einsum('bkh,bphc->bpkc', torch.linalg.pinv(basis[:1]), trajectory)
    torch.testing.assert_close(reconstructed, coefficients)
    jagged = torch.zeros((1, 1, 7, 2))
    jagged[:, :, 1] = 1
    projection = torch.einsum('bhk,bpkc->bphc', basis[:1], torch.einsum('bkh,bphc->bpkc', torch.linalg.pinv(basis[:1]), jagged))
    assert (projection - jagged).square().mean() > .01


def test_latent_training_projection_respects_short_horizons_and_reports_capacity_loss():
    m, b = model('latent_path_flow').eval(), batch()
    b['forecast_horizon'] = torch.tensor([7, 1])
    b['target_mask'] = request_mask(b, 7)
    objective = m.training_objective(b, rng())
    assert objective['basis_projection_mse_yards2'] > 0
    assert 'latent_flow_matching_loss' in objective
    torch.testing.assert_close(objective['loss'], objective['mean_mse_yards2'] + objective['weighted_residual_loss'])
    # Mean head retains full-frame capacity: projection diagnostic is not a
    # smoothing penalty imposed on the supervised conditional mean.
    assert not objective['basis_projection_mse_yards2'].requires_grad
    assert all(p.grad is None for p in m.mean_head.parameters())


def test_latent_flow_objective_matches_projected_coefficient_velocity():
    m, b = model('latent_path_flow').eval(), batch()
    recorder = ConstantResidual(-.5)
    m.residual_head = recorder
    prepared = m._prepare(b)
    valid, mean, mask, basis = prepared[1], prepared[3], prepared[4], prepared[-1]
    residual = ((b['target'] * b['target_std'] + b['target_mean'] - mean.detach()) / 5.).masked_fill(~valid[..., None], 0)
    coefficients = torch.einsum('bkh,bphc->bpkc', torch.linalg.pinv(basis), residual).masked_fill(~mask[..., None], 0)
    noise = m._noise(mask, residual.dtype, rng())
    objective = m.training_objective(b, rng())
    torch.testing.assert_close(objective['latent_flow_matching_loss'], (-.5 - (coefficients - noise))[mask].square().mean())
    assert recorder.inputs[0][0].shape == (2, 4, 3, 2)
    # The direct mean is still full-resolution, independently of latent rank.
    assert m(b)['mean'].shape == (2, 4, 7, 2)


@pytest.mark.parametrize('direction', DIRECTIONS)
def test_fixed_noise_player_permutation_and_poisoned_padding(direction):
    m, b = model(direction).eval(), batch()
    prepared = m._prepare(b)
    mask = prepared[4]
    initial = m._noise(mask[None].expand(2, *mask.shape), torch.float32, rng())
    samples = m.sample(b, num_samples=2, steps=2, initial_noise=initial, center=False)
    observed = b['player_mask'][..., None] & b['history_mask'][:, None]
    for name in ('dynamic', 'positions', 'velocities', 'orientation'):
        b[name][~observed] = torch.nan
    b['static'][~b['player_mask']] = torch.inf
    poisoned = m.sample(b, num_samples=2, steps=2, initial_noise=initial, center=False)
    torch.testing.assert_close(poisoned, samples, rtol=1e-5, atol=1e-6)
    permutation = torch.tensor([3, 0, 2, 1])
    for name in ('dynamic', 'static', 'positions', 'velocities', 'orientation',
                 'raw_motion', 'player_mask', 'requested_player_mask'):
        b[name] = b[name][:, permutation]
    permuted = m.sample(LabelGuard(b), num_samples=2, steps=2,
                        initial_noise=initial[:, :, permutation], center=False)
    torch.testing.assert_close(permuted, samples[:, :, permutation], rtol=1e-5, atol=2e-6)


@pytest.mark.parametrize('direction', ['mean_residual_flow', 'latent_path_flow'])
def test_optimizer_checkpoint_continuation_with_internal_cpu_noise(direction):
    m, b = model(direction).train(), batch()
    optimizer = torch.optim.Adam(m.parameters(), lr=1e-3)

    def step(network, opt):
        opt.zero_grad(set_to_none=True)
        result = network.training_objective(b)
        result['loss'].backward()
        opt.step()
        return result['loss'].detach()

    step(m, optimizer)
    checkpoint = copy.deepcopy(dict(model=m.state_dict(), optimizer=optimizer.state_dict()))
    expected_loss = step(m, optimizer)
    restored = model(direction).train()
    restored.load_state_dict(checkpoint['model'])
    restored_optimizer = torch.optim.Adam(restored.parameters(), lr=1e-3)
    restored_optimizer.load_state_dict(checkpoint['optimizer'])
    assert torch.equal(step(restored, restored_optimizer), expected_loss)
    for name, parameter in m.named_parameters():
        assert torch.equal(parameter, dict(restored.named_parameters())[name]), name
    assert torch.equal(m.get_extra_state()['noise_rng_state'], restored.get_extra_state()['noise_rng_state'])


@pytest.mark.parametrize('direction', ['mean_residual_flow', 'latent_path_flow'])
def test_default_strong_encoder_capacity_forward_backward(direction):
    # Actual default Champion stem/three player-attention layers, not just a
    # reduced-width stand-in. Synthetic two-play batch; still CPU only.
    m = DiscoveryGenerativeModel(direction=direction, dropout=0.)
    b = synthetic_batch(48)
    b['target_mask'] = request_mask(b, 48)
    b['target'] = torch.zeros((2, 4, 48, 2)).masked_fill(~b['target_mask'][..., None], torch.nan)
    assert m.encoder.sequence_stem.stem.out_channels == 640
    assert len(m.encoder.encoder.layers) == 3
    objective = m.training_objective(b)
    objective['loss'].backward()
    assert torch.isfinite(objective['loss'])
    assert m.encoder.sequence_stem.stem.weight.grad.abs().sum() > 0


@pytest.mark.parametrize('direction', DIRECTIONS)
def test_zero_auxiliary_control_has_only_physical_mean_gradients(direction):
    m = model(direction, auxiliary_weight=0).eval()
    objective = m.training_objective(batch(), rng())
    assert torch.equal(objective['loss'], objective['mean_mse_yards2'])
    objective['loss'].backward()
    assert m.mean_head.output.weight.grad.abs().sum() > 0
    for parameter in m.residual_head.parameters():
        assert parameter.grad is None or not parameter.grad.any()


@pytest.mark.parametrize('direction', DIRECTIONS)
def test_invalid_generators_no_global_fallback_and_config_load_rejection(direction):
    m, b = model(direction).eval(), batch()
    for generator in (torch.default_generator, 3):
        with pytest.raises(ValueError, match='isolated CPU'):
            m.training_objective(b, generator)
    state = copy.deepcopy(m.state_dict())
    state['_extra_state']['config']['auxiliary_weight'] = .5
    with pytest.raises(ValueError, match='configuration mismatch'):
        m.load_state_dict(state)
    with pytest.raises(ValueError, match='at least two'):
        m.sample(b, num_samples=1)
    with pytest.raises(ValueError, match='1..128'):
        m.sample(b, num_samples=129)
    with pytest.raises(ValueError, match='eval mode'):
        m.train().sample(b)


@pytest.mark.parametrize('direction', DIRECTIONS)
def test_float64_and_ambient_cpu_autocast(direction):
    m, b = model(direction).eval(), batch()
    with torch.autocast('cpu', dtype=torch.bfloat16):
        assert m(b)['mean'].dtype == torch.float32
        assert m.training_objective(b, rng())['loss'].dtype == torch.float32
    m = m.double()
    b = {name: value.double() if value.is_floating_point() else value for name, value in b.items()}
    objective = m.training_objective(b, rng())
    assert objective['loss'].dtype == torch.float64
    objective['loss'].backward()
    assert torch.isfinite(m.mean_head.output.weight.grad).all()


@pytest.mark.parametrize('changes', [dict(direction='flow'), dict(horizon=0), dict(hidden_dim=0),
                                     dict(heads=3), dict(auxiliary_weight=-1), dict(residual_scale_yards=0),
                                     dict(basis_dim=33), dict(diffusion_steps=4096), dict(seed=-1)])
def test_bad_configuration_fails(changes):
    with pytest.raises(ValueError):
        DiscoveryGenerativeModel(**(SMALL | changes))
