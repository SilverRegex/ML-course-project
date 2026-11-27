"""Strong-encoder mean risk with three genuinely different residual tasks.

Public API: DiscoveryGenerativeModel(hidden_dim=256, horizon=48,
direction='mean_residual_flow', ...), forward(batch), training_objective(batch,
generator=None), sample(batch, num_samples=8, steps=8, generator=None,
center=True). Module-level training_objective is a trainer-dispatch adapter.
Only the objective reads target/target_mask. Targets use source-normalized
displacements; the mean decoder and mean MSE use yards, then forward normalizes
exactly once. Frames start at 0.1 seconds. forecast_shift is not displacement
time. Compatibility variance and auxiliary outputs are untrained zero dummies.

Loss = mean_mse_yards2 + auxiliary_weight * residual_training_loss (default 0.1).
Residuals are (physical_target - detached_mean) / residual_scale_yards (default
5). Flow matches straight Gaussian-to-residual transport, in full trajectories
or fixed piecewise-linear zero-origin coefficients. Diffusion uses uniform
discrete cosine-schedule times and clean-residual prediction, not unstable
division by tiny cumulative alpha to recover a clean path from epsilon.
No residual loss gradient reaches the mean head; both tasks train the encoder.

The direct head estimates E[Y|observations] by mean risk; a fitted residual
distribution need NOT have zero conditional mean. sample(center=True) subtracts
the generated ensemble's sample mean before adding the direct head. This makes
that finite ensemble centered by construction, with dependent members; it is
not a claim of exact population centering or calibration. forward uses no draws.

All stochastic draws use an isolated CPU torch.Generator before transfer.
The last used generator state is mirrored into module extra state for checkpoint
and ReferenceEma continuation; an explicit generator overrides that state, and
the caller owns restoration of that external generator object. generator=None
continues the saved internal stream. Config mismatches fail on checkpoint load.

Small CPU/CUDA preflight: hidden_dim=16, horizon=7, heads=4,
feature_multiplier=2, layers=1, dropout=0, residual_depth=1, basis_dim=3.
Diffusion is retained for a deferred direction, not an initial allocation.
No accuracy, novelty, calibration or CUDA execution claim follows from tests.
"""

import math

import torch
from torch import nn

from nfl_champion_context import ChampionObservationEncoder
from nfl_exploration_common import displacement_to_mean, observation_inputs, request_mask


__all__ = ['DiscoveryGenerativeModel', 'training_objective', 'zero_origin_basis']


def _integer(name, value, maximum):
    if type(value) is not int or not 1 <= value <= maximum:
        raise ValueError(f'{name} must be an integer in 1..{maximum}')
    return value


def _generator(value):
    if (not isinstance(value, torch.Generator) or value.device.type != 'cpu'
            or value is torch.default_generator):
        raise ValueError('Supply an isolated CPU torch.Generator')
    return value


def zero_origin_basis(lengths, horizon, basis_dim, dtype=torch.float32):
    """Return [B,H,K] linear hat basis; implicit frame zero is exactly zero.

    Knots are uniformly spaced at j * requested_length / min(K,length) frames,
    j=1..min(K,length). This fixed request-conditioned basis is not learned.
    Short requests use fewer coefficients; no unrequested labels enter projection.
    At full rank K=length the basis is the identity on positive frame indices.
    """
    _integer('horizon', horizon, 256)
    _integer('basis_dim', basis_dim, min(32, horizon))
    if (lengths.ndim != 1 or lengths.dtype not in (torch.int32, torch.int64)
            or not ((lengths >= 1) & (lengths <= horizon)).all()):
        raise ValueError('lengths must be integer [B] in 1..horizon')
    frames = torch.arange(1, horizon + 1, device=lengths.device, dtype=dtype)
    rank = lengths.clamp_max(basis_dim)
    progress = frames[None] * rank[:, None] / lengths[:, None]
    knots = torch.arange(1, basis_dim + 1, device=lengths.device, dtype=dtype)
    basis = (1 - (progress[..., None] - knots).abs()).clamp_min(0)
    valid = ((frames[None] <= lengths[:, None])[..., None]
             & (knots[None] <= rank[:, None])[:, None])
    return basis.masked_fill(~valid, 0)


class _TemporalBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.convolution = nn.Conv1d(width, width, 3, padding=1)
        self.feed_forward = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width),
                                          nn.SiLU(), nn.Linear(2 * width, width))

    def forward(self, x, mask):
        b, p, t, d = x.shape
        normalized = self.norm(x).masked_fill(~mask[..., None], 0)
        temporal = self.convolution(normalized.reshape(b * p, t, d).transpose(1, 2))
        x = (x + temporal.transpose(1, 2).reshape(b, p, t, d)).masked_fill(~mask[..., None], 0)
        return (x + self.feed_forward(x)).masked_fill(~mask[..., None], 0)


class _MeanHead(nn.Module):
    def __init__(self, width, horizon):
        super().__init__()
        self.horizon = horizon
        self.expansion = nn.Linear(width, horizon * 32)
        self.temporal = _TemporalBlock(32)
        self.output = nn.Linear(32, 2)

    def forward(self, context, valid):
        x = self.expansion(context).reshape(*context.shape[:2], self.horizon, 32)
        return self.output(self.temporal(x, valid)).masked_fill(~valid[..., None], 0)


class _ResidualHead(nn.Module):
    def __init__(self, width, depth):
        super().__init__()
        self.context = nn.Linear(width, width)
        self.noisy = nn.Linear(2, width)
        self.clock = nn.Sequential(nn.Linear(7, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList(_TemporalBlock(width) for _ in range(depth))
        self.output = nn.Linear(width, 2)

    def forward(self, noisy, context, mask, seconds, duration, time):
        transport = time[:, None].expand_as(seconds)
        clocks = torch.stack((seconds, seconds.sin(), seconds.cos(), transport,
                              (math.pi * transport).sin(), (math.pi * transport).cos(),
                              duration[:, None].expand_as(seconds)), -1)
        x = (self.noisy(noisy) + self.context(context)[:, :, None]
             + self.clock(clocks)[:, None]).masked_fill(~mask[..., None], 0)
        for block in self.blocks:
            x = block(x, mask)
        return self.output(x).masked_fill(~mask[..., None], 0)


class DiscoveryGenerativeModel(nn.Module):
    directions = ('mean_residual_flow', 'latent_path_flow', 'mean_residual_diffusion')
    dummy_output_fields = ('raw_variance', 'auxiliary_mean', 'auxiliary_raw_variance')

    def __init__(self, hidden_dim=256, horizon=48, direction='mean_residual_flow', *,
                 heads=8, feature_multiplier=64, layers=3, dropout=0.05,
                 residual_depth=2, basis_dim=8, residual_scale_yards=5.,
                 auxiliary_weight=0.1, diffusion_steps=100, seed=0):
        super().__init__()
        for name, value, maximum in [('hidden_dim', hidden_dim, 1024), ('horizon', horizon, 256),
                                      ('heads', heads, 32), ('feature_multiplier', feature_multiplier, 128),
                                      ('layers', layers, 8), ('residual_depth', residual_depth, 8),
                                      ('basis_dim', basis_dim, 32), ('diffusion_steps', diffusion_steps, 2048)]:
            _integer(name, value, maximum)
        if direction not in self.directions:
            raise ValueError(f'direction must be one of {self.directions}')
        if not math.isfinite(residual_scale_yards) or residual_scale_yards <= 0:
            raise ValueError('residual_scale_yards must be positive and finite')
        if not math.isfinite(auxiliary_weight) or auxiliary_weight < 0:
            raise ValueError('auxiliary_weight must be nonnegative and finite')
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError('seed must be an integer in 0..2**63-1')
        self.hidden_dim, self.horizon, self.direction = hidden_dim, horizon, direction
        self.basis_dim = min(basis_dim, horizon)
        self.residual_scale_yards = float(residual_scale_yards)
        self.auxiliary_weight = float(auxiliary_weight)
        self.diffusion_steps = diffusion_steps
        self.encoder = ChampionObservationEncoder(hidden_dim=hidden_dim, heads=heads,
                                                   feature_multiplier=feature_multiplier,
                                                   layers=layers, dropout=dropout)
        self.mean_head = _MeanHead(hidden_dim, horizon)
        self.residual_head = _ResidualHead(hidden_dim, residual_depth)
        self._noise_generator = torch.Generator(device='cpu').manual_seed(seed)
        self._config = dict(version=1, hidden_dim=hidden_dim, horizon=horizon, direction=direction,
                            heads=heads, feature_multiplier=feature_multiplier, layers=layers,
                            dropout=dropout, residual_depth=residual_depth, basis_dim=self.basis_dim,
                            residual_scale_yards=self.residual_scale_yards,
                            auxiliary_weight=self.auxiliary_weight, diffusion_steps=diffusion_steps)
        # Cosine DDPM schedule, clipped beta <= .999; index zero is clean.
        grid = torch.arange(diffusion_steps + 1, dtype=torch.float64) / diffusion_steps
        alpha = (((grid + .008) / 1.008) * (math.pi / 2)).cos().square()
        alpha = alpha / alpha[0]
        betas = (1 - alpha[1:] / alpha[:-1]).clamp(1e-8, .999)
        self.register_buffer('diffusion_alpha_bar', torch.cat((torch.ones(1), (1 - betas).cumprod(0))))

    def get_extra_state(self):
        return {'config': dict(self._config), 'noise_rng_state': self._noise_generator.get_state().clone()}

    def set_extra_state(self, state):
        if state.get('config') != self._config:
            raise ValueError('Checkpoint generative configuration mismatch')
        candidate = torch.Generator(device='cpu')
        candidate.set_state(state['noise_rng_state'].detach().cpu().clone())
        self._noise_generator = candidate

    def _prepare(self, batch):
        observations = observation_inputs(batch)
        dynamic = observations['dynamic']
        parameter = next(self.parameters())
        if (dynamic.dtype not in (torch.float32, torch.float64) or dynamic.dtype != parameter.dtype
                or dynamic.device != parameter.device or dynamic.device.type not in ('cpu', 'cuda')):
            raise ValueError('Model and observations must share float32/float64 dtype and CPU/CUDA device')
        if any(v.device != dynamic.device for v in observations.values()):
            raise ValueError('Observation metadata must share the model device')
        for name in ('static', 'positions', 'velocities', 'orientation', 'ball'):
            if observations[name].dtype != dynamic.dtype:
                raise ValueError(f'{name} dtype must match dynamic')
        b, p = dynamic.shape[:2]
        if b * p * self.horizon * max(self.hidden_dim, 32) > 64_000_000:
            raise ValueError('Requested feature allocation exceeds bounded model budget')
        valid = request_mask(observations, self.horizon)
        context = self.encoder(observations)['context']
        physical_mean = self.mean_head(context, valid)
        lengths = observations['forecast_horizon']
        duration = lengths.to(dynamic.dtype) * .1
        basis = None
        if self.direction == 'latent_path_flow':
            basis = zero_origin_basis(lengths, self.horizon, self.basis_dim, dynamic.dtype)
            rank = lengths.clamp_max(self.basis_dim)
            mask = (observations['requested_player_mask'][..., None]
                    & (torch.arange(self.basis_dim, device=dynamic.device)[None, None]
                       < rank[:, None, None]))
            seconds = (torch.arange(1, self.basis_dim + 1, device=dynamic.device, dtype=dynamic.dtype)[None]
                       * duration[:, None] / rank[:, None])
        else:
            mask = valid
            seconds = (torch.arange(1, self.horizon + 1, device=dynamic.device, dtype=dynamic.dtype)[None]
                       .expand(b, -1) * .1)
        return observations, valid, context, physical_mean, mask, seconds, duration, basis

    def _residual_prediction(self, noisy, context, mask, seconds, duration, time):
        prediction = self.residual_head(noisy, context, mask, seconds, duration, time)
        if not torch.isfinite(prediction).all():
            raise ValueError('Nonfinite residual prediction')
        return prediction

    @staticmethod
    def _noise(mask, dtype, generator):
        cpu_mask = mask.detach().cpu()
        noise = torch.zeros((*mask.shape, 2), dtype=dtype, device='cpu')
        noise[cpu_mask] = torch.randn((int(cpu_mask.sum()), 2), dtype=dtype,
                                      generator=generator, device='cpu')
        return noise.to(mask.device)

    def forward(self, batch):
        # Float32 generative arithmetic even when the coordinator uses autocast.
        observations = observation_inputs(batch)
        with torch.autocast(device_type=observations['dynamic'].device.type, enabled=False):
            observations, valid, _, physical_mean, *_ = self._prepare(observations)
            mean = displacement_to_mean(physical_mean, observations).masked_fill(~valid[..., None], 0)
            if not torch.isfinite(mean).all():
                raise ValueError('Nonfinite conditional mean')
        auxiliary = mean.new_zeros((*mean.shape[:-1], 4))
        return dict(mean=mean, raw_variance=torch.zeros_like(mean), auxiliary_mean=auxiliary,
                    auxiliary_raw_variance=torch.zeros_like(auxiliary))

    def training_objective(self, batch, generator=None):
        observations = observation_inputs(batch)
        with torch.autocast(device_type=observations['dynamic'].device.type, enabled=False):
            return self._objective(batch, generator)

    def _objective(self, batch, generator):
        observations, valid, context, mean, mask, seconds, duration, basis = self._prepare(batch)
        labels = batch['target_mask']
        if (labels.dtype != torch.bool or labels.shape != valid.shape or labels.device != valid.device
                or not torch.equal(labels, valid)):
            raise ValueError('target_mask must exactly match the inference request mask')
        target = batch['target']
        if target.shape != mean.shape or target.device != mean.device or target.dtype != mean.dtype:
            raise ValueError('target must be source-normalized [B,P,H,2] with model dtype/device')
        target = target.masked_fill(~valid[..., None], 0)
        if not torch.isfinite(target).all():
            raise ValueError('Nonfinite requested target')
        physical_target = target * observations['target_std'] + observations['target_mean']
        error = (physical_target - mean).masked_fill(~valid[..., None], 0)
        mean_loss = error.square().sum() / (2 * valid.sum())
        residual = ((physical_target - mean.detach()) / self.residual_scale_yards).masked_fill(~valid[..., None], 0)
        projection_loss = mean_loss.new_zeros(())
        if basis is not None:
            # Known request design only; pinv never sees unrequested labels.
            inverse = torch.linalg.pinv(basis)
            coefficients = torch.einsum('bkh,bphc->bpkc', inverse, residual)
            reconstruction = torch.einsum('bhk,bpkc->bphc', basis, coefficients)
            projection_loss = (((reconstruction - residual) * self.residual_scale_yards)
                               .masked_fill(~valid[..., None], 0).square().sum() / (2 * valid.sum()))
            residual = coefficients.masked_fill(~mask[..., None], 0)
        rng = _generator(self._noise_generator if generator is None else generator)
        noise = self._noise(mask, residual.dtype, rng)
        b = valid.shape[0]
        if self.direction == 'mean_residual_diffusion':
            index = torch.randint(1, self.diffusion_steps + 1, (b,), generator=rng, device='cpu').to(mean.device)
            time = index.to(mean.dtype) / self.diffusion_steps
            alpha = self.diffusion_alpha_bar[index].to(mean.dtype)[:, None, None, None]
            noisy = alpha.sqrt() * residual + (1 - alpha).sqrt() * noise
            expected = residual
            component = 'residual_denoising_loss'
        else:
            time = torch.rand((b,), generator=rng, device='cpu', dtype=mean.dtype).to(mean.device)
            s = time[:, None, None, None]
            noisy = (1 - s) * noise + s * residual
            expected = residual - noise
            component = 'latent_flow_matching_loss' if basis is not None else 'residual_flow_matching_loss'
        self._noise_generator.set_state(rng.get_state())
        prediction = self._residual_prediction(noisy, context, mask, seconds, duration, time)
        auxiliary = (prediction - expected).masked_fill(~mask[..., None], 0).square().sum() / (2 * mask.sum())
        weighted = self.auxiliary_weight * auxiliary
        loss = mean_loss + weighted
        components = dict(loss=loss, mean_mse_yards2=mean_loss, residual_training_loss=auxiliary,
                          weighted_residual_loss=weighted, basis_projection_mse_yards2=projection_loss,
                          auxiliary_coefficient=mean_loss.new_tensor(self.auxiliary_weight), **{component: auxiliary})
        if any(v.ndim != 0 or not torch.isfinite(v) for v in components.values()):
            raise ValueError('Nonfinite generative objective')
        return components

    @torch.no_grad()
    def sample(self, batch, num_samples=8, steps=8, generator=None, *, center=True, initial_noise=None):
        """Return normalized [K,B,P,H,2]; center=False exposes raw generator bias.

        Evaluation only (call eval first). Samples are integrated sequentially
        to avoid K-fold feature memory. Noise has latent K-knot dimension only
        for latent_path_flow; otherwise it has H frames. Labels are never read.
        Centering changes finite-ensemble dependence; raw draws are not claimed
        centered. Supplying initial_noise disables RNG draws, and requires no
        generator. Sampling never mutates the supplied initial noise.
        """
        _integer('num_samples', num_samples, 128)
        _integer('steps', steps, 128)
        if self.training:
            raise ValueError('sample requires eval mode')
        if type(center) is not bool or (center and num_samples < 2):
            raise ValueError('center must be boolean; centering requires at least two samples')
        if self.direction == 'mean_residual_diffusion' and steps > self.diffusion_steps:
            raise ValueError('Sampling steps exceed the diffusion schedule')
        observations = observation_inputs(batch)
        with torch.autocast(device_type=observations['dynamic'].device.type, enabled=False):
            return self._sample(observations, num_samples, steps, generator, center, initial_noise)

    def _sample(self, batch, count, steps, generator, center, initial_noise):
        observations, valid, context, mean, mask, seconds, duration, basis = self._prepare(batch)
        if count * mean.numel() > 16_000_000:
            raise ValueError('Sample allocation exceeds bounded model budget')
        expanded = mask[None].expand(count, *mask.shape)
        if initial_noise is None:
            rng = _generator(self._noise_generator if generator is None else generator)
            noise = self._noise(expanded, mean.dtype, rng)
            self._noise_generator.set_state(rng.get_state())
        else:
            if generator is not None:
                raise ValueError('Supply initial_noise or generator, not both')
            if (initial_noise.shape != (*expanded.shape, 2) or initial_noise.dtype != mean.dtype
                    or initial_noise.device != mean.device):
                raise ValueError('initial_noise must match the residual state [K,B,P,H-or-basis_dim,2]')
            noise = initial_noise.masked_fill(~expanded[..., None], 0)
            if not torch.isfinite(noise).all():
                raise ValueError('Nonfinite requested initial_noise')
        generated = []
        indices = torch.linspace(self.diffusion_steps, 0, steps + 1, device='cpu').round().long().tolist()
        for initial in noise:
            path = initial
            for step in range(steps):
                if self.direction == 'mean_residual_diffusion':
                    index, previous = indices[step:step + 2]
                    time = mean.new_full((valid.shape[0],), index / self.diffusion_steps)
                    clean = self._residual_prediction(path, context, mask, seconds, duration, time)
                    alpha = self.diffusion_alpha_bar[index].to(mean.dtype)
                    alpha_previous = self.diffusion_alpha_bar[previous].to(mean.dtype)
                    epsilon = (path - alpha.sqrt() * clean) / (1 - alpha).sqrt()
                    path = alpha_previous.sqrt() * clean + (1 - alpha_previous).sqrt() * epsilon
                else:
                    time = mean.new_full((valid.shape[0],), step / steps)
                    velocity = self._residual_prediction(path, context, mask, seconds, duration, time)
                    path = path + velocity / steps
                path = path.masked_fill(~mask[..., None], 0)
            if basis is not None:
                path = torch.einsum('bhk,bpkc->bphc', basis, path)
            generated.append(path * self.residual_scale_yards)
        residuals = torch.stack(generated)
        if center:
            residuals = residuals - residuals.mean(0, keepdim=True)
        samples = displacement_to_mean(mean[None] + residuals, observations)
        samples = samples.masked_fill(~valid[None, ..., None], 0)
        if not torch.isfinite(samples).all():
            raise ValueError('Nonfinite requested generated samples')
        return samples


def training_objective(model, batch, generator=None):
    """Coordinator adapter: optimize returned loss instead of leading_objective."""
    return model.training_objective(batch, generator=generator)
