"""Conditional flow/diffusion hypotheses; no forecasting-score evidence.

Targets are already source-normalized displacements. Only training_objective
reads labels, after preparing observations and validating the explicit request.
Temporal mixing is an architectural bias, NOT a demonstrated smooth-path prior,
calibrated uncertainty, plausible behavior guarantee, or point-score improvement.
"""

from collections.abc import Mapping
import math

import torch
from torch import Tensor, nn

from nfl_exploration_common import ObservedPlayEncoder, observation_inputs, request_mask


__all__ = ['GenerativeTrajectoryModel', 'training_objective', 'ddim_step']


def _positive_integer(name, value):
    if type(value) is not int or value < 1:
        raise ValueError(f'{name} must be a positive integer')
    return value


def _cpu_generator(generator):
    if not isinstance(generator, torch.Generator) or generator.device.type != 'cpu':
        raise ValueError('Supply an isolated torch.Generator(device="cpu")')
    if generator is torch.default_generator:
        raise ValueError('The global CPU generator is not an isolated generator')
    return generator


def ddim_step(noisy_path, predicted_noise, alpha_bar, previous_alpha_bar):
    """Deterministic DDIM (eta=0); alpha_bar=1 denotes the clean endpoint.

    Coefficients may be scalar tensors or broadcastable tensors. This function
    performs no clipping or random draws. The caller applies the request mask.
    """
    if (not torch.isfinite(alpha_bar).all() or not torch.isfinite(previous_alpha_bar).all()
            or (alpha_bar <= 0).any() or (previous_alpha_bar > 1).any()
            or (previous_alpha_bar < alpha_bar).any()):
        raise ValueError('DDIM requires 0 < alpha_bar <= previous_alpha_bar <= 1')
    clean = (noisy_path - (1 - alpha_bar).sqrt() * predicted_noise) / alpha_bar.sqrt()
    return previous_alpha_bar.sqrt() * clean + (1 - previous_alpha_bar).sqrt() * predicted_noise


class _TransportBlock(nn.Module):
    def __init__(self, hidden_dim, heads):
        super().__init__()
        self.temporal = nn.Conv1d(hidden_dim, hidden_dim, 3, padding=1)
        self.temporal_norm = nn.LayerNorm(hidden_dim)
        self.attention = nn.MultiheadAttention(hidden_dim, heads, dropout=0, batch_first=True)
        self.spatial_norm = nn.LayerNorm(hidden_dim)
        self.feed_forward = nn.Sequential(nn.Linear(hidden_dim, 2 * hidden_dim), nn.SiLU(),
                                          nn.Linear(2 * hidden_dim, hidden_dim))
        self.output_norm = nn.LayerNorm(hidden_dim)

    def forward(self, features, valid):
        b, p, h, d = features.shape
        features = features.masked_fill(~valid[..., None], 0)
        temporal = self.temporal(features.reshape(b * p, h, d).transpose(1, 2))
        temporal = temporal.transpose(1, 2).reshape(b, p, h, d)
        features = self.temporal_norm(features + temporal).masked_fill(~valid[..., None], 0)
        spatial = features.permute(0, 2, 1, 3).reshape(b * h, p, d)
        safe = valid.permute(0, 2, 1).reshape(b * h, p).clone()
        # Padded suffix frames have no keys: one zero placeholder avoids all-key
        # softmax NaNs; its result is discarded immediately with the real mask.
        safe[:, 0] |= ~safe.any(1)
        update, _ = self.attention(spatial, spatial, spatial, key_padding_mask=~safe,
                                   need_weights=False)
        update = update.reshape(b, h, p, d).permute(0, 2, 1, 3)
        features = self.spatial_norm(features + update).masked_fill(~valid[..., None], 0)
        return self.output_norm(features + self.feed_forward(features)).masked_fill(~valid[..., None], 0)


class _ConditionalTransport(nn.Module):
    """No player-index embeddings; paired-noise player permutations commute.

    Context includes every observed player through the shared encoder. Future
    attention includes requested players only, never fabricated futures for
    other observed players. physical_time is seconds; transport_time is in [0,1].
    """
    def __init__(self, hidden_dim, heads, depth):
        super().__init__()
        self.context_projection = nn.Linear(hidden_dim, hidden_dim)
        self.path_projection = nn.Linear(2, hidden_dim)
        # Physical seconds, sin/cos(seconds); transport s, sin/cos(pi*s);
        # known requested duration in seconds. No future labels enter here.
        self.clock_projection = nn.Sequential(nn.Linear(7, hidden_dim), nn.SiLU(),
                                               nn.Linear(hidden_dim, hidden_dim))
        self.blocks = nn.ModuleList(_TransportBlock(hidden_dim, heads) for _ in range(depth))
        self.output = nn.Linear(hidden_dim, 2)

    def forward(self, noisy_path, context, physical_time, transport_time,
                valid_mask, forecast_duration):
        b, p, h, _ = noisy_path.shape
        noisy_path = noisy_path.masked_fill(~valid_mask[..., None], 0)
        seconds = physical_time[None].expand(b, h)
        transport = transport_time[:, None].expand(b, h)
        clocks = torch.stack((seconds, seconds.sin(), seconds.cos(), transport,
                              (math.pi * transport).sin(), (math.pi * transport).cos(),
                              forecast_duration[:, None].expand(b, h)), -1)
        features = (self.path_projection(noisy_path)
                    + self.context_projection(context)[:, :, None]
                    + self.clock_projection(clocks)[:, None])
        features = features.masked_fill(~valid_mask[..., None], 0)
        for block in self.blocks:
            features = block(features, valid_mask)
        return self.output(features).masked_fill(~valid_mask[..., None], 0)


class GenerativeTrajectoryModel(nn.Module):
    """Shared historical encoder plus conditional transport on [B,P,H,2].

    CPU/CUDA device policy: model and observations share a device and floating
    dtype (float32 or float64). Random draws always use a non-global CPU generator
    before transfer to that device. Encoder/transport autocast is disabled to
    avoid float16 overflow during repeated flow/DDIM integration.
    sample returns [K,B,P,H,2] in normalized displacement coordinates, with zeros
    outside the request. predict_mean averages exactly K paths. forward averages
    sample_count paths using a fresh local CPU generator seeded 0 each call.

    Common raw_variance and auxiliary fields are ZERO compatibility dummies;
    they do not represent fitted Gaussian uncertainty or auxiliary predictions.
    Checkpoints retain evaluation seed and sampler configuration. The caller
    persists external training/sampling generator.get_state() for continuation.
    """
    dummy_output_fields = ('raw_variance', 'auxiliary_mean', 'auxiliary_raw_variance')

    def __init__(self, hidden_dim=128, horizon=48, algorithm='flow_matching',
                 sample_count=8, sampling_steps=8, heads=4, transport_depth=2,
                 frame_seconds=0.1, diffusion_steps=1000,
                 beta_start=1e-4, beta_end=0.02):
        super().__init__()
        for name, value in (('hidden_dim', hidden_dim), ('horizon', horizon),
                            ('sample_count', sample_count), ('sampling_steps', sampling_steps),
                            ('heads', heads), ('transport_depth', transport_depth),
                            ('diffusion_steps', diffusion_steps)):
            _positive_integer(name, value)
        if hidden_dim % heads:
            raise ValueError('hidden_dim must be divisible by heads')
        if algorithm not in ('flow_matching', 'diffusion'):
            raise ValueError('algorithm must be flow_matching or diffusion')
        if not math.isfinite(frame_seconds) or frame_seconds <= 0:
            raise ValueError('frame_seconds must be finite and positive')
        if not (0 < beta_start <= beta_end < 1):
            raise ValueError('Require 0 < beta_start <= beta_end < 1')
        if algorithm == 'diffusion' and sampling_steps > diffusion_steps:
            raise ValueError('DDIM sampling_steps cannot exceed diffusion_steps')
        self.hidden_dim, self.horizon, self.algorithm = hidden_dim, horizon, algorithm
        self.sample_count, self.sampling_steps = sample_count, sampling_steps
        self.frame_seconds, self.diffusion_steps = float(frame_seconds), diffusion_steps
        self.heads, self.transport_depth = heads, transport_depth
        self.encoder = ObservedPlayEncoder(hidden_dim=hidden_dim, spatial=True, heads=heads)
        self.transport = _ConditionalTransport(hidden_dim, heads, transport_depth)
        betas = torch.linspace(beta_start, beta_end, diffusion_steps, dtype=torch.float64)
        alpha_bar = torch.cat((torch.ones(1, dtype=torch.float64), (1 - betas).cumprod(0)))
        float32_alpha = alpha_bar.float()
        if (not (float32_alpha > torch.finfo(torch.float32).tiny).all()
                or float32_alpha[1] >= 1):
            raise ValueError('Diffusion cumulative schedule must remain nondegenerate in float32')
        # Float64 buffers preserve the specified schedule even for float32 nets.
        self.register_buffer('diffusion_betas', betas)
        self.register_buffer('diffusion_alpha_bar', alpha_bar)
        self.register_buffer('evaluation_seed', torch.tensor(0, dtype=torch.int64))

    def get_extra_state(self):
        return {'version': 1, 'algorithm': self.algorithm, 'hidden_dim': self.hidden_dim,
                'horizon': self.horizon, 'heads': self.heads, 'transport_depth': self.transport_depth,
                'frame_seconds': self.frame_seconds, 'diffusion_steps': self.diffusion_steps,
                'sample_count': self.sample_count, 'sampling_steps': self.sampling_steps}

    def set_extra_state(self, state):
        structural = self.get_extra_state()
        for name in structural.keys() - {'sample_count', 'sampling_steps'}:
            if state.get(name) != structural[name]:
                raise ValueError(f'Checkpoint generative configuration mismatch: {name}')
        count = _positive_integer('sample_count', state['sample_count'])
        steps = _positive_integer('sampling_steps', state['sampling_steps'])
        if self.algorithm == 'diffusion' and steps > self.diffusion_steps:
            raise ValueError('Checkpoint DDIM steps exceed the diffusion schedule')
        self.sample_count, self.sampling_steps = count, steps

    def _prepare_observations(self, batch: Mapping[str, Tensor]):
        observations = observation_inputs(batch)
        for name in ('forecast_horizon', 'requested_player_mask'):
            if name not in observations:
                raise ValueError(f'Missing explicit inference request metadata: {name}')
        dynamic = observations['dynamic']
        parameter = next(self.parameters())
        if dynamic.device.type not in ('cpu', 'cuda') or dynamic.device != parameter.device:
            raise ValueError('Observation and model device must agree: CPU or CUDA')
        if any(value.device != dynamic.device for value in observations.values()):
            raise ValueError('All observation/request metadata must share the model device')
        if any(value.device != dynamic.device for value in (*self.parameters(), *self.buffers())):
            raise ValueError('All model parameters and buffers must share the observation device')
        if dynamic.dtype not in (torch.float32, torch.float64) or dynamic.dtype != parameter.dtype:
            raise ValueError('Observation and model dtype must agree: float32 or float64')
        if any(value.dtype != dynamic.dtype for value in self.parameters()):
            raise ValueError('All model parameters must share the observation dtype')
        for name in ('dynamic', 'static', 'positions', 'velocities', 'orientation', 'ball'):
            if observations[name].dtype != dynamic.dtype:
                raise ValueError(f'{name} dtype must match dynamic')
        valid = request_mask(observations, self.horizon)
        with torch.autocast(device_type=dynamic.device.type, enabled=False):
            encoded = self.encoder(observations)
        physical_time = torch.arange(1, self.horizon + 1, dtype=dynamic.dtype,
                                     device=dynamic.device) * self.frame_seconds
        return {'context': encoded['context'], 'valid_mask': valid,
                'physical_time': physical_time,
                'forecast_duration': observations['forecast_horizon'].to(dynamic.dtype) * self.frame_seconds}

    def _predict_transport(self, noisy_path, prepared, transport_time):
        valid = prepared['valid_mask']
        noisy_path = noisy_path.masked_fill(~valid[..., None], 0)
        with torch.autocast(device_type=noisy_path.device.type, enabled=False):
            prediction = self.transport(noisy_path=noisy_path, transport_time=transport_time, **prepared)
        if prediction.shape != noisy_path.shape:
            raise ValueError('Transport network must return [B,P,H,2]')
        prediction = prediction.masked_fill(~valid[..., None], 0)
        if not torch.isfinite(prediction).all():
            raise ValueError('Nonfinite transport output on requested coordinates')
        return prediction

    @staticmethod
    def _noise(valid, dtype, generator):
        # Keep draw order and generator continuation independent of model device.
        # Only requested coordinates draw noise; padding consumes no randomness.
        cpu_valid = valid.detach().to(device='cpu')
        noise = torch.zeros((*valid.shape, 2), dtype=dtype, device='cpu')
        noise[cpu_valid] = torch.randn((int(cpu_valid.sum()), 2), dtype=dtype,
                                       device='cpu', generator=generator)
        return noise.to(device=valid.device)

    def training_objective(self, batch, generator=None):
        """Masked normalized-coordinate MSE; reads labels only after preparation.

        Return scalar loss plus flow_matching_loss or diffusion_loss. Request
        metadata must agree EXACTLY with boolean target_mask, including suffixes
        and missing-label players. Labels are not fed to the context encoder.
        Random draw order: requested Gaussian coordinates, then B times/indices.
        """
        prepared = self._prepare_observations(batch)
        valid = prepared['valid_mask']
        generator = _cpu_generator(generator)
        target_mask = batch['target_mask']
        if (target_mask.dtype != torch.bool or target_mask.shape != valid.shape
                or target_mask.device != valid.device or not torch.equal(target_mask, valid)):
            raise ValueError('Explicit request mask must exactly match target_mask for training')
        target = batch['target']
        if (target.shape != (*valid.shape, 2) or target.device != valid.device
                or target.dtype != prepared['context'].dtype):
            raise ValueError('target must be normalized [B,P,H,2] with the model device and dtype')
        target = target.masked_fill(~valid[..., None], 0)
        if not torch.isfinite(target).all():
            raise ValueError('Nonfinite target on requested coordinates')
        noise = self._noise(valid, target.dtype, generator)
        b = valid.shape[0]
        if self.algorithm == 'flow_matching':
            time = torch.rand((b,), dtype=target.dtype, device='cpu',
                              generator=generator).to(device=target.device)
            s = time[:, None, None, None]
            noisy = (1 - s) * noise + s * target
            expected = target - noise
            component = 'flow_matching_loss'
        else:
            index = torch.randint(1, self.diffusion_steps + 1, (b,), device='cpu',
                                  generator=generator).to(device=target.device)
            time = index.to(target.dtype) / self.diffusion_steps
            alpha = self.diffusion_alpha_bar[index].to(target.dtype)[:, None, None, None]
            noisy = alpha.sqrt() * target + (1 - alpha).sqrt() * noise
            expected = noise
            component = 'diffusion_loss'
        prediction = self._predict_transport(noisy, prepared, time)
        residual = (prediction - expected).masked_fill(~valid[..., None], 0)
        loss = residual.square().sum() / (2 * valid.sum())
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite masked transport loss')
        return {'loss': loss, component: loss}

    @torch.no_grad()
    def sample(self, batch, num_samples=None, steps=None, generator=None, initial_noise=None):
        """Return normalized samples[K,B,P,H,2]; no target/target_mask access.

        Supply exactly one of initial_noise[K,B,P,H,2] or an isolated CPU
        generator (draws on CPU, then transfers to the model device). Supplied
        initial_noise must already share the model device/dtype. Invalid initial
        coordinates are sanitized (even NaN/Inf).
        Initial noise is not mutated. K contexts are encoded once then batched;
        the transport is called steps times. DDIM eta=0 draws no additional noise.
        """
        prepared = self._prepare_observations(batch)
        count = _positive_integer('num_samples', self.sample_count if num_samples is None else num_samples)
        steps = _positive_integer('steps', self.sampling_steps if steps is None else steps)
        if self.algorithm == 'diffusion' and steps > self.diffusion_steps:
            raise ValueError('DDIM steps cannot exceed diffusion_steps')
        valid = prepared['valid_mask']
        b, p, h = valid.shape
        dtype = prepared['context'].dtype
        expanded_valid = valid[None].expand(count, b, p, h)
        if initial_noise is None:
            generator = _cpu_generator(generator)
            path = self._noise(expanded_valid, dtype, generator)
        else:
            if generator is not None:
                raise ValueError('Supply initial_noise OR generator, not both')
            if (initial_noise.shape != (count, b, p, h, 2) or initial_noise.device != valid.device
                    or initial_noise.dtype != dtype):
                raise ValueError('initial_noise must be [K,B,P,H,2] with the model device and dtype')
            path = initial_noise.masked_fill(~expanded_valid[..., None], 0)
            if not torch.isfinite(path).all():
                raise ValueError('Nonfinite initial noise on requested coordinates')
        path = path.reshape(count * b, p, h, 2)
        batched = {name: (value if name == 'physical_time'
                          else value[None].expand(count, *value.shape).reshape(count * b, *value.shape[1:]))
                   for name, value in prepared.items()}
        mask = batched['valid_mask'][..., None]
        if self.algorithm == 'flow_matching':
            for index in range(steps):
                path = path.masked_fill(~mask, 0)
                time = torch.full((count * b,), index / steps, dtype=dtype, device=path.device)
                velocity = self._predict_transport(path, batched, time)
                path = (path + velocity / steps).masked_fill(~mask, 0)
        else:
            # This deterministic index grid is computed on CPU; schedule values
            # themselves remain model buffers on the path device.
            indices = torch.linspace(self.diffusion_steps, 0, steps + 1,
                                     dtype=torch.float64, device='cpu').round().long().tolist()
            for index, previous in zip(indices[:-1], indices[1:]):
                path = path.masked_fill(~mask, 0)
                time = torch.full((count * b,), index / self.diffusion_steps,
                                  dtype=dtype, device=path.device)
                epsilon = self._predict_transport(path, batched, time)
                alpha = self.diffusion_alpha_bar[index].to(dtype)
                previous_alpha = self.diffusion_alpha_bar[previous].to(dtype)
                path = ddim_step(path, epsilon, alpha, previous_alpha).masked_fill(~mask, 0)
        if not torch.isfinite(path).all():
            raise ValueError('Nonfinite sampled path on requested coordinates')
        return path.reshape(count, b, p, h, 2)

    def predict_mean(self, batch, num_samples=None, steps=None, generator=None, initial_noise=None):
        """Arithmetic average over exactly the declared/requested K samples."""
        return self.sample(batch, num_samples=num_samples, steps=steps, generator=generator,
                           initial_noise=initial_noise).mean(0)

    def forward(self, batch):
        generator = torch.Generator(device='cpu').manual_seed(int(self.evaluation_seed))
        mean = self.predict_mean(batch, generator=generator)
        auxiliary = mean.new_zeros((*mean.shape[:-1], 4))
        return {'mean': mean, 'raw_variance': torch.zeros_like(mean),
                'auxiliary_mean': auxiliary, 'auxiliary_raw_variance': torch.zeros_like(auxiliary)}


def training_objective(model: GenerativeTrajectoryModel, batch, generator=None):
    """Module-level task objective for coordinator-owned trainer integration."""
    return model.training_objective(batch, generator=generator)
