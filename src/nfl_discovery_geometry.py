"""Strong-proposal geometry experiments; implementation is not accuracy evidence.

Directions: ``field_residual`` and ``inertial_control``. Energy refinement was
deferred from this discovery allocation before implementation. Both directions
retain the complete Champion encoder/forecast mean head. The hybrid is NOT
globally equivariant: its source encoder consumes absolute source features.

Observation extension: ``field_corners[B,4,2]`` contains cyclic perimeter corners
(either winding) in the same transformed yard coordinates as player positions.
It is mandatory for field_residual; no canonical boundaries are fabricated.
Optional ``field_axes[B,2,2]`` contains two observed orthonormal unit row vectors
in the transformed frame, e.g. signed attacking and transverse axes. Without
axes only the corners' actual boundary geometry is used, not inferred attack
direction. The coordinator owns augmentation and shared whitelist integration.

The objective is requested physical coordinate MSE + proposal_weight (default
0.1) * requested physical proposal MSE. No likelihood, smoothness, collision,
endpoint or source auxiliary loss is active. Variance/auxiliary outputs are
explicit zero compatibility placeholders and are untrained. No future context
labels or proposal reliability are claimed. No sampling/RNG state is used.

Small CPU/CUDA-preflight configuration (not a CUDA verification): hidden_dim=16,
horizon=5, heads=4, feature_multiplier=2, decoder_dim=4, layers=1, dropout=0.,
geometry_dim=16. Default widths retain the source Champion stem and encoder.
"""

import math

import torch
from torch import nn

from nfl_champion import ChampionModel
from nfl_exploration_common import (
    displacement_to_mean, latest_geometry,
    observation_inputs,
    request_mask, validate_observations,
)


__all__ = ('DiscoveryGeometryModel',)
DIRECTIONS = ('field_residual', 'inertial_control')


def _positive(value, name, *, zero=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < 0 or (not zero and value == 0)):
        raise ValueError(f'{name} must be finite and {"nonnegative" if zero else "positive"}')
    return float(value)


def _bounded_vector(vector, scale):
    """Dimensionless vector with length < 1; safe also at coincidence."""
    return vector / (scale + torch.linalg.vector_norm(vector, dim=-1, keepdim=True))


def _field_metadata(data, required):
    corners = data.get('field_corners')
    axes = data.get('field_axes')
    reference = data['positions']
    b = reference.shape[0]
    if corners is None:
        if required:
            raise ValueError('field_residual requires observed transformed field_corners[B,4,2]')
        if axes is not None:
            raise ValueError('field_axes requires field_corners')
        return None
    for name, value, shape in (('field_corners', corners, (b, 4, 2)),
                               ('field_axes', axes, (b, 2, 2))):
        if value is None:
            continue
        if (value.shape != shape or value.device != reference.device
                or not value.is_floating_point() or not torch.isfinite(value).all()
                or value.requires_grad):
            raise ValueError(f'{name} must be fixed finite floating {shape} on observation device')
    corners = corners.float()
    edge = corners.roll(-1, 1) - corners
    length = torch.linalg.vector_norm(edge, dim=-1, keepdim=True)
    # Reject degenerate/bow-tie/nonrectangular metadata, rather than silently
    # inventing a valid rectangle from a bounding box after rotation.
    unit = edge / length.clamp_min(1e-6)
    if ((length < 1e-3).any()
            or (unit.mul(unit.roll(-1, 1)).sum(-1).abs() > 1e-3).any()
            or not torch.allclose(edge[:, :2], -edge[:, 2:], rtol=1e-4, atol=1e-3)):
        raise ValueError('field_corners must be cyclic nondegenerate rectangle corners')
    normal = torch.stack((-unit[..., 1], unit[..., 0]), -1)
    inward = corners.mean(1, keepdim=True) - corners
    sign = torch.where((normal * inward).sum(-1, keepdim=True) >= 0, 1., -1.)
    normal = normal * sign
    if axes is not None:
        axes = axes.float()
        # Elementwise FP32 validation stays outside autocast matmul kernels;
        # bfloat16 rounding must not reject correctly rotated observed axes.
        gram = (axes[:, :, None] * axes[:, None, :]).sum(-1)
        if not torch.allclose(gram, torch.eye(2, device=axes.device)[None].expand(b, -1, -1),
                              atol=1e-3, rtol=1e-3):
            raise ValueError('field_axes must contain orthonormal unit row vectors')
    return corners, normal, axes


def _field_features(position, velocity, metadata):
    """Boundary distances/normal velocities plus optional signed axis velocities.

    Input [B,P,H,2]; returns scalar features [B,P,H,11] and inward normals.
    Distances are signed yards/25, velocities yards/sec/10. No field clamping.
    """
    corners, normals, axes = metadata
    relative = position[..., None, :] - corners[:, None, None]
    signed = (relative * normals[:, None, None]).sum(-1) / 25.
    normal_velocity = (velocity[..., None, :] * normals[:, None, None]).sum(-1) / 10.
    axis_velocity = velocity.new_zeros(*velocity.shape[:-1], 2)
    present = velocity.new_zeros(*velocity.shape[:-1], 1)
    if axes is not None:
        axis_velocity = torch.einsum('bphd,bkd->bphk', velocity, axes) / 10.
        present = torch.ones_like(present)
    return torch.cat((signed, normal_velocity, axis_velocity, present), -1), normals


class _PhysicalVectorResidual(nn.Module):
    """Learn scalar gates over actual vectors; context itself is not invariant.

    All observed player proposals are latent context, not ground-truth future
    neighbors. Null context has exactly zero vector value. Corrections may point
    toward or away from neighbors/boundaries: this is no collision constraint.
    """

    def __init__(self, hidden_dim, width):
        super().__init__()
        self.pair = nn.Sequential(nn.Linear(2 * hidden_dim + 5, width), nn.SiLU(),
                                  nn.Linear(width, 3))
        self.null = nn.Linear(hidden_dim, 1)
        self.local = nn.Sequential(nn.Linear(hidden_dim + 4 + 3 + 11, width),
                                   nn.SiLU(), nn.Linear(width, 8))
        # Zero coefficients preserve the proposal, but leave finite attention.
        nn.init.zeros_(self.pair[-1].weight)
        nn.init.zeros_(self.pair[-1].bias)
        nn.init.zeros_(self.local[-1].weight)
        nn.init.zeros_(self.local[-1].bias)

    def forward(self, context, position, velocity, facing, ball, active, clock, metadata):
        b, p, h, _ = position.shape
        nodes = torch.cat((position, ball[:, None, None].expand(b, 1, h, 2)), 1)
        node_v = torch.cat((velocity, velocity.new_zeros(b, 1, h, 2)), 1)
        node_c = torch.cat((context, context.new_zeros(b, 1, context.shape[-1])), 1)
        relative = nodes[:, None] - position[:, :, None]
        delta_v = node_v[:, None] - velocity[:, :, None]
        distance = torch.linalg.vector_norm(relative, dim=-1, keepdim=True)
        features = torch.cat((relative / 25., delta_v / 10., distance / 25.), -1)
        c_i = context[:, :, None, None].expand(-1, -1, p + 1, h, -1)
        c_j = node_c[:, None, :, None].expand(-1, p, -1, h, -1)
        raw = self.pair(torch.cat((c_i, c_j, features), -1))
        eligible = active[:, :, None] & torch.cat((active, active.any(1, keepdim=True)), 1)[:, None]
        eligible[:, :, :p] &= ~torch.eye(p, device=active.device, dtype=torch.bool)[None]
        scores = raw[..., 0].masked_fill(~eligible[..., None], -torch.inf)
        null = self.null(context)[:, :, None].expand(-1, -1, 1, h)
        weights = torch.cat((scores, null), 2).softmax(2)
        vectors = torch.stack((_bounded_vector(relative, 25.), _bounded_vector(delta_v, 10.)), -2)
        pair_vector = (raw[..., 1:].tanh()[..., None] * vectors).sum(-2)
        pooled = (weights[:, :, :-1, :, None] * pair_vector).sum(2)
        field, normals = _field_features(position, velocity, metadata)
        current_context = context[:, :, None].expand(-1, -1, h, -1)
        inputs = torch.cat((current_context, velocity / 10., facing[:, :, None].expand(-1, -1, h, -1),
                            clock[:, None].expand(-1, p, -1, -1), field), -1)
        coeff = self.local(inputs).tanh()
        normal_vectors = normals[:, None, None].expand(-1, p, h, -1, -1)
        axes = metadata[2]
        axis_vectors = (velocity.new_zeros(b, p, h, 2, 2) if axes is None
                        else axes[:, None, None].expand(-1, p, h, -1, -1))
        bases = torch.cat((_bounded_vector(velocity, 10.)[..., None, :],
                           facing[:, :, None, None].expand(-1, -1, h, -1, -1),
                           normal_vectors, axis_vectors), -2)
        result = pooled + (coeff[..., None] * bases).sum(-2)
        return _bounded_vector(result, 1.).masked_fill(~active[:, :, None, None], 0.)


class DiscoveryGeometryModel(nn.Module):
    """Champion mean plus zero-initialized, physically decoded correction.

    ``field_residual`` uses proposed future vector interactions and observed field
    descriptors. ``inertial_control`` integrates learned bounded tangential
    acceleration and angular velocity with evolving velocity/heading. Its added
    displacement is controlled motion minus the observed constant-velocity
    reference, so zero controls exactly preserve the full source proposal.
    This velocity/heading is an auxiliary inertial state, not the final path's
    velocity. Heading follows its nonzero motion direction; signed braking may
    reverse motion and heading together. At zero speed its direction persists.
    Field descriptors instead follow the actual corrected proposal path, using
    its position and backward-difference velocity at the start of each step.

    Forward emits source-normalized displacement mean[B,P,H,2] plus dummy zeros
    raw_variance[B,P,H,2], auxiliary_mean/auxiliary_raw_variance[B,P,H,4].
    All observation access passes through observation_inputs. Labels are used
    only by training_objective; target_mask must equal the request mask exactly.
    ``generator`` is accepted for the trainer interface and unused (deterministic).
    """

    def __init__(self, hidden_dim=256, horizon=48, direction='field_residual', *,
                 feature_multiplier=64, decoder_dim=32, layers=3, heads=8,
                 dropout=0.05, geometry_dim=64, proposal_weight=0.1,
                 residual_limit=5., max_acceleration=8., max_turn_rate=2.):
        super().__init__()
        if direction not in DIRECTIONS:
            raise ValueError(f'direction must be one of {DIRECTIONS}; energy_refinement is deferred')
        if type(horizon) is not int or not 1 <= horizon <= 128:
            raise ValueError('horizon must be an integer in 1..128')
        if type(geometry_dim) is not int or not 1 <= geometry_dim <= 1024:
            raise ValueError('geometry_dim must be an integer in 1..1024')
        self.direction, self.horizon, self.hidden_dim = direction, horizon, hidden_dim
        self.proposal_weight = _positive(proposal_weight, 'proposal_weight', zero=True)
        self.residual_limit = _positive(residual_limit, 'residual_limit')
        self.max_acceleration = _positive(max_acceleration, 'max_acceleration')
        self.max_turn_rate = _positive(max_turn_rate, 'max_turn_rate')
        self.frame_seconds = 0.1
        self.backbone = ChampionModel(hidden_dim=hidden_dim, horizon=horizon,
                                     feature_multiplier=feature_multiplier, decoder_dim=decoder_dim,
                                     layers=layers, heads=heads, dropout=dropout)
        if direction == 'field_residual':
            self.vector_residual = _PhysicalVectorResidual(hidden_dim, geometry_dim)
        else:
            # State: v(2), heading(2), controlled residual(2), proposal residual(2),
            # clock(3), observed field features(11), field-present flag(1).
            self.control = nn.Sequential(nn.Linear(hidden_dim + 23, geometry_dim), nn.SiLU(),
                                          nn.Linear(geometry_dim, 2))
            nn.init.zeros_(self.control[-1].weight)
            nn.init.zeros_(self.control[-1].bias)

    def _clock(self, data):
        lengths = data['forecast_horizon']
        shift = data.get('forecast_shift', torch.zeros_like(lengths))
        if (shift.shape != lengths.shape or shift.device != lengths.device
                or shift.dtype not in (torch.int32, torch.int64) or (shift < 0).any()):
            raise ValueError('forecast_shift must be nonnegative integer [B] on observation device')
        elapsed = torch.arange(1, self.horizon + 1, device=lengths.device).float()[None] * 0.1
        elapsed = elapsed.expand(lengths.shape[0], -1)
        # Time until pass changes a conditioning clock only; physical integration
        # always starts at the supplied latest observation and takes H * 0.1 s.
        return torch.stack((elapsed, elapsed - shift.float()[:, None] * 0.1,
                            lengths.float()[:, None] * 0.1 - elapsed), -1) / 5.

    def _proposal(self, data, active, observed):
        source = self.backbone
        b, p = active.shape
        padded = lambda value, valid: torch.where(valid[..., None], value,
            value.masked_fill(~torch.isfinite(value), 0.).detach())
        dynamic = padded(data['dynamic'], observed).permute(0, 1, 3, 2).reshape(b * p, 10, 20)
        static = padded(data['static'], active).reshape(b * p, 12, 1)
        state = source.merge_layer(torch.cat((source.sequence_stem(dynamic)[..., -1:],
                                             source.feature_stem(static)), 1))
        context = source.encoder(state.reshape(b, p, self.hidden_dim).contiguous(), key_padding_mask=~active)
        decoded = source.pred_sequence_layer(context.reshape(b * p, self.hidden_dim, 1))
        hidden = source.head.model(decoded.reshape(b * p, source.decoder_dim, self.horizon))
        mean = source.head.head_mu(hidden).reshape(b, p, 2, self.horizon).permute(0, 1, 3, 2).contiguous()
        return mean, context.masked_fill(~active[..., None], 0.)

    def _rollout(self, context, proposal, geometry, active, clock, metadata):
        """Semi-implicit 0.1-second integration; returns residual, v and controls.

        Dynamics coefficients have units yards/s^2 and radians/s respectively.
        Current auxiliary velocity/heading/residual feed each next control.
        Field position and velocity come from the previous corrected proposal
        frame (the observed origin/velocity for the first step), not the
        auxiliary inertial trajectory. Horizon <=128. No detach: forecasting
        gradients traverse every step. Signed tangential acceleration can cross
        zero speed without clipping; heading then follows the reversed velocity.
        """
        v0 = geometry['velocities'].float()
        velocity = v0
        facing = geometry['orientation'].float()
        fallback = torch.zeros_like(facing)
        fallback[..., 0] = 1.
        facing_norm = torch.linalg.vector_norm(facing, dim=-1, keepdim=True)
        facing = torch.where(facing_norm > 1e-6, facing / facing_norm.clamp_min(1e-6), fallback)
        speed = torch.linalg.vector_norm(velocity, dim=-1, keepdim=True)
        denominator = torch.where(speed > 0, speed, torch.ones_like(speed))
        heading = torch.where(speed > 0, velocity / denominator, facing)
        residual = torch.zeros_like(v0)
        residuals, velocities, controls = [], [], []
        b, p = active.shape
        origin = geometry['positions'].float()
        for step in range(self.horizon):
            if step == 0:
                position = origin
                path_velocity = v0
            else:
                position = origin + proposal[:, :, step - 1] + residual
                previous_proposal = (proposal[:, :, step - 2] if step > 1
                                     else torch.zeros_like(v0))
                # Previous corrected path difference: proposal increment plus
                # the last residual increment dt * (auxiliary_velocity - v0).
                path_velocity = (proposal[:, :, step - 1] - previous_proposal) / 0.1 + velocity - v0
            field = context.new_zeros(b, p, 11)
            field_present = context.new_zeros(b, p, 1)
            if metadata is not None:
                field = _field_features(position[:, :, None], path_velocity[:, :, None], metadata)[0][:, :, 0]
                field_present = torch.ones_like(field_present)
            state = torch.cat((context, velocity / 10., heading, residual / 25.,
                               (proposal[:, :, step] - v0 * ((step + 1) * 0.1)) / 25.,
                               clock[:, None, step].expand(-1, p, -1), field, field_present), -1)
            raw = self.control(state).float().tanh()
            acceleration = raw[..., :1] * self.max_acceleration
            turn_rate = raw[..., 1:] * self.max_turn_rate
            angle = turn_rate * 0.1
            cosine, sine = angle.cos(), angle.sin()
            rotate = lambda value: torch.cat((cosine * value[..., :1] - sine * value[..., 1:],
                                              sine * value[..., :1] + cosine * value[..., 1:]), -1)
            turned_heading = rotate(heading)
            velocity = rotate(velocity) + acceleration * 0.1 * turned_heading
            speed = torch.linalg.vector_norm(velocity, dim=-1, keepdim=True)
            # Exact rest has no motion direction: retain the turned heading.
            # Use one only in the unselected zero-speed division branch; no
            # speed floor or braking clip conceals an actual reversal.
            denominator = torch.where(speed > 0, speed, torch.ones_like(speed))
            heading = torch.where(speed > 0, velocity / denominator, turned_heading)
            residual = residual + (velocity - v0) * 0.1
            residuals.append(residual.masked_fill(~active[..., None], 0.))
            velocities.append(velocity.masked_fill(~active[..., None], 0.))
            controls.append(torch.cat((acceleration, turn_rate), -1).masked_fill(~active[..., None], 0.))
        return torch.stack(residuals, 2), torch.stack(velocities, 2), torch.stack(controls, 2)

    def _predict(self, batch):
        data = observation_inputs(batch)
        _, active, observed = validate_observations(data)
        mask = request_mask(data, self.horizon)
        if active.shape[1] > 64:
            raise ValueError('At most 64 player slots are supported')
        metadata = _field_metadata(data, required=self.direction == 'field_residual')
        clock = self._clock(data)
        geometry, ball, _ = latest_geometry(data)
        normalized, context = self._proposal(data, active, observed)
        proposal = normalized.float() * data['target_std'].float() + data['target_mean'].float()
        proposal = proposal.masked_fill(~active[:, :, None, None], 0.)
        if self.direction == 'field_residual':
            position = geometry['positions'][:, :, None].float() + proposal
            previous = torch.cat((torch.zeros_like(proposal[:, :, :1]), proposal[:, :, :-1]), 2)
            velocity = (proposal - previous) / 0.1
            vector = self.vector_residual(context, position, velocity, geometry['orientation'].float(),
                                          ball.float(), active, clock, metadata)
            correction = self.residual_limit * (clock[:, None, :, :1] * 5. / 2.).tanh() * vector
        else:
            correction, _, _ = self._rollout(context, proposal, geometry, active, clock, metadata)
        # Decode physical displacement with exactly one center subtraction and
        # scale division. Zero-correction algebra matches the source mean.
        mean = displacement_to_mean(proposal + correction, data)
        mean = mean.masked_fill(~active[:, :, None, None], 0.)
        output = {'mean': mean, 'raw_variance': torch.zeros_like(mean),
                  'auxiliary_mean': mean.new_zeros(*mean.shape[:-1], 4),
                  'auxiliary_raw_variance': mean.new_zeros(*mean.shape[:-1], 4)}
        return output, normalized, mask, data

    def forward(self, batch):
        return self._predict(batch)[0]

    def training_objective(self, batch, generator=None):
        """Exact request supervision; targets are source-normalized displacement.

        Returned scalar tensors: loss, physical_mse, proposal_mse,
        weighted_proposal_mse. The generator is deliberately unused.
        Nonfinite unrequested labels are allowed and never enter arithmetic.
        """
        data = observation_inputs(batch)
        mask = request_mask(data, self.horizon)
        label_mask = batch['target_mask']
        target = batch['target']
        if (label_mask.shape != mask.shape or label_mask.dtype != torch.bool
                or label_mask.device != mask.device or not torch.equal(label_mask, mask)):
            raise ValueError('target_mask must exactly equal forecast request mask')
        if (target.shape != (*mask.shape, 2) or target.device != mask.device
                or not target.is_floating_point() or not torch.isfinite(target[mask]).all()):
            raise ValueError('target must contain finite requested normalized displacement [B,P,H,2]')
        output, proposal, _, _ = self._predict(data)
        scale = data['target_std'].float()
        labels = target[mask].float()
        physical_mse = ((output['mean'][mask].float() - labels) * scale).square().mean()
        proposal_mse = ((proposal[mask].float() - labels) * scale).square().mean()
        weighted = self.proposal_weight * proposal_mse
        result = {'loss': physical_mse + weighted, 'physical_mse': physical_mse,
                  'proposal_mse': proposal_mse, 'weighted_proposal_mse': weighted}
        if any(not torch.isfinite(value) for value in result.values()):
            raise ValueError('Nonfinite geometry objective')
        return result
