"""Champion temporal CNN/player Transformer in a landing-centered coordinate system."""

import torch
from torch import nn

from nfl_champion import ChampionModel
from nfl_exploration_common import displacement_to_mean, request_mask
from nfl_leading_objectives import leading_objective


# Geometry is centered at zero. Each vector has one scale for both components.
POSITION_YARDS = 25.
FIELD_YARDS = 60.
SPEED_YARDS_PER_SECOND = 5.
OUTPUT_YARDS = 4.
FIELD_WIDTH = 53.3
FIELD_LENGTH = 120.
GOAL_INSET = 10.


def _project(vector, basis):
    """Dot with the two basis rows, preserving all intermediate leading axes."""
    axes = basis.reshape(basis.shape[0], *([1] * (vector.ndim - 2)), 2, 2)
    return (vector.unsqueeze(-2) * axes).sum(-1)


def _restore(local, basis):
    axes = basis.reshape(basis.shape[0], *([1] * (local.ndim - 2)), 2, 2)
    return (local.unsqueeze(-1) * axes).sum(-2)


def _tensor(batch, name, shape, reference, valid=None):
    value = batch[name]
    if value.shape != shape or value.device != reference.device or not value.is_floating_point():
        raise ValueError(f'{name} must be floating {shape} on the observation device')
    if valid is not None:
        value = value.masked_fill(~valid.unsqueeze(-1), 0.)
    value = value.to(reference.dtype)
    if not torch.isfinite(value).all():
        raise ValueError(f'Nonfinite valid {name}')
    return value


def _field_geometry(corners, axes):
    """Verify the semantic corner order and axes, including reflected fields."""
    x, y = axes.unbind(1)
    edges = corners.roll(-1, dims=1) - corners
    expected = torch.stack((FIELD_LENGTH*x, FIELD_WIDTH*y, -FIELD_LENGTH*x, -FIELD_WIDTH*y), 1)
    identity = torch.eye(2, device=axes.device, dtype=axes.dtype).expand(axes.shape[0], -1, -1)
    if (not torch.allclose(_project(axes, axes), identity, rtol=0, atol=2e-4)
            or not torch.allclose(edges, expected, rtol=1e-5, atol=2e-3)):
        raise ValueError('Field corners and unit axes must describe the same ordered 120 by 53.3 yard field')
    # Normalize the offensive axis after validation to define a unit field when
    # augmentations introduce small FP32 errors in the supplied axes.
    axis = x / torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    parity = (x[:, 0]*y[:, 1] - x[:, 1]*y[:, 0]).sign().unsqueeze(-1)
    sideline_low = (corners[:, 0] + corners[:, 1]) * .5
    sideline_high = (corners[:, 3] + corners[:, 2]) * .5
    goal_near = (corners[:, 0] + corners[:, 3]) * .5 + GOAL_INSET*axis
    goal_far = (corners[:, 1] + corners[:, 2]) * .5 - GOAL_INSET*axis
    return axis, parity, torch.stack((sideline_low, sideline_high, goal_near, goal_far), dim=1)


def frame_inputs(batch, frame):
    """Build the ten dynamic and twelve static champion channels and twelve field channels.

    The pass basis has its origin at the ball and x from the last observed passer
    position toward the ball. Its handedness follows the observed ordered field.
    The field control translates in the supplied field-coordinate chart and
    applies no rotation, including after augmentation. In pass mode a rigid
    rotation, shift or reflection of the entire scene preserves local features.
    """
    if frame not in ('pass', 'field'):
        raise ValueError('frame must be pass or field')
    actors, history = batch['player_mask'], batch['history_mask']
    if actors.ndim != 2 or actors.dtype != torch.bool or min(actors.shape) == 0:
        raise ValueError('player_mask must be nonempty bool [B,P]')
    b, p = actors.shape
    if (history.shape != (b, 20) or history.dtype != torch.bool or history.device != actors.device
            or not history.any(1).all() or not actors.any(1).all()):
        raise ValueError('Each play needs real players and at least one observed history frame')
    visible = actors[:, :, None] & history[:, None, :]
    dtype = torch.float64 if batch['positions'].dtype == torch.float64 else torch.float32
    ref = torch.empty((), device=actors.device, dtype=dtype)
    pos, vel, facing = (_tensor(batch, name, (b, p, 20, 2), ref, visible)
                        for name in ('positions', 'velocities', 'orientation'))
    # Only roles, normalized request length and original frame shift are scalar.
    # Rebuild every coordinate from observations instead of rotating z-scores.
    static = batch['static']
    if static.shape != (b, p, 12) or static.device != ref.device or not static.is_floating_point():
        raise ValueError('static must be floating [B,P,12] on the observation device')
    scalar = static[..., :6].masked_fill(~actors[..., None], 0.).to(dtype)
    roles = scalar[..., :4]
    if (not torch.isfinite(scalar).all() or not ((roles == 0) | (roles == 1)).all()
            or not torch.equal(roles.sum(-1), actors.to(dtype))):
        raise ValueError('Expected finite scalars and one-hot roles for each observed player')
    receiver, passer = roles[..., 1].bool(), roles[..., 2].bool()
    if not ((receiver.sum(1) == 1) & (passer.sum(1) == 1)).all():
        raise ValueError('Expected exactly one observed passer and targeted receiver in each play')
    ball = _tensor(batch, 'ball', (b, 2), ref)
    axes = _tensor(batch, 'field_axes', (b, 2, 2), ref)
    corners = _tensor(batch, 'field_corners', (b, 4, 2), ref)
    field_x, parity, landmarks = _field_geometry(corners, axes)

    last = torch.arange(20, device=ref.device).expand(b, -1).masked_fill(~history, -1).amax(1)
    current = pos.gather(2, last[:, None, None, None].expand(-1, p, 1, 2)).squeeze(2)
    throw = ball - current[passer]
    length = torch.linalg.vector_norm(throw, dim=-1, keepdim=True)
    degenerate = length == 0
    if frame == 'pass':
        x = torch.where(degenerate, field_x, throw / length.masked_fill(degenerate, 1.))
        y = torch.stack((-x[:, 1], x[:, 0]), dim=-1) * parity
        basis = torch.stack((x, y), dim=1)
    else:
        basis = torch.eye(2, dtype=dtype, device=ref.device).expand(b, -1, -1)

    local = _project(pos - ball[:, None, None], basis) / POSITION_YARDS
    direction = _project(facing, basis)
    velocity = _project(vel, basis) / SPEED_YARDS_PER_SECOND
    receiver_offset = local[receiver][:, None] - local
    dynamic = torch.cat((local, direction.flip(-1), -local, receiver_offset, velocity.flip(-1)), dim=-1)
    dynamic = dynamic.masked_fill(~visible[..., None], 0.)
    latest = _project(current - ball[:, None], basis) / POSITION_YARDS
    passer_local = latest[passer][:, None].expand_as(latest)
    actor_static = torch.cat((scalar, passer_local, torch.zeros_like(latest), latest), -1)
    actor_static = actor_static.masked_fill(~actors[..., None], 0.)
    field = torch.cat((_project(axes, basis).flatten(1),
                       (_project(landmarks - ball[:, None], basis)/FIELD_YARDS).flatten(1)), dim=1)
    return dict(dynamic=dynamic, static=actor_static, field=field, basis=basis,
                player_mask=actors, coincident=degenerate.squeeze(-1))


class PassFrameModel(nn.Module):
    """Direct trajectory prediction in the ball-centered pass or field frame.

    A shared bias-free field projection joins the static stem before its original
    BatchNorm. All champion temporal, interaction and direct mean decoder layers
    retain their original sizes. Fixed isotropic units require no feature refit.
    Both modes have identical parameter shapes and initial state at equal seeds.
    """

    def __init__(self, hidden_dim=256, horizon=48, *, frame='pass', feature_multiplier=64,
                 decoder_dim=32, layers=3, heads=8, dropout=.05):
        super().__init__()
        if frame not in ('pass', 'field'):
            raise ValueError('frame must be pass or field')
        self.frame, self.horizon = frame, horizon
        self.backbone = ChampionModel(hidden_dim=hidden_dim, horizon=horizon,
                                      feature_multiplier=feature_multiplier, decoder_dim=decoder_dim,
                                      layers=layers, heads=heads, dropout=dropout)
        self.field_projection = nn.Linear(12, feature_multiplier, bias=False)

    def forward(self, batch):
        data = frame_inputs(batch, self.frame)
        actors = data['player_mask']
        b, p = actors.shape
        body = self.backbone
        seq = data['dynamic'].transpose(2, 3).reshape(b*p, 10, 20)
        temporal = body.sequence_stem(seq)[:, :, -1:]
        base_static = body.feature_stem[0](data['static'].reshape(b*p, 12, 1))
        field = self.field_projection(data['field'])[:, None].expand(-1, p, -1).masked_fill(~actors[..., None], 0.)
        static = body.feature_stem[2](body.feature_stem[1](base_static + field.reshape_as(base_static)))
        merged = body.merge_layer(torch.cat((temporal, static), dim=1)).reshape(b, p, body.hidden_dim)
        context = body.encoder(merged, key_padding_mask=~actors)
        clock = body.pred_sequence_layer(context.reshape(b*p, body.hidden_dim, 1))
        decoded = body.head.model(clock.reshape(b*p, body.decoder_dim, self.horizon))
        local = body.head.head_mu(decoded).transpose(1, 2).reshape(b, p, self.horizon, 2)
        if local.dtype in (torch.float16, torch.bfloat16):
            local = local.float()
        displacement = _restore(local * OUTPUT_YARDS, data['basis'])
        for name in ('target_mean', 'target_std'):
            value = batch[name]
            if (value.shape != (2,) or value.device != local.device or not value.is_floating_point()
                    or value.requires_grad or not torch.isfinite(value).all()):
                raise ValueError(f'{name} must be fixed finite floating [2]')
        if not (batch['target_std'] > 0).all():
            raise ValueError('target_std must be positive')
        mean = displacement_to_mean(displacement, batch).masked_fill(~actors[:, :, None, None], 0.)
        auxiliary = mean.new_zeros(b, p, self.horizon, 4)
        return dict(mean=mean, raw_variance=torch.zeros_like(mean), auxiliary_mean=auxiliary,
                    auxiliary_raw_variance=torch.zeros_like(auxiliary))

    def training_objective(self, batch, generator=None):
        expected = request_mask(batch, self.horizon)
        mask = batch['target_mask']
        if mask.dtype != torch.bool or mask.device != expected.device or not torch.equal(mask, expected):
            raise ValueError('target_mask must exactly match the given request layout')
        return leading_objective(self(batch), batch, kind='temporal_huber', delta_yards=.5, time_decay=.03)
