"""Common source-numerical inputs for controlled leading-method reconstructions.

The champion's checksum-pinned dataset supplies its original feature/target
normalization, augmented prediction boundary and motion targets. Physical
geometry and exact history masks are exposed to alternative interaction models.
Each sample's augmentations are seeded by seed/pass/index, not worker timing.
The archived statistics are retained and have unknown fitting provenance.
"""
import random

import numpy as np
import torch
from torch.utils.data import Dataset, default_collate

from nfl_route_history import FEATURES, landmark_histories


class LeadingPlayDataset(Dataset):
    def __init__(self, reference, configuration, frame, data, train=False, seed=0, *, include_route_history=False):
        source_class = reference['TrainDataset']

        class GeometryDataset(source_class):
            def __flipud__(self, i_data, o_data, ball_land_xy):
                before = i_data[..., :2].copy()
                history, future, ball = super().__flipud__(i_data, o_data, ball_land_xy)
                flipped = before.copy()
                flipped[..., 1] = 53.3 - flipped[..., 1]
                same = np.array_equal(history[..., :2], before)
                reflected = np.allclose(history[..., :2], flipped, rtol=0, atol=1e-5)
                if same and not reflected:
                    pass
                elif reflected and not same:
                    self.last_field_corners[:, 1] = 53.3 - self.last_field_corners[:, 1]
                elif not same:
                    raise ValueError('Cannot identify source field reflection')
                elif self.flipud_rate:
                    raise ValueError('Degenerate history cannot identify source field reflection')
                return history, future, ball

            def __rotation__(self, i_data, o_data, ball_land_xy):
                center = i_data[:, -1, :2].mean(axis=0).copy()
                history, future, ball, angle = super().__rotation__(i_data, o_data, ball_land_xy)
                rotation = np.array([[np.cos(angle), -np.sin(angle)],
                                     [np.sin(angle), np.cos(angle)]])
                self.last_field_corners = (self.last_field_corners - center) @ rotation.T + center
                return history, future, ball, angle

            def __frame_shift__(self, i_data, o_data):
                history, future, shift = super().__frame_shift__(i_data, o_data)
                # This records known pass timing, not elapsed displacement
                # since the new forecast origin. Source augmentation/RNG is
                # otherwise unchanged.
                self.last_forecast_shift = int(shift)
                return history, future, shift

            def __xy_shift__(self, i_data, o_data, ball_land_xy):
                before = ball_land_xy.copy()
                history, future, ball = super().__xy_shift__(i_data, o_data, ball_land_xy)
                self.last_field_corners += ball - before
                # This is the final augmentation in the pinned source. The
                # geometry exactly matches the features built immediately after.
                self.last_geometry = (history.copy(), ball.copy())
                return history, future, ball

        self.source = GeometryDataset(frame, data, configuration, is_train=train)
        self.include_route_history = include_route_history
        if include_route_history and tuple(self.source.ext_feat_names[4:8]) != FEATURES:
            raise ValueError('Unexpected relative feature channels')
        self.reference, self.configuration = reference, configuration
        self.frame, self.data = frame.reset_index(drop=True), data
        self.train, self.seed, self.epoch = train, seed, 0
        self.target_mean = np.array([reference['target_mean'][key] for key in ('dx', 'dy')])
        self.target_std = np.array([reference['target_std'][key] for key in ('dx', 'dy')])
        self.auxiliary_mean = np.array([reference['target_mean'][key] for key in ('sx', 'sy', 'ax', 'ay')])
        self.auxiliary_std = np.array([reference['target_std'][key] for key in ('sx', 'sy', 'ax', 'ay')])

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        self.source.last_geometry = None
        self.source.last_forecast_shift = 0
        # Already direction-unified by the source: corners carry semantic order.
        self.source.last_field_corners = np.array([[0., 0.], [120., 0.],
                                                  [120., 53.3], [0., 53.3]])
        python_state, numpy_state = random.getstate(), np.random.get_state()
        seed = int(np.random.SeedSequence([self.seed, self.epoch, index]).generate_state(1)[0])
        try:
            random.seed(seed)
            np.random.seed(seed)
            sample = self.source[index]
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
        if self.train:
            if self.source.last_geometry is None:
                raise RuntimeError('Pinned source augmentation no longer ends with global translation')
            history, ball = self.source.last_geometry
        else:
            item = self.data[self.frame.game_play_id.iloc[index]]
            history, ball = item['i_data'], item['ball_land_xy']
        players, frames = history.shape[:2]
        if players != int(sample['num_player_input']) or not 2 <= frames:
            raise ValueError('Augmented geometry disagrees with source player/history count')
        window = history[:, -20:]
        length = window.shape[1]
        positions = np.zeros((22, 20, 2), dtype=np.float32)
        raw_motion = np.zeros((22, 20, 6), dtype=np.float32)
        raw_motion[:players, -length:] = window
        velocities, orientation = np.zeros_like(positions), np.zeros_like(positions)
        positions[:players, -length:] = window[..., :2]
        direction, facing = np.deg2rad(window[..., 4]), np.deg2rad(window[..., 5])
        velocities[:players, -length:] = np.stack([np.cos(direction), np.sin(direction)], axis=-1) * window[..., 2:3]
        orientation[:players, -length:] = np.stack([np.cos(facing), np.sin(facing)], axis=-1)
        corners = self.source.last_field_corners
        axes = np.stack(((corners[1] - corners[0]) / 120.,
                         (corners[3] - corners[0]) / 53.3))
        extra = {}
        if self.include_route_history:
            receiver, = np.flatnonzero(sample['static_feat'][:players,1].numpy() == 1)
            extra['route_landmarks'] = torch.from_numpy(landmark_histories(
                history[..., :2], ball, receiver, self.source.feat_mean[4:8], self.source.feat_std[4:8]))
        return {**extra, 'dynamic': sample['dynamic_feat'].permute(1, 2, 0).contiguous(),
                'field_corners': torch.tensor(corners, dtype=torch.float32),
                'field_axes': torch.tensor(axes, dtype=torch.float32),
                'static': sample['static_feat'], 'player_mask': torch.arange(22) < players,
                'history_mask': torch.arange(20) >= 20 - length,
                'positions': torch.from_numpy(positions), 'velocities': torch.from_numpy(velocities),
                'orientation': torch.from_numpy(orientation),
                # Canonical x/y, speed, acceleration and mathematical-degree
                # motion/facing angles, captured after the source augmentation.
                'raw_motion': torch.from_numpy(raw_motion),
                'ball': torch.as_tensor(ball, dtype=torch.float32),
                'target': sample['target_xy'].permute(1, 2, 0).contiguous(),
                'auxiliary_target': sample['target_sa'].permute(1, 2, 0).contiguous(),
                'target_mask': sample['target_mask'][0].bool(),
                'target_mean': torch.from_numpy(self.target_mean.astype(np.float32)),
                'target_std': torch.from_numpy(self.target_std.astype(np.float32)),
                # Requested players/horizon are known evaluation metadata. They
                # permit conditional generative layouts without reading labels.
                'requested_player_mask': torch.arange(22) < int(sample['num_player_output']),
                'forecast_horizon': sample['num_frame_output'].long(),
                'forecast_shift': torch.tensor(self.source.last_forecast_shift, dtype=torch.int64),
                'index': torch.tensor(index)}


def leading_collate(samples):
    """Keep common displacement scales as [2], while stacking per-play tensors."""
    for name in ('target_mean', 'target_std'):
        if any(not torch.equal(sample[name], samples[0][name]) for sample in samples):
            raise ValueError('Inconsistent target normalization within a batch')
    batch = default_collate([{key: value for key, value in sample.items()
                              if key not in ('target_mean', 'target_std')} for sample in samples])
    batch.update({name: samples[0][name] for name in ('target_mean', 'target_std')})
    return batch


def reference_rows(dataset, predictions):
    """Decode every requested key against independent raw float64 coordinates."""
    import pandas as pd
    frames = []
    for index, prediction in enumerate(predictions):
        item = dataset.data[dataset.frame.game_play_id.iloc[index]]
        players, horizon = item['o_data'].shape[:2]
        rows = item['o_df']
        xy = prediction[:players, :horizon].reshape(-1, 2).astype(np.float64)
        xy = xy * dataset.target_std + dataset.target_mean + rows[['x_last', 'y_last']].to_numpy()
        if rows.play_direction.iloc[0] == 'left':
            xy = np.array([120.0, 53.3]) - xy
        frame = rows[['game_id', 'play_id', 'nfl_id', 'frame_id', 'week',
                      'original_x', 'original_y', 'play_direction']].copy()
        frame = frame.rename(columns={'original_x': 'x', 'original_y': 'y'})
        frame[['pred_x', 'pred_y']] = xy
        frames.append(frame)
    if len(predictions) != len(dataset):
        raise ValueError('Validation prediction count does not match play count')
    result = pd.concat(frames, ignore_index=True)
    if result.duplicated(['game_id', 'play_id', 'nfl_id', 'frame_id']).any():
        raise ValueError('Duplicated validation player-frame predictions')
    if not np.isfinite(result[['x', 'y', 'pred_x', 'pred_y']]).all().all():
        raise ValueError('Nonfinite original-coordinate validation predictions')
    return result
