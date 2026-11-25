"""Validated play tensors and geometric augmentation for neural experiments.

The model design follows chack3's archived version 13; this is a controlled
reimplementation. Scaling uses fixed field/motion units, not fitted full-season
statistics. Raw NFL headings are clockwise from +y; vectors are transformed
directly so rotations and reflections cannot disagree with angle conventions.
"""

from pathlib import Path
import hashlib
import json
import pickle

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

import nfl_data as nd


FIELD = np.array([120.0, 53.3], dtype=np.float32)
ROLES = ['Defensive Coverage', 'Targeted Receiver', 'Passer', 'Other Route Runner']
EXCLUDED_PLAYS = {
    (2023091100, 3167), (2023122100, 1450),  # 94- and 55-frame outputs
    (2023091001, 3216), (2023112606, 4180), (2023121009, 3594),  # missing passer
}
FORMAT_VERSION = 1
TARGET_SCALE = 4.0
AUXILIARY_SCALE = np.array([0.4, 0.4, 0.04, 0.04], dtype=np.float32)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def build_sequence_cache(input_path, output_path, cache_path):
    """Validate all targets, then store explicit player/frame-aligned arrays."""
    cache_path = Path(cache_path)
    if cache_path.exists():
        raise FileExistsError(f'Cache already exists: {cache_path}')
    inputs = pd.read_parquet(input_path)
    outputs = pd.read_parquet(output_path)
    key = nd.PLAYER_KEY
    if inputs.duplicated(nd.FRAME_KEY).any():
        raise ValueError('Duplicate historical player/frame keys')
    last = inputs.sort_values(nd.FRAME_KEY).drop_duplicates(key, keep='last')
    coverage = nd.validate_target_coverage(last, outputs)
    if not np.isfinite(inputs[['x', 'y', 's', 'dir', 'o', 'ball_land_x', 'ball_land_y']]).all().all():
        raise ValueError('Non-finite sequence inputs')
    if not np.isfinite(outputs[['x', 'y']]).all().all():
        raise ValueError('Non-finite sequence targets')
    outputs = outputs.sort_values(nd.FRAME_KEY)
    output_groups = {k: v for k, v in outputs.groupby(['game_id', 'play_id'], sort=False)}
    plays, exclusions = [], []
    for play_key, group in inputs.groupby(['game_id', 'play_id'], sort=True):
        play_key = tuple(int(v) for v in play_key)
        if play_key in EXCLUDED_PLAYS:
            exclusions.append({'game_id': play_key[0], 'play_id': play_key[1],
                               'week': int(group.week.iloc[0]),
                               'horizon': int(group.num_frames_output.iloc[0])})
            continue
        group = group.sort_values(['nfl_id', 'frame_id'])
        info = group.drop_duplicates('nfl_id', keep='last').copy()
        # An explicit nfl_id map is used for BOTH historical and future arrays.
        info = info.sort_values(['player_to_predict', 'nfl_id'], ascending=[False, True])
        ids = info.nfl_id.to_numpy(dtype=np.int64)
        frames = np.sort(group.frame_id.unique())
        if len(ids) > 22 or len(frames) < 2:
            raise ValueError(f'Unsupported players/history in {play_key}')
        if not np.array_equal(frames, np.arange(frames[0], frames[-1] + 1)):
            raise ValueError(f'Gapped historical clock in {play_key}')
        index = pd.MultiIndex.from_product([ids, frames], names=['nfl_id', 'frame_id'])
        aligned = group.set_index(['nfl_id', 'frame_id']).reindex(index)
        if aligned.x.isna().any():
            raise ValueError(f'Incomplete player histories in {play_key}')
        for column in ['player_role', 'player_to_predict', 'num_frames_output', 'play_direction']:
            if group.groupby('nfl_id')[column].nunique().gt(1).any():
                raise ValueError(f'Changing metadata {column} in {play_key}')
        if info.play_direction.nunique() != 1 or info.num_frames_output.nunique() != 1:
            raise ValueError(f'Inconsistent play metadata in {play_key}')
        num_target = int(info.player_to_predict.sum())
        horizon = int(info.num_frames_output.iloc[0])
        if not 1 <= horizon <= 48 or num_target == 0:
            raise ValueError(f'Invalid retained horizon/targets in {play_key}')
        role = info.player_role.map({name: i for i, name in enumerate(ROLES)})
        if role.isna().any() or role.eq(2).sum() != 1 or role.eq(1).sum() != 1:
            raise ValueError(f'Invalid passer/receiver roles in {play_key}')
        raw = aligned[['x', 'y', 's', 'dir', 'o']].to_numpy(np.float32).reshape(len(ids), len(frames), 5)
        angle = np.deg2rad(raw[..., 3:5])
        # Physical vectors preserve the NFL convention: vx=s*sin(dir), vy=s*cos(dir).
        motion = np.stack([np.sin(angle[..., 0]), np.cos(angle[..., 0])], axis=-1) * raw[..., 2:3]
        orientation = np.stack([np.sin(angle[..., 1]), np.cos(angle[..., 1])], axis=-1)
        history = np.concatenate([raw[..., :2], motion, orientation], axis=-1)
        future_index = pd.MultiIndex.from_product([ids[:num_target], np.arange(1, horizon + 1)], names=['nfl_id', 'frame_id'])
        future = output_groups[play_key].set_index(['nfl_id', 'frame_id']).reindex(future_index)
        target = future[['x', 'y']].to_numpy(np.float32).reshape(num_target, horizon, 2)
        original_target = target.copy()
        if not np.isfinite(target).all():
            raise ValueError(f'Misaligned future targets in {play_key}')
        ball_values = group[['ball_land_x', 'ball_land_y']].drop_duplicates().to_numpy(np.float32)
        if len(ball_values) != 1:
            raise ValueError(f'Inconsistent landing point in {play_key}')
        ball = ball_values[0]
        left = info.play_direction.iloc[0] == 'left'
        if left:
            history[..., :2] = FIELD - history[..., :2]
            history[..., 2:6] *= -1
            target = FIELD - target
            ball = FIELD - ball
        plays.append({'key': play_key, 'week': int(info.week.iloc[0]), 'ids': ids,
                      'history': history.astype(np.float32), 'future': target,
                      'original_future': original_target,
                      'roles': role.to_numpy(np.int64), 'ball': ball, 'left': bool(left)})
        if len(plays) % 2000 == 0:
            print(f'Cached {len(plays)} / 14103 retained plays', flush=True)
    metadata = {'format_version': FORMAT_VERSION, 'input_sha256': sha256(input_path),
                'output_sha256': sha256(output_path), 'coverage_before_exclusions': coverage,
                'exclusions': exclusions, 'retained_plays': len(plays),
                'retained_target_rows': sum(p['future'].shape[0] * p['future'].shape[1] for p in plays),
                'fixed_target_scale_yards': TARGET_SCALE,
                'dynamic_features': ['x', 'y', 'orientation_y', 'orientation_x',
                                     'ball_dx', 'ball_dy', 'receiver_dx', 'receiver_dy', 'velocity_y', 'velocity_x']}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_suffix('.partial')
    with temporary.open('wb') as stream:
        pickle.dump({'metadata': metadata, 'plays': plays}, stream, protocol=5)
    temporary.replace(cache_path)
    cache_path.with_suffix('.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps(metadata, indent=2), flush=True)


def transform_play(history, future, ball, rotation=0.0, reflect_y=False):
    """Transform coordinates and physical vectors consistently; inputs stay intact."""
    history, future, ball = history.copy(), future.copy(), ball.copy()
    c, s = np.cos(rotation), np.sin(rotation)
    matrix = np.array([[c, -s], [s, c]], dtype=np.float32)
    center = history[:, -1, :2].mean(axis=0)
    history[..., :2] = (history[..., :2] - center) @ matrix.T + center
    history[..., 2:4] = history[..., 2:4] @ matrix.T
    history[..., 4:6] = history[..., 4:6] @ matrix.T
    future = (future - center) @ matrix.T + center
    ball = (ball - center) @ matrix.T + center
    if reflect_y:
        history[..., 1] = FIELD[1] - history[..., 1]
        history[..., [3, 5]] *= -1
        future[..., 1] = FIELD[1] - future[..., 1]
        ball[1] = FIELD[1] - ball[1]
    return history, future, ball


class PlayDataset(Dataset):
    """Epoch/index-seeded augmentation independent of DataLoader worker timing."""

    def __init__(self, plays, train=False, seed=0, frame_shift=True, rotation=True,
                 flip=True, horizon=48):
        self.plays, self.train, self.seed = plays, train, seed
        self.frame_shift, self.rotation, self.flip = frame_shift, rotation, flip
        self.horizon, self.epoch = horizon, 0

    def __len__(self):
        return len(self.plays)

    def __getitem__(self, index):
        play = self.plays[index]
        history, future, ball = play['history'].copy(), play['future'].copy(), play['ball'].copy()
        p, t, _ = history.shape
        n, h, _ = future.shape
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, index]))
        shift = 0
        if self.train and self.frame_shift and rng.random() < 0.675:
            maximum = min(min(20, max(0, t - 5)) - 1, self.horizon - h)
            if maximum >= 1:
                shift = int(np.clip(np.round(abs(rng.normal(0, maximum / 3))), 0, maximum))
            if shift:
                future = np.concatenate([history[:n, -shift:, :2], future], axis=1)
                history = history[:, :-shift]
        if self.train:
            angle = rng.uniform(0, 2 * np.pi) if self.rotation and rng.random() < 0.5 else 0.0
            history, future, ball = transform_play(history, future, ball, angle,
                                                   self.flip and rng.random() < 0.5)
        h = future.shape[1]
        receiver = int(np.flatnonzero(play['roles'] == 1)[0])
        passer = int(np.flatnonzero(play['roles'] == 2)[0])
        coordinates = history[..., :2]
        # Common x/y scales preserve symmetry under 90-degree augmentation.
        dynamic = np.concatenate([(coordinates - FIELD / 2) / 25.0,
                                  history[..., [5, 4]], (ball - coordinates) / 20.0,
                                  (coordinates[receiver:receiver+1] - coordinates) / 20.0,
                                  history[..., [3, 2]] / 5.0], axis=-1)
        dynamic_pad = np.zeros((22, 20, 10), dtype=np.float32)
        window = dynamic[:, -20:]
        dynamic_pad[:p, -window.shape[1]:] = window
        static = np.zeros((22, 12), dtype=np.float32)
        static[:p, :4] = np.eye(4, dtype=np.float32)[play['roles']]
        static[:p, 4] = (h - 12) / 6.0
        static[:p, 5] = (shift - 3) / 3.0
        static[:p, 6:8] = (coordinates[passer, -1] - FIELD / 2) / 25.0
        static[:p, 8:10] = (ball - FIELD / 2) / 25.0
        static[:p, 10:12] = (coordinates[:, -1] - FIELD / 2) / 25.0
        last = coordinates[:n, -1:]
        target = np.zeros((22, self.horizon, 2), dtype=np.float32)
        target[:n, :h] = (future - last) / TARGET_SCALE
        augmented = np.concatenate([coordinates[:n, -2:], future], axis=1)
        velocity = np.diff(augmented, axis=1)
        acceleration = np.diff(velocity, axis=1)
        auxiliary = np.zeros((22, self.horizon, 4), dtype=np.float32)
        auxiliary[:n, :h] = np.concatenate([velocity[:, 1:], acceleration], axis=-1) / AUXILIARY_SCALE
        mask = np.zeros((22, self.horizon), dtype=bool)
        mask[:n, :h] = True
        return {'dynamic': torch.from_numpy(dynamic_pad), 'static': torch.from_numpy(static),
                'player_mask': torch.arange(22) < p, 'target': torch.from_numpy(target),
                'auxiliary_target': torch.from_numpy(auxiliary),
                'target_mask': torch.from_numpy(mask), 'index': torch.tensor(index)}


def validation_rows(plays, predictions):
    """Map each model output to original coordinates and explicit forecast keys."""
    records = []
    for play, prediction in zip(plays, predictions, strict=True):
        n, h, _ = play['future'].shape
        pred = prediction[:n, :h] * TARGET_SCALE + play['history'][:n, -1:, :2]
        truth = play.get('original_future', play['future'])
        if play['left']:
            pred = FIELD - pred
            if 'original_future' not in play:
                truth = FIELD - truth
        ids = np.repeat(play['ids'][:n], h)
        records.append(pd.DataFrame({'game_id': play['key'][0], 'play_id': play['key'][1],
                                     'nfl_id': ids, 'frame_id': np.tile(np.arange(1, h + 1), n),
                                     'x': truth[..., 0].reshape(-1), 'y': truth[..., 1].reshape(-1),
                                     'pred_x': pred[..., 0].reshape(-1), 'pred_y': pred[..., 1].reshape(-1)}))
    result = pd.concat(records, ignore_index=True)
    if result.duplicated(nd.FRAME_KEY).any() or not np.isfinite(result[['x','y','pred_x','pred_y']]).all().all():
        raise ValueError('Invalid validation prediction keys or coordinates')
    return result
