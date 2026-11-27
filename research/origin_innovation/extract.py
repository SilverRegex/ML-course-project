"""Extract direct and four-frame-earlier Huber champion forecasts on CPU.

Run from the repository root with .venv-neural/bin/python -u
research/origin_innovation/extract.py. Each split has a keyed feature parquet
in original field yards and an independent label parquet. All inference uses
one fixed-pass EMA state and the training-only normalization embedded in it.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib
import importlib.metadata
import io
import json
import multiprocessing
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

if __name__ == '__main__':
    os.environ['CUDA_VISIBLE_DEVICES'] = ''

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
from evaluate_discovery_final import KEYS, file_hash, load_inputs, read_raw
import fit_leading_normalization as norm
from nfl_champion import ChampionModel
from nfl_reference_predict import _load_reference

SHIFT = 4
FIELD = np.array([120., 53.3])
CHECKPOINT = ROOT / 'runtime/role_priority/champion_huber_final.pt'
CHECKPOINT_SHA = '940b9bc75f61819462a847648acb86b6cf967d907684b1cc17dc2b50a82ebd2c'
REPLAY = ROOT / 'runtime/discovery_slices/champion_temporal_huber/evaluation/final_predictions.parquet'
REPLAY_SHA = '77b1aaec7ef4a8a741517faaf5acd4093fa3b0b7b38f5a4de244953bf6941bae'
PROTOCOL_SHA = '58bbf75b18e81033a7cc555b385631aab98fd1519609df8a7e23de594b73f655'
OUTPUT = ROOT / 'runtime/origin_innovation/extraction'
RAW = ROOT / 'data/raw/train'
CACHE = ROOT / 'data/cache/leading_reference'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def observation_fields(item):
    """Allowlist at the cache boundary, before preparing either forecast."""
    return {name: item[name] for name in ('i_data', 'ball_land_xy', 'i_info_df')}


@dataclass
class Play:
    game: int
    play: int
    week: int
    horizon: int                 # supplied on input_*.csv at the actual release
    direction: str
    history: np.ndarray          # full canonical float32 cache history [P,L,6]
    ball: np.ndarray
    info: pd.DataFrame           # source player order, requested players first
    ids: np.ndarray              # requested players only, in source order
    roles: np.ndarray
    prefix_xy: np.ndarray        # original float64 tracking up to release [K,min(5,L),2]

    @property
    def eligible(self):
        return self.history.shape[1] - SHIFT >= 5 and self.horizon + SHIFT <= 48


def make_plays(history, roster, observations, week):
    """Bind raw request IDs, original H and observed coordinates to cached slots."""
    players = KEYS[:3]
    raw = history.loc[history.player_to_predict].sort_values(KEYS)
    require(not raw.duplicated(KEYS).any(), 'Duplicate raw input player/frame')
    requested = raw.groupby(players, sort=False)
    last = requested.tail(1).set_index(players)
    counts = requested.size()
    require((requested.frame_id.max() - requested.frame_id.min() + 1).eq(counts).all(),
            'Gapped raw observation clock')
    last['history_frames'] = counts
    require(not requested[['player_role', 'num_frames_output', 'play_direction']].nunique(dropna=False).gt(1).any().any(),
            'Changing raw request metadata')
    # Preserve raw double precision for anchoring and the observed prefix errors.
    prefix = requested.tail(SHIFT + 1).set_index(players)
    per_play = prefix.groupby(level=[0, 1], sort=False)
    metadata = last.groupby(level=[0, 1], sort=False)
    plays = []
    for row in roster.itertuples(index=False):
        key = (int(row.game_id), int(row.play_id))
        item = observations[row.game_play_id]
        values, info = item['i_data'], item['i_info_df']
        target_info = info.loc[info.player_to_predict]
        ids = target_info.nfl_id.to_numpy(dtype='int64')
        require(np.array_equal(info.player_to_predict, np.arange(len(info)) < len(ids)) and
                np.array_equal(info.index, np.arange(len(info))) and len(ids) > 0,
                f'Invalid cache slot order for {key}')
        meta = metadata.get_group(key).droplevel([0, 1])
        require(set(ids) == set(meta.index) and len(ids) == len(meta), f'Raw request player IDs differ for {key}')
        meta = meta.loc[ids]
        horizon = int(meta.num_frames_output.iloc[0])
        direction = meta.play_direction.iloc[0]
        require(meta.num_frames_output.eq(horizon).all() and 1 <= horizon <= 48 and
                direction in ('left', 'right') and meta.play_direction.eq(direction).all() and
                np.array_equal(target_info.player_role, meta.player_role) and
                meta.history_frames.eq(values.shape[1]).all() and meta.frame_id.nunique() == 1,
                f'Raw request metadata differs for {key}')
        k = min(SHIFT + 1, values.shape[1])
        part = per_play.get_group(key).droplevel([0, 1]).loc[ids]
        xy = part[['x', 'y']].to_numpy(np.float64).reshape(len(ids), k, 2)
        canonical = FIELD - xy if direction == 'left' else xy
        require(np.array_equal(canonical.astype(np.float32), values[:len(ids), -k:, :2]),
                f'Raw prefix coordinates do not match cached player slots for {key}')
        plays.append(Play(*key, int(week), horizon, direction, values, item['ball_land_xy'], info,
                          ids, meta.player_role.to_numpy(), xy))
    return plays


class SourceEncoder:
    def __init__(self, contract):
        reference, self.config = _load_reference(norm.SOURCE)
        self.reference = norm.apply_normalization(reference, contract)
        self.mean = np.array([contract['target_mean'][k] for k in ('dx', 'dy')])
        self.std = np.array([contract['target_std'][k] for k in ('dx', 'dy')])

    def inputs(self, plays, shift=0):
        """Use the frozen dataset numerics on safe observations and dummy futures."""
        samples = {}
        for i, play in enumerate(plays):
            end = play.history.shape[1] - shift
            # Truncate before windowing. Long histories retain all 20 earlier frames.
            tracking = play.history[:, max(0, end - self.config.input_sequence_size):end]
            horizon = play.horizon + shift
            samples[i] = dict(i_data=tracking, i_info_df=play.info, ball_land_xy=play.ball,
                              o_data=np.broadcast_to(tracking[:len(play.ids), -1:, :2], (len(play.ids), horizon, 2)),
                              o_df=pd.DataFrame())
        dataset = self.reference['TrainDataset'](pd.DataFrame({'game_play_id': list(samples)}),
                                                 samples, self.config, is_train=False)
        rows = []
        for i, play in enumerate(plays):
            sample = dataset[i]
            static = sample['static_feat']
            # The archive sets this channel from augmentation shift on *all* slots.
            static[:, 5] = (shift - 3.) / 3.
            rows.append(dict(dynamic=sample['dynamic_feat'].permute(1, 2, 0).contiguous(),
                             static=static, player_mask=torch.arange(22) < play.history.shape[0]))
        return torch.utils.data.default_collate(rows)


def earlier_inputs(batch, config_or_contract):
    """Return (eligible indices, champion inputs or None) for a sequence of Play.

    The second argument accepts the embedded normalization contract or a reusable
    SourceEncoder. Pass full histories, as produced by make_plays. Only the three
    frozen champion input tensors cross the model boundary.
    """
    indices = [i for i, play in enumerate(batch) if play.eligible]
    if not indices:
        return indices, None
    encoder = config_or_contract if isinstance(config_or_contract, SourceEncoder) else SourceEncoder(config_or_contract)
    return indices, encoder.inputs([batch[i] for i in indices], shift=SHIFT)


def forecast_rows(play, direct, early, encoder):
    """Decode one play. Absolute coordinates and vector signs follow the raw field."""
    n, h = len(play.ids), play.horizon
    release = play.prefix_xy[:, -1:, :]
    sign = -1. if play.direction == 'left' else 1.
    pred = release + sign * (direct[:n, :h].astype(np.float64) * encoder.std + encoder.mean)
    require((early is not None) == play.eligible, 'Earlier forecast eligibility mismatch')
    if early is None:
        anchored, innovations = pred, np.zeros((n, SHIFT, 2))
    else:
        path = sign * (early[:n, :h + SHIFT].astype(np.float64) * encoder.std + encoder.mean)
        innovations = (play.prefix_xy[:, 1:] - play.prefix_xy[:, :1]) - path[:, :SHIFT]
        anchored = release + (path[:, SHIFT:] - path[:, SHIFT - 1:SHIFT])
    require(all(np.isfinite(a).all() for a in (pred, anchored, innovations)), 'Nonfinite forecast or innovation')
    data = dict(game_id=play.game, play_id=play.play, nfl_id=np.repeat(play.ids, h),
                frame_id=np.tile(np.arange(1, h + 1), n), week=play.week,
                player_role=np.repeat(play.roles, h), play_direction=play.direction, horizon=h, eligible=play.eligible)
    for j, axis in enumerate(('x', 'y')):
        data['release_' + axis] = np.repeat(release[:, 0, j], h)
        data['pred_' + axis] = pred[:, :, j].ravel()
        data['earlier_' + axis] = anchored[:, :, j].ravel()
        for t in range(SHIFT):
            data[f'innov_{t + 1}_{axis}'] = np.repeat(innovations[:, t, j], h)
    return pd.DataFrame(data)


@torch.inference_mode()
def forecast_batch(model, plays, encoder):
    require(not model.training, 'Expected frozen evaluation mode')
    direct = model(encoder.inputs(plays))['mean'].numpy()
    indices, inputs = earlier_inputs(plays, encoder)
    earlier = {} if inputs is None else dict(zip(indices, model(inputs)['mean'].numpy(), strict=True))
    return [forecast_rows(play, direct[i], earlier.get(i), encoder) for i, play in enumerate(plays)]


def load_checkpoint(path):
    with path.open('rb') as stream:
        require(hashlib.file_digest(stream, 'sha256').hexdigest() == CHECKPOINT_SHA, 'Wrong frozen Huber checkpoint')
        stream.seek(0)
        return torch.load(stream, map_location='cpu', weights_only=True)


def start_worker(checkpoint, threads):
    global MODEL, ENCODER
    torch.set_num_threads(threads)
    ck = load_checkpoint(checkpoint)
    MODEL = ChampionModel().eval().requires_grad_(False)
    MODEL.load_state_dict(ck['state_dict'], strict=True)
    ENCODER = SourceEncoder(ck['conditions']['normalization'])


def extract_week(week, roster, observations, checksum, batch_size):
    name = f'input_2023_w{week:02d}.csv'
    payload = (RAW / name).read_bytes()
    require(hashlib.sha256(payload).hexdigest() == checksum, f'Raw input hash differs for {name}')
    history = pd.read_csv(io.BytesIO(payload), usecols=KEYS + ['player_to_predict', 'player_role', 'play_direction',
                                                              'num_frames_output', 'x', 'y'])
    plays = make_plays(history, roster, observations, week)
    parts = []
    for start in range(0, len(plays), batch_size):
        parts.extend(forecast_batch(MODEL, plays[start:start + batch_size], ENCODER))
    return pd.concat(parts, ignore_index=True)


def check_keys(features, raw):
    """Perform exact one-to-one key and week comparison before publishing tables."""
    cols = KEYS + ['week']
    require(not features.duplicated(KEYS).any() and not raw.duplicated(KEYS).any() and
            features[cols].equals(raw[cols]), 'Forecast player/frame keys or weeks differ from raw labels')


def check_replay(features, raw, recorded):
    require(file_hash(REPLAY) == REPLAY_SHA, 'Frozen direct replay hash differs')
    saved = pd.read_parquet(REPLAY).sort_values(KEYS).reset_index(drop=True)
    check_keys(features, saved)
    require(np.array_equal(raw[['x', 'y']], saved[['x', 'y']]), 'Original labels differ from frozen replay')
    pred = features[['pred_x', 'pred_y']].to_numpy()
    score = float(np.sqrt(np.mean((pred - raw[['x', 'y']].to_numpy()) ** 2)))
    delta = float(np.max(np.abs(pred - saved[['pred_x', 'pred_y']].to_numpy())))
    require(delta <= 2e-4 and abs(score - recorded) <= 2e-6, f'Direct frozen replay mismatch {score}, {delta}')
    return dict(rmse_yards=score, recorded_final_rmse_yards=recorded, max_coordinate_difference_yards=delta,
                coordinate_tolerance_yards=2e-4, rmse_tolerance_yards=2e-6, archived_predictions_sha256=REPLAY_SHA)


def run(args):
    output = args.output_dir.resolve()
    require(output.is_relative_to(ROOT) and not output.exists(), 'Choose a fresh output directory inside the repo')
    require(min(args.threads, args.workers, args.batch_size) > 0, 'Threads, workers and batch size must be positive')
    require(file_hash(Path(__file__).with_name('protocol.md')) == PROTOCOL_SHA, 'Fitting protocol hash differs')
    started = time.monotonic()
    checkpoint = load_checkpoint(args.checkpoint)
    cond = checkpoint['conditions']
    sources = ['src/nfl_champion.py', 'src/nfl_reference_predict.py', 'scripts/fit_leading_normalization.py',
               str(norm.SOURCE.relative_to(ROOT))]
    require(all(file_hash(ROOT / k) == cond['source_sha256'][k] for k in sources), 'Frozen inference source differs')
    cache, contract = load_inputs(CACHE, cond, norm)
    observations = {k: observation_fields(item) for k, item in cache.pop('data').items()}
    files = cache['dataset_files']
    hashes = {r['path']: r['sha256'] for r in files}
    manifest = dict(protocol_sha256=PROTOCOL_SHA, extractor_sha256=file_hash(Path(__file__)),
                    checkpoint_sha256=CHECKPOINT_SHA, training_commit=cond['git_commit'],
                    source_training_state_sha256=checkpoint['source_training_state_sha256'],
                    cache_sha256=cond['cache_sha256'], normalization_sha256=contract['contract_sha256'],
                    inference_source_sha256={k: cond['source_sha256'][k] for k in sources},
                    split=contract['split'], shift=SHIFT, device='cpu', precision='float32', seed=cond['arguments']['seed'],
                    epoch=checkpoint['epoch'], loss=cond['arguments']['loss'], model_kind=checkpoint['model_kind'],
                    workers=args.workers, threads_per_worker=args.threads, batch_size=args.batch_size,
                    dependencies={k: importlib.metadata.version(k) for k in ('numpy', 'torch', 'pandas', 'pyarrow')},
                    raw_sha256={}, artifacts={}, coverage={})
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix='.origin-') as tmp:
        stage = Path(tmp) / 'complete'
        stage.mkdir()
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn'),
                                 initializer=start_worker, initargs=(args.checkpoint, args.threads)) as pool:
            for split, name in [('validation', 'dev'), ('training', 'train')]:
                roster = cache[split]
                tasks = []
                for week, group in roster.groupby('week', sort=True):
                    week = int(week)
                    filename = f'input_2023_w{week:02d}.csv'
                    checksum = hashes['data/raw/train/' + filename]
                    manifest['raw_sha256'][filename] = checksum
                    subset = {k: observations[k] for k in group.game_play_id}
                    tasks.append((week, pool.submit(extract_week, week, group, subset, checksum, args.batch_size)))
                parts = []
                for week, task in tasks:
                    part = task.result()
                    parts.append(part)
                    print(f'{name} week {week} finished, {len(part)} rows, {time.monotonic()-started:.1f}s', flush=True)
                features = pd.concat(parts, ignore_index=True).sort_values(KEYS).reset_index(drop=True)
                # The scoring-only read occurs after this split's forecasts have finished.
                raw, raw_hashes = read_raw(RAW, roster, files, preflight=(name == 'train'))
                check_keys(features, raw)
                manifest['raw_sha256'].update(raw_hashes)
                if name == 'dev':
                    manifest['direct_replay'] = check_replay(features, raw, checkpoint['rmse_yards'])
                eligible = features.loc[features.eligible]
                manifest['coverage'][name] = dict(games=features.game_id.nunique(), plays=len(roster), rows=len(raw),
                                                  eligible_plays=len(eligible[KEYS[:2]].drop_duplicates()),
                                                  eligible_rows=len(eligible))
                for suffix, frame in [('features', features), ('labels', raw[KEYS + ['x', 'y']])]:
                    path = stage / f'{name}_{suffix}.parquet'
                    frame.to_parquet(path, index=False)
                    manifest['artifacts'][path.name] = file_hash(path)
        manifest['elapsed_seconds'] = time.monotonic() - started
        (stage / 'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + '\n')
        stage.rename(output)
    print(json.dumps(dict(output=str(output), coverage=manifest['coverage'], replay=manifest['direct_replay'])), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=CHECKPOINT)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--workers', type=int, default=6)
    run(parser.parse_args())
