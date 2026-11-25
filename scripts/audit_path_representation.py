"""CPU oracle reconstruction diagnostic, never forecast accuracy or training.

Each path's future labels fit ONLY that path's coefficients. Fixed knots,
predeclared K=6/10/16 and both fixed48 and arrival clocks are evaluated on each
split without hyperparameter selection or a learned validation basis. Labels
are explicitly permitted here, never passed to PathTrajectoryModel.forward.
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import platform
import sys
import time

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'src'))

import torch
from nfl_path_models import cubic_bspline_basis

CONTROLS = (6, 10, 16)
PHASES = ('physical_time', 'arrival_progress')
KEY_COLUMNS = ['game_id', 'play_id', 'nfl_id', 'frame_id']
PREDECLARATION = {
    'num_controls_including_exact_zero_anchor': list(CONTROLS),
    'phases': list(PHASES), 'physical_frame_interval_seconds': 0.1,
    'physical_time_duration_seconds': 4.8, 'forecast_capacity': 48,
    'least_squares_pseudoinverse_relative_cutoff': 1e-12,
    'training_weeks': list(range(1, 17)), 'validation_weeks': [17, 18],
    'sharp_turn': 'Any adjacent future displacement steps differ by >=45 degrees, both speeds >=1 yard/second; release displacement zero included',
    'horizon_slices': ['1-8', '9-16', '17-32', '33-48'],
    'tails': [0.01, 0.05, 0.10],
    'selection': 'Report every predeclared configuration; select none',
    'scope': 'Per-path label-informed oracle approximation only; no learned basis, predictor, score improvement or novelty evidence',
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def physical_paths(item, play_key, week):
    """Raw float64 canonical o_df[x,y] minus raw o_df[x_last,y_last].

    o_data - last i_data is the reference absolute-coordinate convention, but
    their storage precision cannot define the floor. The raw x_last anchor is
    checked against i_data, never replaced by a float32 anchor or first label.
    Non-target players have no future path and are never zero-supervised.
    """
    rows, future, history = item['o_df'], item['o_data'], item['i_data']
    if future.ndim != 3 or future.shape[-1] != 2 or min(future.shape[:2]) < 1:
        raise ValueError(f'{play_key}: malformed future layout')
    players, horizon = future.shape[:2]
    if horizon > 48 or len(rows) != players * horizon or history.shape[0] < players:
        raise ValueError(f'{play_key}: invalid target count/horizon')
    if rows[KEY_COLUMNS].duplicated().any() or not np.array_equal(
            rows.frame_id.to_numpy().reshape(players, horizon),
            np.broadcast_to(np.arange(1, horizon + 1), (players, horizon))):
        raise ValueError(f'{play_key}: duplicated or noncontiguous future clock')
    info = item['i_info_df']
    identifiers = rows.nfl_id.astype(str).to_numpy().reshape(players, horizon)
    if (not np.equal(identifiers, identifiers[:, :1]).all() or
            not np.array_equal(identifiers[:, 0], info.nfl_id.astype(str).to_numpy()[:players]) or
            not info.player_to_predict.to_numpy()[:players].all() or
            info.player_to_predict.to_numpy()[players:].any()):
        raise ValueError(f'{play_key}: target-first identity layout differs')
    if (not rows.week.eq(week).all() or
            set(rows.game_id.astype(str) + '_' + rows.play_id.astype(str)) != {play_key}):
        raise ValueError(f'{play_key}: split metadata differs')
    direction = rows.play_direction.unique()
    if len(direction) != 1 or direction[0] not in ('left', 'right'):
        raise ValueError(f'{play_key}: invalid canonical direction')
    xy = rows[['x', 'y']].to_numpy(dtype=np.float64).reshape(players, horizon, 2)
    anchors = rows[['x_last', 'y_last']].to_numpy(dtype=np.float64).reshape(players, horizon, 2)
    original = rows[['original_x', 'original_y']].to_numpy(dtype=np.float64).reshape(players, horizon, 2)
    for value in (xy, anchors, original, future, history[:players, -1, :2]):
        if not np.isfinite(value).all():
            raise ValueError(f'{play_key}: nonfinite coordinates')
    canonical = np.array([120., 53.3]) - original if direction[0] == 'left' else original
    if (np.max(np.abs(xy - canonical)) > 1e-10 or
            not np.equal(anchors, anchors[:, :1]).all()):
        raise ValueError(f'{play_key}: raw canonical labels/anchor differ')
    if np.max(np.abs(anchors[:, 0] - history[:players, -1, :2])) > 1e-4:
        raise ValueError(f'{play_key}: release anchor differs from last observed position')
    raw_displacement = xy - anchors
    stored_displacement = future.astype(np.float64) - history[:players, -1:, :2].astype(np.float64)
    storage_difference = float(np.max(np.abs(stored_displacement - raw_displacement)))
    if storage_difference > 1e-4:
        raise ValueError(f'{play_key}: stored coordinates violate the absolute future convention')
    keys = [(str(game), str(play), str(player), int(frame))
            for game, play, player, frame in rows[KEY_COLUMNS].itertuples(index=False, name=None)]
    return raw_displacement, keys, storage_difference


def sharp_turn_paths(paths):
    increments = np.diff(np.concatenate((np.zeros_like(paths[:, :1]), paths), 1), axis=1)
    speeds = np.linalg.norm(increments, axis=-1) / 0.1
    product = (increments[:, :-1] * increments[:, 1:]).sum(-1)
    norms = np.linalg.norm(increments[:, :-1], axis=-1) * np.linalg.norm(increments[:, 1:], axis=-1)
    cosine = np.divide(product, norms, out=np.ones_like(product), where=norms > 0)
    valid = (speeds[:, :-1] >= 1.) & (speeds[:, 1:] >= 1.)
    return (valid & (cosine <= math.cos(math.pi / 4))).any(1)


def horizon_slice(horizon):
    return '1-8' if horizon <= 8 else '9-16' if horizon <= 16 else '17-32' if horizon <= 32 else '33-48'


def accumulate(container, key, residual):
    # [trajectory count, target row count, x SSE, y SSE]
    value = container.setdefault(key, np.zeros(4, dtype=np.float64))
    value += [residual.shape[0], residual.shape[0] * residual.shape[1],
              np.square(residual[..., 0]).sum(), np.square(residual[..., 1]).sum()]


def summarize_accumulator(key, value):
    paths, rows, x_error, y_error = value
    return {'slice': key, 'target_trajectories': int(paths), 'target_rows': int(rows),
            'coordinate_count': int(2 * rows),
            'rmse_yards': float(np.sqrt((x_error + y_error) / (2 * rows))) if rows else None,
            'x_rmse_yards': float(np.sqrt(x_error / rows)) if rows else None,
            'y_rmse_yards': float(np.sqrt(y_error / rows)) if rows else None,
            'squared_error_sum_yards2': float(x_error + y_error)}


def tails(row_errors, path_errors):
    records = []
    total = float(row_errors.sum())
    for fraction in PREDECLARATION['tails']:
        row_count = max(1, math.ceil(len(row_errors) * fraction))
        largest_rows = np.sort(row_errors)[-row_count:]
        path_count = max(1, math.ceil(len(path_errors) * fraction))
        largest_paths = np.sort(path_errors)[-path_count:]
        records.append({'fraction': fraction, 'row_selection': 'Largest per-row x/y squared-error sum for this oracle configuration',
                        'target_rows': row_count, 'tail_coordinate_rmse_yards': float(np.sqrt(largest_rows.mean() / 2)),
                        'total_squared_error_share': float(largest_rows.sum() / total) if total else 0.,
                        'path_selection': 'Largest per-trajectory coordinate RMSE for this oracle configuration',
                        'target_trajectories': path_count,
                        'path_rmse_tail_mean_yards': float(np.sqrt(largest_paths).mean()),
                        'path_rmse_max_yards': float(np.sqrt(largest_paths[-1]))})
    return records


def run_audit(cache_directory, output_directory, command):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('This diagnostic requires explicitly empty CUDA_VISIBLE_DEVICES')
    torch.set_num_threads(4)
    started = time.monotonic()
    cache_directory, output_directory = cache_directory.resolve(), output_directory.resolve()
    if not cache_directory.is_relative_to(PROJECT):
        raise ValueError('Cache must be inside workspace')
    allowed = PROJECT / 'research/implementation_phase/path_representation_audit'
    if not output_directory.is_relative_to(allowed):
        raise ValueError('Output must remain inside the owned path representation audit directory')
    output_directory.mkdir(parents=True, exist_ok=True)
    plan = output_directory / 'predeclaration.json'
    plan.write_text(json.dumps(PREDECLARATION, indent=2) + '\n')
    manifest_path = cache_directory / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    cache_path = cache_directory / 'data.pkl'
    before = cache_path.stat()
    verified_hash = sha256(cache_path)
    if verified_hash != manifest['cache_sha256'] or before.st_size != manifest['cache_bytes']:
        raise ValueError('Cache checksum/size mismatch before pickle deserialization')
    print(json.dumps({'event': 'cache_checksum_verified', 'sha256': verified_hash,
                      'bytes': before.st_size}), flush=True)
    with cache_path.open('rb') as stream:
        cache = pickle.load(stream)  # Pinned, trusted local cache only, after checksum.
    after = cache_path.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
        raise ValueError('Cache changed while reading')
    if cache['source_sha256'] != manifest['source_sha256']:
        raise ValueError('Cache source provenance differs from manifest')
    train, validation = cache['training'], cache['validation']
    if (not train.week.between(1, 16).all() or not validation.week.isin([17, 18]).all() or
            train.game_play_id.duplicated().any() or validation.game_play_id.duplicated().any() or
            set(train.game_id) & set(validation.game_id)):
        raise ValueError('Split violates weeks1-16/17-18 or game separation')
    if len(train) != manifest['training_plays'] or len(validation) != manifest['validation_plays']:
        raise ValueError('Manifest split counts differ')
    matrices, records, split_counts, max_storage_difference = {}, [], {}, 0.
    split_key_sets = {}
    for split, frame in [('training', train), ('validation', validation)]:
        frame = frame.sort_values(['game_id', 'play_id']).reset_index(drop=True)
        counts = Counter(plays=len(frame), games=frame.game_id.nunique())
        key_digest, path_digest, all_keys, split_digest = hashlib.sha256(), hashlib.sha256(), set(), hashlib.sha256()
        stats = {(phase, k): {} for phase in PHASES for k in CONTROLS}
        row_errors = {(phase, k): [] for phase in PHASES for k in CONTROLS}
        path_errors = {(phase, k): [] for phase in PHASES for k in CONTROLS}
        ranks, horizons = Counter(), Counter()
        for index, row in enumerate(frame.itertuples(index=False), 1):
            item = cache['data'][row.game_play_id]
            paths, keys, storage_difference = physical_paths(item, row.game_play_id, int(row.week))
            max_storage_difference = max(max_storage_difference, storage_difference)
            players, horizon = paths.shape[:2]
            sharp = sharp_turn_paths(paths)
            counts.update(target_trajectories=players, target_rows=len(keys), sharp_turn_trajectories=int(sharp.sum()),
                          sharp_turn_rows=int(sharp.sum()) * horizon)
            horizons[horizon] += players
            split_digest.update(f'{row.game_id},{row.play_id},{row.week}\n'.encode())
            for key in keys:
                if key in all_keys:
                    raise ValueError('Duplicate key across plays')
                all_keys.add(key)
                key_digest.update((','.join(map(str, key)) + '\n').encode())
            for key in keys[::horizon]:
                path_digest.update((','.join(map(str, key[:3])) + '\n').encode())
            for phase in PHASES:
                for count in CONTROLS:
                    matrix_key = (phase, count, horizon)
                    if matrix_key not in matrices:
                        physical_time = torch.arange(1, horizon + 1, dtype=torch.float64) * 0.1
                        duration = 4.8 if phase == 'physical_time' else horizon * 0.1
                        design = cubic_bspline_basis(physical_time, count, duration).numpy()[:, 1:]
                        inverse = np.linalg.pinv(design, rcond=1e-12)
                        rank = int(np.linalg.matrix_rank(design, tol=np.linalg.svd(design, compute_uv=False)[0] * 1e-12))
                        matrices[matrix_key] = (design, inverse, rank)
                    design, inverse, rank = matrices[matrix_key]
                    coefficients = np.einsum('kh,phd->pkd', inverse, paths)
                    residual = np.einsum('hk,pkd->phd', design, coefficients) - paths
                    pair = (phase, count)
                    ranks[(phase, count, horizon, rank)] += players
                    for slice_name, selected in [('all', residual), (f'week_{int(row.week):02d}', residual),
                                                  (f'horizon_{horizon_slice(horizon)}', residual),
                                                  ('sharp_turn', residual[sharp]), ('other_paths', residual[~sharp])]:
                        accumulate(stats[pair], slice_name, selected)
                    row_errors[pair].append(np.square(residual).sum(-1).reshape(-1))
                    path_errors[pair].append(np.square(residual).mean((1, 2)))
            if index % 1000 == 0 or index == len(frame):
                elapsed = time.monotonic() - started
                print(json.dumps({'event': 'progress', 'split': split, 'completed_plays': index,
                                  'total_plays': len(frame), 'completed_target_rows': counts['target_rows'],
                                  'elapsed_seconds': round(elapsed, 2),
                                  'estimated_split_seconds_remaining': round(elapsed / index * (len(frame) - index), 2)}), flush=True)
        counts['coordinate_count'] = 2 * counts['target_rows']
        split_counts[split] = dict(counts, target_keys_sha256=key_digest.hexdigest(),
                                  target_path_keys_sha256=path_digest.hexdigest(),
                                  split_keys_sha256=split_digest.hexdigest(),
                                  horizon_target_trajectory_counts={str(k): v for k, v in sorted(horizons.items())})
        split_key_sets[split] = all_keys
        for phase in PHASES:
            for count in CONTROLS:
                pair = (phase, count)
                # Explicit zero-count slices remain visible.
                for slice_name in ('horizon_1-8', 'horizon_9-16', 'horizon_17-32', 'horizon_33-48', 'sharp_turn', 'other_paths'):
                    stats[pair].setdefault(slice_name, np.zeros(4))
                records.append({'split': split, 'phase': phase, 'num_controls': count,
                                'free_parameters_per_target': 2 * (count - 1),
                                'slices': [summarize_accumulator(key, value) for key, value in sorted(stats[pair].items())],
                                'tails': tails(np.concatenate(row_errors[pair]), np.concatenate(path_errors[pair])),
                                'effective_design_rank_by_horizon': [dict(horizon=h, rank=r, target_trajectories=n)
                                    for (ph, k, h, r), n in sorted(ranks.items()) if ph == phase and k == count]})
    if split_key_sets['training'] & split_key_sets['validation']:
        raise ValueError('Forecast identity overlap across temporal splits')
    combined = hashlib.sha256()
    for key in sorted(split_key_sets['training'] | split_key_sets['validation']):
        combined.update((','.join(map(str, key)) + '\n').encode())
    result = {
        'status': 'complete', 'completed_at_utc': datetime.now(timezone.utc).isoformat(),
        'scientific_scope': PREDECLARATION['scope'], 'command': command,
        'conditions': PREDECLARATION, 'split_counts': split_counts,
        'combined_target_rows': sum(value['target_rows'] for value in split_counts.values()),
        'combined_sorted_target_keys_sha256': combined.hexdigest(), 'results': records,
        'direct_oracle': 'Independent physical x/y parameter per future frame reconstructs every supplied label exactly; a capacity reference, not prediction evidence',
        'anchor': 'Exact physical displacement zero at release; raw float64 canonical o_df[x,y] minus raw float64 o_df[x_last,y_last]',
        'max_absolute_storage_displacement_difference_yards': max_storage_difference,
        'capacity_confound': 'Fixed48 splines use only a prefix of knots on shorter requests; arrival-scaled splines use the full basis. Same K can have different effective rank and local resolution. Oracle floor does not establish generalization.',
        'label_policy': 'Only real target paths in o_df; absent future context players ignored. All coefficients use their own future labels ONLY for this oracle diagnostic.',
        'normalization': 'Physical float64 labels, no source standardization or statistics fitting',
        'provenance': {'cache_path': str(cache_path.relative_to(PROJECT)), 'cache_sha256': verified_hash,
                       'cache_bytes': before.st_size, 'cache_manifest_sha256': sha256(manifest_path),
                       'cache_source_sha256': cache['source_sha256'], 'cache_source_version': cache['source_version'],
                       'source_files': {str(path.relative_to(PROJECT)): sha256(path) for path in
                                        [Path(__file__), PROJECT / 'src/nfl_path_models.py', PROJECT / 'src/nfl_exploration_common.py']},
                       'predeclaration_sha256': sha256(plan)},
        'cpu_environment': {'python': sys.version, 'executable': sys.executable, 'platform': platform.platform(),
                            'torch': torch.__version__, 'numpy': np.__version__, 'torch_threads': torch.get_num_threads(),
                            'CUDA_VISIBLE_DEVICES': os.environ['CUDA_VISIBLE_DEVICES'],
                            'PYTHONDONTWRITEBYTECODE': os.environ.get('PYTHONDONTWRITEBYTECODE'),
                            'OMP_NUM_THREADS': os.environ.get('OMP_NUM_THREADS'),
                            'OPENBLAS_NUM_THREADS': os.environ.get('OPENBLAS_NUM_THREADS'),
                            'gpu_operations': 0, 'model_training_steps': 0},
        'elapsed_seconds': time.monotonic() - started,
    }
    output = output_directory / 'result.json'
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    lines = ['# Path representation oracle diagnostic', '', result['scientific_scope'], '',
             '| Split | Clock | Controls (including zero anchor) | Targets | Rows | Oracle coordinate RMSE (yards) |',
             '|---|---|---:|---:|---:|---:|']
    for record in records:
        whole = next(value for value in record['slices'] if value['slice'] == 'all')
        lines.append(f"| {record['split']} | {record['phase']} | {record['num_controls']} | {whole['target_trajectories']} | {whole['target_rows']} | {whole['rmse_yards']:.8f} |")
    lines += ['', result['capacity_confound'], '',
              'The JSON includes week/horizon/turn slices, row and trajectory tails, effective ranks, exact key counts and hashes. No configuration is selected.',
              '', f'Raw-versus-stored maximum displacement difference: {max_storage_difference:.12g} yards.',
              f"Completed in {result['elapsed_seconds']:.2f} seconds using CPU only, four torch threads and one OpenBLAS thread.", '']
    summary = output_directory / 'summary.md'
    summary.write_text('\n'.join(lines))
    artifacts = {path.name: {'sha256': sha256(path), 'bytes': path.stat().st_size}
                 for path in [plan, output, summary]}
    (output_directory / 'artifacts.json').write_text(json.dumps(artifacts, indent=2) + '\n')
    print(json.dumps({'event': 'complete', 'combined_target_rows': result['combined_target_rows'],
                      'elapsed_seconds': round(result['elapsed_seconds'], 2),
                      'result': str(output.relative_to(PROJECT)), 'sha256': artifacts['result.json']['sha256']}), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=PROJECT / 'data/cache/leading_reference')
    parser.add_argument('--output', type=Path, default=PROJECT / 'research/implementation_phase/path_representation_audit')
    parser.add_argument('--command', required=True, help='Exact CPU launch command to retain')
    args = parser.parse_args()
    run_audit(args.cache, args.output, args.command)


if __name__ == '__main__':
    main()
