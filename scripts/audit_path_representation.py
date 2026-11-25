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


def verified_cache(cache_directory):
    """Load the trusted local cache only after checksum and provenance checks."""
    cache_directory = cache_directory.resolve()
    if not cache_directory.is_relative_to(PROJECT):
        raise ValueError('Cache must be inside workspace')
    manifest_path, cache_path = cache_directory / 'manifest.json', cache_directory / 'data.pkl'
    manifest = json.loads(manifest_path.read_text())
    before = cache_path.stat()
    digest = sha256(cache_path)
    if digest != manifest['cache_sha256'] or before.st_size != manifest['cache_bytes']:
        raise ValueError('Cache checksum/size mismatch before pickle deserialization')
    with cache_path.open('rb') as stream:
        cache = pickle.load(stream)
    after = cache_path.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
        raise ValueError('Cache changed while reading')
    if cache['source_sha256'] != manifest['source_sha256']:
        raise ValueError('Cache source provenance differs from manifest')
    return cache, manifest


def verify_completed_oracle(cache_directory, audit_directory):
    """Verify immutable saved evidence without redoing label-informed fits."""
    artifacts = json.loads((audit_directory / 'artifacts.json').read_text())
    for name in ('predeclaration.json', 'result.json', 'summary.md'):
        path = audit_directory / name
        if sha256(path) != artifacts[name]['sha256'] or path.stat().st_size != artifacts[name]['bytes']:
            raise ValueError(f'Completed oracle artifact changed: {name}')
    result = json.loads((audit_directory / 'result.json').read_text())
    manifest = json.loads((cache_directory / 'manifest.json').read_text())
    provenance = result['provenance']
    if (result['status'] != 'complete' or result['conditions'] != PREDECLARATION or
            provenance['cache_sha256'] != manifest['cache_sha256'] or
            provenance['cache_bytes'] != manifest['cache_bytes'] or
            provenance['cache_source_sha256'] != manifest['source_sha256'] or
            provenance['cache_manifest_sha256'] != sha256(cache_directory / 'manifest.json')):
        raise ValueError('Completed oracle conditions/cache provenance differ')
    counts = result['split_counts']
    if (counts['training']['plays'] != manifest['training_plays'] or
            counts['validation']['plays'] != manifest['validation_plays'] or
            result['combined_target_rows'] != sum(v['target_rows'] for v in counts.values())):
        raise ValueError('Completed oracle counts differ')
    return {'status': 'reused_verified_completed_oracle',
            'result': str((audit_directory / 'result.json').relative_to(PROJECT)),
            'artifacts': artifacts, 'split_counts': counts,
            'combined_target_rows': result['combined_target_rows'],
            'elapsed_seconds_original_audit': result['elapsed_seconds'],
            'original_source_sha256': provenance['source_files'],
            'source_changes': {name: {'original': digest, 'current': sha256(PROJECT / name)}
                               for name, digest in provenance['source_files'].items()
                               if sha256(PROJECT / name) != digest},
            'basis_policy': 'Same fixed cubic knots/float64 oracle basis; current model builds its clock from integer frames'}


def bounded_optimizer_check(cache_directory, output, command):
    """A few existing-cache CPU updates, never a forecast performance experiment.

    Two training plays (minimum/maximum requested horizon) are updated; two
    validation plays are forward-only checks. Selection reads request layout,
    not coordinates/errors. No epoch, worker, new cache or checkpoint is made.
    """
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('This check requires explicitly empty CUDA_VISIBLE_DEVICES')
    output = output.resolve()
    if not output.is_relative_to(PROJECT / 'tests/.tmp/implementation_path_models'):
        raise ValueError('Optimizer-check output must remain in the owned test temporary directory')
    torch.set_num_threads(1)
    started = time.monotonic()
    cache, manifest = verified_cache(cache_directory)
    oracle = verify_completed_oracle(cache_directory, PROJECT / 'research/implementation_phase/path_representation_audit')
    from nfl_leading_dataset import LeadingPlayDataset, leading_collate
    from nfl_exploration_common import observation_inputs, request_mask
    from nfl_leading_objectives import leading_objective
    from nfl_path_models import PathTrajectoryModel, path_objective
    from nfl_reference_predict import SOURCE, SOURCE_SHA256, _checkpoint_config, _load_reference
    if SOURCE_SHA256 != manifest['source_sha256']:
        raise ValueError('Cache differs from the checksum-pinned reference source')
    reference, source_configuration = _load_reference(SOURCE)
    configuration = _checkpoint_config(cache['source_configuration'], reference, source_configuration)
    batches, selections = {}, {}
    for split, augmented in [('training', True), ('validation', False)]:
        frame = cache[split].sort_values(['game_id', 'play_id']).reset_index(drop=True)
        if not (frame.week.between(1, 16).all() if augmented else frame.week.isin([17, 18]).all()):
            raise ValueError('Cache temporal split differs')
        horizons = [cache['data'][key]['o_data'].shape[1] for key in frame.game_play_id]
        indices = sorted(set([int(np.argmin(horizons)), int(np.argmax(horizons))]))
        selected = frame.iloc[indices].reset_index(drop=True)
        dataset = LeadingPlayDataset(reference, configuration, selected, cache['data'], train=augmented, seed=531)
        samples = [dataset[i] for i in range(len(dataset))]
        current = leading_collate(samples)
        if not torch.equal(request_mask(current, 48), current['target_mask']):
            raise ValueError('Source-augmented request differs from supervision')
        for i, row in enumerate(selected.itertuples(index=False)):
            raw, _, _ = physical_paths(cache['data'][row.game_play_id], row.game_play_id, int(row.week))
            if not augmented:
                n, h = raw.shape[:2]
                restored = (current['target'][i, :n, :h] * current['target_std'] + current['target_mean']).numpy()
                np.testing.assert_allclose(restored, raw, atol=3e-5, rtol=0)
        selections[split] = {
            'source_augmentation': augmented, 'seed': 531,
            'plays': [{'game_play_id': str(row.game_play_id), 'week': int(row.week),
                       'original_horizon': int(horizons[indices[i]]),
                       'effective_horizon': int(samples[i]['forecast_horizon']),
                       'requested_players': int(samples[i]['requested_player_mask'].sum()),
                       'target_rows': int(samples[i]['target_mask'].sum())}
                      for i, row in enumerate(selected.itertuples(index=False))],
            'target_rows': int(current['target_mask'].sum())}
        batches[split] = current
    if set(selected['game_id']) & set(cache['training'].game_id):
        raise ValueError('Training/validation games overlap')
    variants = [
        ('direct', {}), ('direct', {'phase': 'arrival_progress', 'known_forecast_horizon': True}),
        ('bspline', {}), ('bspline', {'phase': 'arrival_progress', 'known_forecast_horizon': True}),
        ('bspline', {'local_residual': 0.2}), ('switching', {}),
        ('switching', {'num_modes': 1}),
        ('switching', {'phase': 'arrival_progress', 'known_forecast_horizon': True}),
    ]
    records = []
    for representation, options in variants:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(531)
            model = PathTrajectoryModel(hidden_dim=16, representation=representation, **options).cpu()
        training = {key: value.clone() for key, value in batches['training'].items()}
        # An internal supervision gap with poison verifies ignored future rows.
        first = training['target_mask'].nonzero()[0]
        training['target_mask'][tuple(first)] = False
        training['target'] = training['target'].masked_fill(~training['target_mask'][..., None], float('nan')).requires_grad_()
        training['dynamic'].requires_grad_()
        training['static'].requires_grad_()
        before = {name: p.detach().clone() for name, p in model.named_parameters()}
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-4)
        losses, norms = [], []
        for step in range(3):
            optimizer.zero_grad(set_to_none=True)
            for name in ('dynamic', 'static', 'target'):
                training[name].grad = None
            prediction = model(observation_inputs(training))
            loss = path_objective(prediction, training)['loss']
            torch.testing.assert_close(loss, leading_objective(prediction, training, kind='physical_mse')['loss'])
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite cache objective')
            loss.backward()
            gradients = [p.grad for p in model.parameters()]
            if any(g is None or not torch.isfinite(g).all() for g in gradients):
                raise ValueError('Missing/nonfinite parameter gradient')
            observed = training['player_mask'][..., None] & training['history_mask'][:, None]
            for name, valid in [('dynamic', observed), ('static', training['player_mask']),
                                ('target', training['target_mask'])]:
                gradient = training[name].grad
                if not torch.isfinite(gradient).all() or torch.count_nonzero(gradient[~valid]):
                    raise ValueError(f'Invalid masked gradient: {name}')
            norm = float(torch.stack([g.square().sum() for g in gradients]).sum().sqrt())
            if norm <= 0:
                raise ValueError('Zero optimizer gradient')
            optimizer.step()
            if any(not torch.isfinite(p).all() for p in model.parameters()):
                raise ValueError('Nonfinite updated parameter')
            losses.append(float(loss.detach()))
            norms.append(norm)
        if not any(not torch.equal(p, before[name]) for name, p in model.named_parameters()):
            raise ValueError('Optimizer changed no parameter')
        with torch.no_grad():
            model.eval()
            validation = batches['validation']
            result = model(observation_inputs(validation))
            contaminated = dict(validation, target=object(), target_mask=object(), auxiliary_target=object())
            torch.testing.assert_close(model(contaminated)['mean'], result['mean'], atol=0, rtol=0)
            validation_loss = path_objective(result, validation)['loss']
            if not torch.isfinite(validation_loss) or not torch.isfinite(result['mean']).all():
                raise ValueError('Nonfinite held-out forward check')
        record = {'representation': representation, 'options': options, 'optimizer_steps': 3,
                  'parameter_count': sum(p.numel() for p in model.parameters()),
                  'training_supervised_rows_after_gap': int(training['target_mask'].sum()),
                  'training_step_mse_yards2': losses, 'gradient_norms': norms,
                  'validation_forward_only_mse_yards2': float(validation_loss),
                  'finite_gradients': True, 'zero_masked_gradients': True,
                  'parameters_changed': True, 'forward_label_independent': True,
                  'shared_physical_mse_matches': True}
        records.append(record)
        print(json.dumps({'event': 'optimizer_configuration_complete', **record}), flush=True)
    evidence = {'status': 'complete', 'command': command,
                'scientific_scope': 'Bounded CPU autograd/interface checks only; losses are not forecasting score evidence',
                'selection_policy': 'Minimum/maximum request horizon per split; sorted game/play breaks ties; no coordinate/error selection',
                'completed_at_utc': datetime.now(timezone.utc).isoformat(),
                'optimizer': {'name': 'SGD', 'learning_rate': 1e-4, 'steps_per_configuration': 3},
                'configuration_count': len(records), 'total_optimizer_steps': 3 * len(records),
                'validation_optimizer_steps': 0, 'full_training': False, 'loader_workers': 0,
                'selection': selections, 'configurations': records, 'oracle_reuse': oracle,
                'cache_sha256': manifest['cache_sha256'], 'cache_bytes': manifest['cache_bytes'],
                'source_sha256': {str(path.relative_to(PROJECT)): sha256(path) for path in
                                  [Path(__file__), PROJECT / 'src/nfl_path_models.py',
                                   PROJECT / 'src/nfl_exploration_common.py', PROJECT / 'src/nfl_leading_dataset.py', SOURCE]},
                'cpu_environment': {'python': sys.version, 'executable': sys.executable,
                                    'torch': torch.__version__, 'numpy': np.__version__,
                                    'platform': platform.platform(), 'torch_threads': torch.get_num_threads(),
                                    **{name: os.environ.get(name) for name in
                                       ('CUDA_VISIBLE_DEVICES', 'PYTHONDONTWRITEBYTECODE', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS')},
                                    'gpu_operations': 0},
                'elapsed_seconds': time.monotonic() - started}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(evidence, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'event': 'complete', 'configurations': len(records),
                      'optimizer_steps': evidence['total_optimizer_steps'],
                      'elapsed_seconds': evidence['elapsed_seconds'],
                      'output': str(output.relative_to(PROJECT))}), flush=True)
    return evidence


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
    parser.add_argument('--optimizer-check-output', type=Path,
                        help='Reuse completed oracle and run only bounded cache optimizer checks; output under tests/.tmp/implementation_path_models')
    args = parser.parse_args()
    if args.optimizer_check_output is not None:
        bounded_optimizer_check(args.cache, args.optimizer_check_output, args.command)
    else:
        run_audit(args.cache, args.output, args.command)


if __name__ == '__main__':
    main()
