"""Train the checksum-pinned champion v13 numerics on a temporal split.

Only explicitly selected definitions are compiled from the archived notebook.
Run --help without importing the training dependencies. See the companion guide.
"""
import argparse
import ast
import copy
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'research/public_solutions/code/chack3/nfl2026-1st-place-train/source.py'
SOURCE_SHA256 = '6be46a4a8beccf14a65bbe3a18fd233cd00fc7d2281b1f396c08e5ba7e6f0fc2'
CONSTANTS = (
    'FIELD_WIDTH', 'FIELD_HEIGHT', 'MAX_PLAYER_NUM', 'MAX_IN_PLAYER_NUM',
    'MAX_OUT_PLAYER_NUM', 'player_roles', 'src_feat_names',
    'feature_mean', 'feature_std', 'target_mean', 'target_std',
)
DEFINITIONS = (
    'fix_seed', 'calc_score', 'unify_play_direction_input',
    'unify_play_direction_output', 'read_csvs', 'make_data_dict', 'TrainDataset',
    'seed_worker', 'Block', 'ResBlock', 'SequenceStem',
    'MyTransformerEncoderLayer', 'MyTransformerEncoder', 'Head', 'Model',
    'DictDotNotation',
)
EXCLUSIONS = {
    '2023091100_3167': 'output exceeds 48 frames',
    '2023122100_1450': 'output exceeds 48 frames',
    '2023091001_3216': 'missing passer',
    '2023112606_4180': 'missing passer',
    '2023121009_3594': 'missing passer',
}
KEYS = ['game_id', 'play_id', 'nfl_id', 'frame_id']


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def emit(output, event, **values):
    record = {'time_utc': datetime.now(timezone.utc).isoformat(), 'event': event, **values}
    line = json.dumps(record, allow_nan=False)
    print(line, flush=True)
    with (output / 'events.jsonl').open('a') as stream:
        stream.write(line + '\n')
    atomic_json(output / 'status.json', record)


def load_reference():
    """Hash first; literal-evaluate constants/config; compile selected defs only.

    This is an allowlist for this immutable source, not a sandbox for arbitrary
    Python. No imports, notebook expressions, CFG assignment, folds, filesystem
    setup, torch.compile, or training statements from the notebook are executed.
    """
    if sha256(SOURCE) != SOURCE_SHA256:
        raise ValueError(f'Archived source checksum mismatch: {SOURCE}')
    tree = ast.parse(SOURCE.read_text(), filename=str(SOURCE))
    namespace = dict(torch=torch, nn=torch.nn, F=torch.nn.functional, np=np,
                     pd=pd, os=os, random=random, copy=copy,
                     tqdm=lambda iterable, *args, **kwargs: iterable)
    constants, definitions, config_nodes, feature_nodes = {}, [], [], []
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if len(targets) != 1:
                continue
            target = targets[0]
            if isinstance(target, ast.Name) and target.id in CONSTANTS:
                if target.id in constants:
                    raise ValueError(f'Duplicate source constant {target.id}')
                constants[target.id] = ast.literal_eval(node.value)
            elif isinstance(target, ast.Name) and target.id == 'CFG':
                config_nodes.append(node.value)
            elif (isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name)
                  and target.value.id == 'CFG' and target.attr == 'ext_feat_names'):
                feature_nodes.append(node.value)
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in DEFINITIONS:
            definitions.append(node)
    if set(constants) != set(CONSTANTS) or tuple(n.name for n in definitions) != DEFINITIONS:
        raise ValueError('Archived source allowlist is incomplete, duplicated, or reordered')
    if len(config_nodes) != 1 or len(feature_nodes) != 1:
        raise ValueError('Expected exactly one active configuration and feature selection')
    namespace.update(constants)
    # Equivalent to the source's two comprehensions, without executing them.
    namespace['player_role_to_idx'] = {role: i for i, role in enumerate(constants['player_roles'])}
    namespace['src_feat_idx'] = {name: i for i, name in enumerate(constants['src_feat_names'])}
    module = ast.Module(body=definitions, type_ignores=[])
    exec(compile(module, str(SOURCE), 'exec'), namespace)

    def literal_config(node):
        if isinstance(node, ast.Call):
            if (not isinstance(node.func, ast.Name) or node.func.id != 'DictDotNotation'
                    or node.args or any(k.arg is None for k in node.keywords)):
                raise ValueError('Only literal DictDotNotation keyword configuration is allowed')
            return namespace['DictDotNotation'](**{k.arg: literal_config(k.value) for k in node.keywords})
        return ast.literal_eval(node)

    cfg = literal_config(config_nodes[0])
    cfg.ext_feat_names = ast.literal_eval(feature_nodes[0])
    extraction = {'constants': list(CONSTANTS),
                  'derived_indexes': ['player_role_to_idx', 'src_feat_idx'],
                  'definitions': {n.name: [n.lineno, n.end_lineno] for n in definitions},
                  'configuration': 'literal CFG keywords and active CFG.ext_feat_names only'}
    return namespace, cfg, extraction


class ReferenceEma:
    """Average floating tensors; copy integer buffers and module extra state.

    Sampler configuration is metadata, not a quantity to interpolate. Validate
    changed extra state before modifying any averaged parameters. Tensor-only
    reference models retain their original foreach interpolation numerics.
    """
    def __init__(self, model, decay):
        self.module = copy.deepcopy(model).eval()
        self.decay = decay
        self.updates = 0
        self.module.requires_grad_(False)

    def update(self, model):
        with torch.no_grad():
            averages, current = self.module.state_dict(), model.state_dict()
            if averages.keys() != current.keys():
                raise ValueError('EMA state schema changed')
            floating_averages, floating_current, copied_tensors, extra_updates = [], [], [], []
            for name, average in averages.items():
                value = current[name]
                if not isinstance(average, torch.Tensor) or not isinstance(value, torch.Tensor):
                    if isinstance(average, torch.Tensor) != isinstance(value, torch.Tensor):
                        raise ValueError(f'EMA state type changed: {name}')
                    if name != '_extra_state' and not name.endswith('._extra_state'):
                        raise ValueError(f'Unsupported non-tensor EMA state: {name}')
                    # get_extra_state may construct a fresh metadata dict each
                    # time. Unchanged configuration needs no copy or setter.
                    if _extra_state_equal(average, value):
                        continue
                    module_name = name.removesuffix('_extra_state').removesuffix('.')
                    destination = self.module.get_submodule(module_name)
                    candidate = copy.deepcopy(destination)
                    candidate.set_extra_state(copy.deepcopy(value))
                    extra_updates.append((destination, copy.deepcopy(value)))
                    continue
                if (average.shape != value.shape or average.dtype != value.dtype
                        or average.device != value.device):
                    raise ValueError(f'EMA tensor schema changed: {name}')
                if average.is_floating_point():
                    floating_averages.append(average)
                    floating_current.append(value)
                else:
                    copied_tensors.append((average, value))
            for destination, value in extra_updates:
                destination.set_extra_state(value)
            for average, value in copied_tensors:
                average.copy_(value)
            if floating_averages:
                torch._foreach_lerp_(floating_averages, floating_current, weight=1.0 - self.decay)
        self.updates += 1


def _extra_state_equal(first, second):
    """Compare nested checkpoint metadata without tensor truth-value errors."""
    if type(first) is not type(second):
        return False
    if isinstance(first, torch.Tensor):
        return torch.equal(first, second)
    if isinstance(first, dict):
        return first.keys() == second.keys() and all(_extra_state_equal(first[key], second[key]) for key in first)
    if isinstance(first, (list, tuple)):
        return len(first) == len(second) and all(_extra_state_equal(one, two)
                                                for one, two in zip(first, second, strict=True))
    return first == second


def raw_targets_and_manifest(train_path):
    inputs = sorted(train_path.glob('input_2023_w*.csv'))
    outputs = sorted(train_path.glob('output_2023_w*.csv'))
    if not inputs or [p.name.replace('input_', '') for p in inputs] != [p.name.replace('output_', '') for p in outputs]:
        raise ValueError('Missing or unpaired weekly raw CSV files')
    paths = inputs + outputs
    with ThreadPoolExecutor(max_workers=4) as pool:
        hashes = list(pool.map(sha256, paths))
    manifest = [{'path': str(p.relative_to(ROOT)), 'bytes': p.stat().st_size, 'sha256': h}
                for p, h in zip(paths, hashes, strict=True)]
    frames = []
    for path in outputs:
        frame = pd.read_csv(path, dtype={key: str for key in KEYS[:3]}, usecols=KEYS + ['x', 'y'])
        frame['week'] = int(path.stem.rsplit('w', 1)[1])
        frame = frame.rename(columns={'x': 'original_x', 'y': 'original_y'})
        frames.append(frame)
    raw = pd.concat(frames, ignore_index=True)
    if raw.duplicated(KEYS).any() or not np.isfinite(raw[['original_x', 'original_y']]).all().all():
        raise ValueError('Duplicate keys or non-finite raw target coordinates')
    return raw, manifest


def prepare_data(reference, cfg, args, output):
    path = ROOT / 'data/raw/train'
    emit(output, 'reading_raw_csvs', path=str(path))
    raw, manifest = raw_targets_and_manifest(path)
    # These are the unmodified source transformations, including angle conversion,
    # two-axis left-play rotation, float64 arithmetic, and last-position merge.
    inputs, targets = reference['read_csvs'](path)
    if targets.duplicated(KEYS).any() or len(targets) != len(raw):
        raise ValueError('Source read_csvs lost or duplicated raw targets in its inner merge')
    targets = targets.merge(raw, on=KEYS, how='outer', validate='one_to_one', indicator=True)
    if not targets['_merge'].eq('both').all():
        raise ValueError('Source target identities do not match independent raw CSV keys')
    targets = targets.drop(columns='_merge')
    left = targets['play_direction'].eq('left').to_numpy()
    original = targets[['original_x', 'original_y']].to_numpy()
    expected = np.where(left[:, None], np.array([120.0, 53.3]) - original, original)
    np.testing.assert_allclose(targets[['x', 'y']].to_numpy(), expected, rtol=0, atol=1e-10)
    inputs = inputs.sort_values(['game_play_id', 'nfl_id', 'frame_id']).reset_index(drop=True)
    targets = targets.sort_values(['game_play_id', 'nfl_id', 'frame_id']).reset_index(drop=True)
    if inputs.duplicated(KEYS).any():
        raise ValueError('Duplicate historical player/frame identities')
    weeks = targets[['game_play_id', 'week']].drop_duplicates()
    if weeks['game_play_id'].duplicated().any():
        raise ValueError('A play appears in multiple weekly files')
    plays = inputs[['game_play_id', 'game_id', 'play_id']].drop_duplicates()
    plays = plays.merge(weeks, on='game_play_id', how='left', validate='one_to_one')
    if plays['week'].isna().any():
        raise ValueError('An input play has no targets')
    if not set(args.validation_weeks) <= set(plays['week']):
        raise ValueError('Requested validation week is absent')
    training = plays[plays['week'] < min(args.validation_weeks)].copy()
    excluded = training[training['game_play_id'].isin(EXCLUSIONS)].copy()
    training = training[~training['game_play_id'].isin(EXCLUSIONS)].copy()
    validation = plays[plays['week'].isin(args.validation_weeks)].copy()
    if args.limit_train_plays is not None:
        training = training.head(args.limit_train_plays)
    if args.limit_val_plays is not None:
        validation = validation.head(args.limit_val_plays)
    training, validation = training.reset_index(drop=True), validation.reset_index(drop=True)
    if training.empty or validation.empty or set(training['game_id']) & set(validation['game_id']):
        raise ValueError('Empty split or overlapping training/validation games')
    selected = set(training['game_play_id']) | set(validation['game_play_id'])
    inputs = inputs[inputs['game_play_id'].isin(selected)].reset_index(drop=True)
    targets = targets[targets['game_play_id'].isin(selected)].reset_index(drop=True)
    emit(output, 'checking_alignment', training_plays=len(training), validation_plays=len(validation))
    output_groups = targets.groupby('game_play_id', sort=False)
    for index, (play, history) in enumerate(inputs.groupby('game_play_id', sort=False), 1):
        future = output_groups.get_group(play)
        info = history[['nfl_id', 'player_role', 'player_to_predict', 'num_frames_output', 'play_direction']].drop_duplicates()
        ids = history['nfl_id'].drop_duplicates().to_numpy()
        target_ids = future['nfl_id'].drop_duplicates().to_numpy()
        frames = np.sort(history['frame_id'].unique())
        horizon = int(future['frame_id'].max())
        if (len(info) != len(ids) or not 1 <= len(ids) <= 22 or len(frames) < 2
                or not np.array_equal(frames, np.arange(frames[0], frames[-1] + 1))
                or len(history) != len(ids) * len(frames)):
            raise ValueError(f'Inconsistent historical grid/metadata in {play}')
        if not np.array_equal(history['frame_id'].to_numpy(), np.tile(frames, len(ids))):
            raise ValueError(f'History ordering mismatch in {play}')
        expected_ids = info.loc[info['player_to_predict'], 'nfl_id'].to_numpy()
        if not np.array_equal(expected_ids, target_ids) or not len(target_ids):
            raise ValueError(f'Target player identity/order mismatch in {play}')
        if (not 1 <= horizon <= 48 or len(future) != len(target_ids) * horizon
                or not info['num_frames_output'].eq(horizon).all()
                or not np.array_equal(future['frame_id'].to_numpy(), np.tile(np.arange(1, horizon + 1), len(target_ids)))):
            raise ValueError(f'Unsupported/incomplete future grid in {play}; validation is never excluded')
        if (info['player_role'].eq('Passer').sum() != 1
                or info['player_role'].eq('Targeted Receiver').sum() != 1
                or not info['player_role'].isin(reference['player_roles']).all()
                or info['play_direction'].nunique() != 1
                or not info['play_direction'].isin(['left', 'right']).all()
                or len(history[['ball_land_x', 'ball_land_y']].drop_duplicates()) != 1):
            raise ValueError(f'Unsupported roles/direction/landing point in {play}; no fallback is applied')
        last = history.drop_duplicates('nfl_id', keep='last').set_index('nfl_id')
        expected_last = last.loc[future['nfl_id'], ['x', 'y']].to_numpy()
        np.testing.assert_allclose(future[['x_last', 'y_last']].to_numpy(), expected_last, rtol=0, atol=0)
        if not np.isfinite(history[['x', 'y', 'ball_land_x', 'ball_land_y']]).all().all():
            raise ValueError(f'Non-finite geometry in {play}')
        if index % 1000 == 0:
            emit(output, 'alignment_progress', completed=index, total=len(selected))
    emit(output, 'building_source_data_dict', plays=len(selected))
    data = reference['make_data_dict'](inputs, targets)
    # Validate the source's target-first permutation, not just sorted row counts.
    for play, item in data.items():
        output_ids = item['o_df']['nfl_id'].drop_duplicates().tolist()
        if item['i_info_df']['nfl_id'].tolist()[:len(output_ids)] != output_ids:
            raise ValueError(f'Source target-prefix identity mismatch in {play}')
        np.testing.assert_array_equal(item['o_data'].reshape(-1, 2), item['o_df'][['x', 'y']].to_numpy(np.float32))
    split = {'training': training.to_dict('records'), 'validation': validation.to_dict('records'),
             'training_exclusions': [{**r, 'reason': EXCLUSIONS[r['game_play_id']]}
                                     for r in excluded.to_dict('records')]}
    atomic_json(output / 'split.json', split)
    return training, validation, data, manifest


def evaluate(model, loader, dataset, device, reference):
    """Decode in source float64 statistics; verify against independent raw truth."""
    model.eval()
    predictions, squared_error, coordinates = [], 0.0, 0
    offset = 0
    with torch.inference_mode():
        for batch in loader:
            data = {key: value.to(device) for key, value in batch.items()}
            # The notebook validates in full precision, with no autocast.
            means = model.inference(data).cpu().numpy()
            for i in range(len(means)):
                play = dataset.df.iloc[offset]['game_play_id']
                item = dataset.data_dict[play]
                count, horizon = item['o_data'].shape[:2]
                normalized = means[i, :, :count, :horizon].transpose(1, 2, 0).reshape(-1, 2)
                rows = item['o_df']
                xy = dataset.target_rescaling(normalized) + rows[['x_last', 'y_last']].to_numpy()
                canonical_error = xy - rows[['x', 'y']].to_numpy()
                squared_error += float(np.square(canonical_error).sum(dtype=np.float64))
                coordinates += canonical_error.size
                left = rows['play_direction'].eq('left').to_numpy()
                xy = np.where(left[:, None], np.array([120.0, 53.3]) - xy, xy)
                frame = rows[KEYS + ['week', 'play_direction', 'original_x', 'original_y']].copy()
                frame = frame.rename(columns={'original_x': 'x', 'original_y': 'y'})
                frame[['pred_x', 'pred_y']] = xy
                predictions.append(frame)
                offset += 1
    frame = pd.concat(predictions, ignore_index=True)
    score = float(np.sqrt(squared_error / coordinates))
    independent = float(reference['calc_score'](frame))
    if (offset != len(dataset) or len(frame) != len(dataset.valid_df) or frame.duplicated(KEYS).any()
            or not np.isfinite(frame[['pred_x', 'pred_y']]).all().all()
            or not np.isclose(score, independent, rtol=0, atol=1e-10)):
        raise ValueError(f'Independent original-coordinate scoring failed: {score} vs {independent}')
    return score, independent, frame


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True, help='New run directory, inside this project')
    p.add_argument('--epochs', type=int, default=60, help='Actual single-dataset traversals (source logical epoch = six)')
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--validation-weeks', nargs='+', type=int, default=[17, 18])
    p.add_argument('--limit-train-plays', type=int)
    p.add_argument('--limit-val-plays', type=int)
    p.add_argument('--ema-start-after-passes', type=int, default=30, help='Create EMA before pass 31 by default')
    p.add_argument('--workers', type=int, default=2, help='Source default: two seeded DataLoader workers')
    p.add_argument('--threads', type=int, default=6)
    p.add_argument('--progress-seconds', type=float, default=30.0)
    return p


def main():
    args = parser().parse_args()
    for name in ['epochs', 'batch_size', 'threads', 'limit_train_plays', 'limit_val_plays', 'progress_seconds']:
        value = getattr(args, name)
        if value is not None and value <= 0:
            raise ValueError(f'{name} must be positive')
    if args.workers < 0 or args.ema_start_after_passes < 0 or not 0 <= args.seed < 2**32:
        raise ValueError('Invalid workers, EMA start, or seed')
    if len(set(args.validation_weeks)) != len(args.validation_weeks) or not all(2 <= w <= 18 for w in args.validation_weeks):
        raise ValueError('Validation weeks must be distinct weeks within 2..18')
    output = Path(args.output).resolve()
    if not output.is_relative_to(ROOT):
        raise ValueError('Output must remain inside the project workspace')
    # In-process changes only. No shell configuration or shared files are changed.
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    global np, pd, torch
    import numpy as np
    import pandas as pd
    import torch
    reference, cfg, extraction = load_reference()
    torch.set_num_threads(args.threads)
    reference['fix_seed'](args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # Deterministic CUDA backward for the source's need_weights=False attention.
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    device = torch.device(args.device)
    if device.type not in ('cuda', 'cpu'):
        raise ValueError('Use a CPU or CUDA device')
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('Requested CUDA device is unavailable')
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    output.mkdir(parents=True, exist_ok=False)
    try:
        run(args, output, device, reference, cfg, extraction)
    except BaseException as error:
        emit(output, 'failed', error_type=type(error).__name__, message=str(error))
        raise


def run(args, output, device, reference, cfg, extraction):
    started = time.monotonic()
    emit(output, 'starting', arguments=vars(args), source_sha256=SOURCE_SHA256)
    training, validation, data, manifest = prepare_data(reference, cfg, args, output)
    train_data = reference['TrainDataset'](training, data, cfg, data_repeat_factor=1, is_train=True)
    val_data = reference['TrainDataset'](validation, data, cfg, is_train=False)
    generator = torch.Generator().manual_seed(args.seed)
    loader_options = dict(batch_size=args.batch_size, num_workers=args.workers,
                          worker_init_fn=reference['seed_worker'], generator=generator,
                          persistent_workers=False, pin_memory=device.type == 'cuda')
    loader = torch.utils.data.DataLoader(train_data, shuffle=True, drop_last=True, **loader_options)
    val_loader = torch.utils.data.DataLoader(val_data, shuffle=False, drop_last=False, **loader_options)
    if not len(loader):
        raise ValueError('Training has fewer plays than batch size with source drop_last=True; lower --batch-size')
    model = reference['Model'](input_dim=len(cfg.ext_feat_names), output_sequence_size=cfg.output_sequence_size,
                               loss_fn=torch.nn.GaussianNLLLoss(eps=0.0, reduction='none'),
                               model_param=cfg.model_param).to(device)
    optimizer = torch.optim.RAdam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay,
                                  decoupled_weight_decay=True)
    # Source recreates this per logical epoch. Here it is recreated per actual pass.
    conditions = {
        'arguments': vars(args), 'source_version': 13, 'source_url': 'https://www.kaggle.com/code/chack3/nfl2026-1st-place-train',
        'source_sha256': SOURCE_SHA256, 'runner_sha256': sha256(Path(__file__)),
        'started_at_utc': datetime.now(timezone.utc).isoformat(), 'extraction': extraction,
        'source_configuration': dict(cfg), 'dataset_files': manifest,
        'training_plays': len(training), 'validation_plays': len(validation),
        'training_target_rows': len(train_data.valid_df), 'validation_target_rows': len(val_data.valid_df),
        'batches_per_pass': len(loader), 'dropped_training_plays_per_pass': len(training) % args.batch_size,
        'parameter_count': sum(p.numel() for p in model.parameters()),
        'python': sys.version, 'dependencies': {name: importlib.metadata.version(name)
                                               for name in ['torch', 'numpy', 'pandas', 'scikit-learn']},
        'torch_cuda': torch.version.cuda, 'gpu_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU',
        'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'git_commit': subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
        'git_status': subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain'], text=True).splitlines(),
        'deterministic_algorithms': True, 'tf32': False, 'torch_compile': False,
        'training_precision': 'CUDA FP16 autocast + GradScaler(init_scale=1024), CPU FP32 smoke',
        'validation_precision': 'FP32; source statistics/coordinate decoding in NumPy float64',
        'optimizer': 'RAdam lr=0.0005 weight_decay=0.0001 decoupled_weight_decay=True; no scheduler',
        'ema_policy': 'Copy model after configured passes; then fixed decay 0.9995 each batch; average float parameters/buffers, copy integer buffers',
        'evaluation_policy': 'Each actual pass; live model before EMA, EMA thereafter; best overall pooled coordinate RMSE',
        'budget': {'actual_passes': args.epochs, 'source_logical_epoch_equivalent': args.epochs / 6,
                   'source_original_actual_passes': 210, 'ema_start_after_actual_passes': args.ema_start_after_passes},
    }
    # dict(cfg) is shallow: cfg.model_param remains an extracted DictDotNotation
    # whose synthetic module cannot be pickled. Checkpoints contain plain types.
    conditions = json.loads(json.dumps(conditions, allow_nan=False))
    atomic_json(output / 'conditions.json', conditions)
    (output / 'source.py').write_bytes(SOURCE.read_bytes())
    (output / 'runner.py').write_bytes(Path(__file__).read_bytes())
    emit(output, 'data_ready', training_plays=len(training), validation_plays=len(validation),
         batches_per_pass=len(loader), parameter_count=conditions['parameter_count'])
    best, best_pass, ema, optimizer_steps = float('inf'), 0, None, 0
    training_started = time.monotonic()
    for actual_pass in range(1, args.epochs + 1):
        pass_started = last_report = time.monotonic()
        if actual_pass == args.ema_start_after_passes + 1:
            ema = ReferenceEma(model, cfg.ema_decay)
            emit(output, 'ema_started', actual_pass=actual_pass, completed_passes=actual_pass - 1)
        model.train()
        scaler = torch.amp.GradScaler('cuda', init_scale=1024.0, enabled=device.type == 'cuda')
        weighted_loss, source_weight, skipped_steps = 0.0, 0, 0
        for batch_index, batch in enumerate(loader, 1):
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad()
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
                loss = model(batch, return_pred=False)['loss']
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Non-finite loss in pass {actual_pass}, batch {batch_index}')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.grad_max_norm)
            if device.type == 'cpu' and not torch.isfinite(norm):
                raise FloatingPointError('Non-finite CPU gradient norm')
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            skipped = scaler.get_scale() < previous_scale
            skipped_steps += int(skipped)
            optimizer_steps += int(not skipped)
            # Source calls update even when GradScaler skips an optimizer step.
            if ema is not None:
                ema.update(model)
            weight = int(batch['num_frame_output'].sum()) * 2
            weighted_loss += float(loss.detach()) * weight
            source_weight += weight
            now = time.monotonic()
            if now - last_report >= args.progress_seconds:
                fraction = actual_pass - 1 + batch_index / len(loader)
                elapsed = now - training_started
                emit(output, 'training_progress', actual_pass=actual_pass, total_passes=args.epochs,
                     batch=batch_index, total_batches=len(loader), train_loss=weighted_loss / source_weight,
                     estimated_remaining_seconds=elapsed / fraction * (args.epochs - fraction),
                     gradient_scale=scaler.get_scale(), skipped_optimizer_steps=skipped_steps)
                last_report = now
        selected_model = model if ema is None else ema.module
        score, independent, predictions = evaluate(selected_model, val_loader, val_data, device, reference)
        kind = 'live' if ema is None else 'ema'
        if score < best:
            best, best_pass = score, actual_pass
            predictions.to_csv(output / 'validation_predictions.csv', index=False, float_format='%.17g')
            saved = pd.read_csv(output / 'validation_predictions.csv', dtype={key: str for key in KEYS[:3]}, float_precision='round_trip')
            saved_score = float(reference['calc_score'](saved))
            if not np.isclose(saved_score, score, rtol=0, atol=1e-10):
                raise ValueError('Saved prediction metric does not match independently verified score')
            torch.save({'state_dict': selected_model.state_dict(), 'actual_pass': actual_pass,
                        'model_kind': kind, 'rmse_yards': score, 'conditions': conditions}, output / 'best.pt')
            atomic_json(output / 'best.json', {'actual_pass': actual_pass, 'model_kind': kind,
                        'rmse_yards': score, 'independent_original_coordinate_rmse_yards': independent,
                        'saved_prediction_rmse_yards': saved_score, 'validation_rows': len(saved)})
        elapsed = time.monotonic() - training_started
        record = dict(actual_pass=actual_pass, total_passes=args.epochs, source_logical_epoch_equivalent=actual_pass / 6,
                      train_loss=weighted_loss / source_weight, validation_rmse_yards=score,
                      independent_original_coordinate_rmse_yards=independent, evaluated_model=kind,
                      best_rmse_yards=best, best_pass=best_pass, pass_seconds=time.monotonic() - pass_started,
                      elapsed_seconds=elapsed, estimated_remaining_seconds=elapsed / actual_pass * (args.epochs - actual_pass),
                      ema_updates=0 if ema is None else ema.updates, optimizer_steps=optimizer_steps,
                      skipped_optimizer_steps=skipped_steps)
        with (output / 'epochs.jsonl').open('a') as stream:
            stream.write(json.dumps(record, allow_nan=False) + '\n')
        emit(output, 'pass_complete', **record)
    result = {'best_rmse_yards': best, 'best_pass': best_pass, 'actual_passes': args.epochs,
              'elapsed_seconds': time.monotonic() - started,
              'prediction_sha256': sha256(output / 'validation_predictions.csv'),
              'checkpoint_sha256': sha256(output / 'best.pt'), 'conditions': conditions}
    atomic_json(output / 'result.json', result)
    emit(output, 'complete', best_rmse_yards=best, best_pass=best_pass, actual_passes=args.epochs)


if __name__ == '__main__':
    main()
