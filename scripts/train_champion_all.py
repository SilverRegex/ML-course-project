"""Fit the archived champion on weeks 1..18 for a preselected fixed pass count.

The completed reference selection run fixes the budget before any final fit.
Original reference data transforms, statistics, augmentation, model and loss
are reused. There is no validation, checkpoint selection or mock/private truth
read. --epochs is an explicit smoke-only override and requires a play limit.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_champion_reference as ref


ROOT = ref.ROOT
EMA_START_AFTER_PASSES = 30
WEEKS = list(range(1, 19))


def positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f'{name} must be a positive integer')
    return value


def load_selection(directory):
    """Snapshot a completed reference result; never load its model weights."""
    directory = Path(directory).resolve()
    result_path = directory / 'result.json'
    if not result_path.is_file():
        raise ValueError(f'Selection run must be completed (result.json required): {directory}')
    snapshots = {}
    for name in ('result.json', 'conditions.json', 'split.json', 'best.json', 'source.py', 'runner.py'):
        path = directory / name
        if path.is_file():
            snapshots[name] = path.read_bytes()
    result = json.loads(snapshots['result.json'])
    if not isinstance(result, dict) or not isinstance(result.get('conditions'), dict):
        raise ValueError('Selection result must contain completed reference conditions')
    conditions = result['conditions']
    if 'conditions.json' not in snapshots or json.loads(snapshots['conditions.json']) != conditions:
        raise ValueError('Selection result and conditions.json must agree')
    if conditions.get('source_version') != 13 or conditions.get('source_sha256') != ref.SOURCE_SHA256:
        raise ValueError('Selection must use the checksum-pinned version 13 reference')
    selected = positive_integer(result.get('best_pass'), 'selection best_pass')
    total = positive_integer(result.get('actual_passes'), 'selection actual_passes')
    if selected > total:
        raise ValueError('Selection best_pass exceeds completed actual_passes')
    score = result.get('best_rmse_yards')
    if isinstance(score, bool) or not isinstance(score, (float, int)) or not math.isfinite(score) or score < 0:
        raise ValueError('Selection result must contain a finite best_rmse_yards')
    evidence = {
        'directory': str(directory), 'selected_actual_passes': selected,
        'result': result,
        'files': {name: {'path': str(directory / name), 'bytes': len(content),
                         'sha256': hashlib.sha256(content).hexdigest()}
                  for name, content in snapshots.items()},
        'selection_checkpoint_sha256': result.get('checkpoint_sha256'),
        'policy': 'Completed temporal reference result fixes the final budget; selection weights are not reused',
    }
    return evidence, snapshots


def fixed_pass_count(selection, epochs=None, limit_train_plays=None):
    if limit_train_plays is not None:
        positive_integer(limit_train_plays, 'limit_train_plays')
    if epochs is not None:
        positive_integer(epochs, 'epochs')
        if limit_train_plays is None:
            raise ValueError('--epochs is smoke-only and requires --limit-train-plays')
        return epochs
    return positive_integer(selection['selected_actual_passes'], 'selected_actual_passes')


def combine_all_training(training, validation, data, limit_train_plays=None):
    """Concatenate disjoint prepared splits and prove every retained play is used."""
    import pandas as pd

    columns = ['game_play_id', 'game_id', 'play_id', 'week']
    for name, frame in (('training', training), ('validation', validation)):
        if frame.empty or not set(columns) <= set(frame.columns) or frame[columns].isna().any().any():
            raise ValueError(f'{name}: missing/empty play identities')
        if frame['game_play_id'].duplicated().any() or frame.duplicated(['game_id', 'play_id']).any():
            raise ValueError(f'{name}: duplicate play identities')
    if (set(training['game_play_id']) & set(validation['game_play_id'])
            or set(training['game_id']) & set(validation['game_id'])):
        raise ValueError('Prepared training/validation splits must be disjoint by game and play')
    if not training['week'].isin(range(1, 17)).all() or not validation['week'].isin([17, 18]).all():
        raise ValueError('Expected prepared weeks 1..16 and 17..18')
    combined = pd.concat([training, validation], ignore_index=True)
    if combined['game_play_id'].isin(ref.EXCLUSIONS).any():
        raise ValueError('Known excluded play unexpectedly entered final training')
    if set(combined['game_play_id']) != set(data):
        raise ValueError('Concatenated splits do not cover exactly the prepared data dictionary')
    combined = combined.sort_values(['game_play_id']).reset_index(drop=True)
    if limit_train_plays is not None:
        positive_integer(limit_train_plays, 'limit_train_plays')
        combined = combined.head(limit_train_plays).copy()
    selected_data = {play: data[play] for play in combined['game_play_id']}
    target_rows = sum(len(item['o_df']) for item in selected_data.values())
    if target_rows < 1:
        raise ValueError('Final training has no target rows')
    return combined, selected_data, target_rows


def verify_dataset_files(manifest, selection):
    """Require all 18 current-season paired files, identical to selection data."""
    expected = {f'data/raw/train/{kind}_2023_w{week:02d}.csv'
                for kind in ('input', 'output') for week in WEEKS}
    current = {item['path']: item['sha256'] for item in manifest}
    if len(manifest) != len(expected) or set(current) != expected:
        raise ValueError('Final training requires exactly the 36 paired weeks 1..18 CSV files')
    recorded = selection['result']['conditions'].get('dataset_files', [])
    original = {item['path']: item['sha256'] for item in recorded}
    if current != original or len(recorded) != len(expected):
        raise ValueError('Final dataset file hashes differ from the immutable selection run')


def verify_selection_unchanged(selection):
    for name, artifact in selection['files'].items():
        path = Path(artifact['path'])
        if not path.is_file() or ref.sha256(path) != artifact['sha256']:
            raise ValueError(f'Selection artifact changed during final training: {name}')


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--selection-run', required=True, help='Completed train_champion_reference run directory')
    p.add_argument('--output', required=True, help='New run directory inside this project')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--limit-train-plays', type=int, help='Limit the combined all-week dataset for smoke checks')
    p.add_argument('--epochs', type=int, help='Smoke-only actual-pass override; otherwise selection best_pass')
    p.add_argument('--batch-size', type=int, help='Default: original source batchsize1 (64)')
    p.add_argument('--threads', type=int, default=6)
    p.add_argument('--progress-seconds', type=float, default=30.0)
    return p


def run(args, output, device, reference, cfg, extraction, selection, snapshots, passes):
    import torch

    started = time.monotonic()
    smoke = args.limit_train_plays is not None
    ref.emit(output, 'starting', arguments=vars(args), actual_passes=passes)
    selection_dir = output / 'selection'
    selection_dir.mkdir()
    for name, content in snapshots.items():
        (selection_dir / name).write_bytes(content)
    ref.atomic_json(output / 'selection.json', selection)
    # The original helper performs all raw transforms and player/frame checks.
    # Both preparation limits are None; any smoke limit applies AFTER union.
    preparation = SimpleNamespace(validation_weeks=[17, 18], limit_train_plays=None, limit_val_plays=None)
    training, validation, data, manifest = ref.prepare_data(reference, cfg, preparation, output)
    verify_dataset_files(manifest, selection)
    if set(training['week']) | set(validation['week']) != set(WEEKS):
        raise ValueError('Prepared data does not contain every labeled week 1..18')
    original_split = json.loads((output / 'split.json').read_text())
    (output / 'preparation_split.json').write_bytes((output / 'split.json').read_bytes())
    combined, data, target_rows = combine_all_training(training, validation, data, args.limit_train_plays)
    split = {'training': combined.to_dict('records'), 'validation': [],
             'training_exclusions': original_split['training_exclusions'],
             'preparation_split_sha256': ref.sha256(output / 'preparation_split.json'),
             'prepared_training_plays': len(training), 'prepared_validation_plays': len(validation),
             'all_retained_plays_before_smoke_limit': len(training) + len(validation),
             'training_weeks': sorted(int(w) for w in combined['week'].unique())}
    ref.atomic_json(output / 'split.json', split)
    train_data = reference['TrainDataset'](combined, data, cfg, data_repeat_factor=1, is_train=True)
    if len(train_data) != len(combined) or len(train_data.valid_df) != target_rows:
        raise ValueError('Source TrainDataset play/target counts changed after final union')
    batch_size = cfg.batchsize1 if args.batch_size is None else args.batch_size
    generator = torch.Generator().manual_seed(args.seed)
    loader = torch.utils.data.DataLoader(
        train_data, batch_size=batch_size, shuffle=True, drop_last=True,
        num_workers=args.workers, worker_init_fn=reference['seed_worker'],
        generator=generator, persistent_workers=False, pin_memory=device.type == 'cuda',
    )
    if not len(loader):
        raise ValueError('Source drop_last=True gives no batches; lower --batch-size for smoke')
    model = reference['Model'](
        input_dim=len(cfg.ext_feat_names), output_sequence_size=cfg.output_sequence_size,
        loss_fn=torch.nn.GaussianNLLLoss(eps=0.0, reduction='none'), model_param=cfg.model_param,
    ).to(device)
    optimizer = torch.optim.RAdam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay,
                                  decoupled_weight_decay=True)
    sources = {'source.py': ref.SOURCE, 'runner.py': Path(__file__),
               'reference_runner.py': Path(ref.__file__)}
    for name, path in sources.items():
        (output / name).write_bytes(path.read_bytes())
    conditions = {
        'arguments': vars(args), 'source_version': 13, 'source_sha256': ref.SOURCE_SHA256,
        'source_url': 'https://www.kaggle.com/code/chack3/nfl2026-1st-place-train',
        'runner_sha256': ref.sha256(Path(__file__)),
        'source_files': {name: ref.sha256(output / name) for name in sources},
        'source_configuration': dict(cfg), 'extraction': extraction,
        'dataset_files': manifest, 'selection': selection,
        'started_at_utc': datetime.now(timezone.utc).isoformat(),
        'training_plays': len(combined), 'training_target_rows': target_rows,
        'training_weeks': split['training_weeks'], 'validation_plays': 0, 'validation_target_rows': 0,
        'split_sha256': ref.sha256(output / 'split.json'), 'smoke_only': smoke,
        'batches_per_pass': len(loader), 'batch_size': batch_size,
        'dropped_training_plays_per_pass': len(combined) % batch_size,
        'parameter_count': sum(p.numel() for p in model.parameters()),
        'python': sys.version,
        'dependencies': {name: importlib.metadata.version(name) for name in
                         ('torch', 'numpy', 'pandas', 'scikit-learn')},
        'torch_cuda': torch.version.cuda,
        'gpu_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU',
        'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'git_commit': subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
        'git_status': subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain'], text=True).splitlines(),
        'deterministic_algorithms': True, 'tf32': False, 'torch_compile': False,
        'training_precision': 'CUDA FP16 autocast; GradScaler(init_scale=1024) recreated each pass; CPU FP32 smoke',
        'optimizer': 'RAdam lr=0.0005 weight_decay=0.0001 decoupled_weight_decay=True; no scheduler',
        'ema_policy': 'Create before pass 31; decay 0.9995 every batch including skipped optimizer steps; source ReferenceEma',
        'protocol': 'All current-season weeks 1..18 labels minus five known exclusions; no validation or final-fit checkpoint selection; no private/mock future truth',
        'checkpoint_policy': 'Last EMA at fixed selected budget; live model only if budget ends before EMA creation',
        'budget': {'actual_passes': passes, 'selection_best_pass': selection['selected_actual_passes'],
                   'source_logical_epoch_equivalent': passes / 6,
                   'ema_start_after_actual_passes': EMA_START_AFTER_PASSES,
                   'smoke_pass_override': args.epochs},
    }
    conditions = json.loads(json.dumps(conditions, allow_nan=False))
    ref.atomic_json(output / 'conditions.json', conditions)
    ref.emit(output, 'data_ready', training_plays=len(combined), training_target_rows=target_rows,
             batches_per_pass=len(loader), actual_passes=passes, smoke_only=smoke)
    ema, optimizer_steps = None, 0
    training_started = time.monotonic()
    for actual_pass in range(1, passes + 1):
        pass_started = last_report = time.monotonic()
        if actual_pass == EMA_START_AFTER_PASSES + 1:
            ema = ref.ReferenceEma(model, cfg.ema_decay)
            ref.emit(output, 'ema_started', actual_pass=actual_pass)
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
            if ema is not None:
                ema.update(model)
            weight = int(batch['num_frame_output'].sum()) * 2
            weighted_loss += float(loss.detach()) * weight
            source_weight += weight
            now = time.monotonic()
            if now - last_report >= args.progress_seconds:
                fraction = actual_pass - 1 + batch_index / len(loader)
                elapsed = now - training_started
                ref.emit(output, 'training_progress', actual_pass=actual_pass, total_passes=passes,
                         batch=batch_index, total_batches=len(loader), train_loss=weighted_loss / source_weight,
                         elapsed_seconds=elapsed,
                         estimated_remaining_seconds=elapsed / fraction * (passes - fraction),
                         gradient_scale=scaler.get_scale(), skipped_optimizer_steps=skipped_steps)
                last_report = now
        elapsed = time.monotonic() - training_started
        record = dict(actual_pass=actual_pass, total_passes=passes,
                      train_loss=weighted_loss / source_weight,
                      pass_seconds=time.monotonic() - pass_started, elapsed_seconds=elapsed,
                      estimated_remaining_seconds=elapsed / actual_pass * (passes - actual_pass),
                      ema_updates=0 if ema is None else ema.updates, optimizer_steps=optimizer_steps,
                      skipped_optimizer_steps=skipped_steps)
        with (output / 'epochs.jsonl').open('a') as stream:
            stream.write(json.dumps(record, allow_nan=False) + '\n')
        ref.emit(output, 'pass_complete', **record)
    verify_selection_unchanged(selection)
    final_model = model if ema is None else ema.module
    kind = 'live' if ema is None else 'ema'
    torch.save({'state_dict': final_model.state_dict(), 'actual_pass': passes,
                'model_kind': kind, 'conditions': conditions}, output / 'final.pt')
    result = {'actual_passes': passes, 'selected_actual_passes': selection['selected_actual_passes'],
              'model_kind': kind, 'smoke_only': smoke, 'training_plays': len(combined),
              'training_target_rows': target_rows, 'ema_updates': 0 if ema is None else ema.updates,
              'optimizer_steps': optimizer_steps, 'elapsed_seconds': time.monotonic() - started,
              'checkpoint_sha256': ref.sha256(output / 'final.pt'),
              'conditions_sha256': ref.sha256(output / 'conditions.json'),
              'selection_sha256': ref.sha256(output / 'selection.json'), 'conditions': conditions}
    ref.atomic_json(output / 'result.json', result)
    ref.emit(output, 'complete', actual_passes=passes, model_kind=kind,
             checkpoint_sha256=result['checkpoint_sha256'], elapsed_seconds=result['elapsed_seconds'])


def main():
    args = parser().parse_args()
    selection, snapshots = load_selection(args.selection_run)
    passes = fixed_pass_count(selection, args.epochs, args.limit_train_plays)
    positive_integer(args.threads, 'threads')
    if args.batch_size is not None:
        positive_integer(args.batch_size, 'batch_size')
    if args.workers < 0 or not 0 <= args.seed < 2**32 or not math.isfinite(args.progress_seconds) or args.progress_seconds <= 0:
        raise ValueError('Invalid workers, seed or progress interval')
    selected_args = selection['result']['conditions'].get('arguments', {})
    if args.limit_train_plays is None and any(selected_args.get(name) is not None
                                            for name in ('limit_train_plays', 'limit_val_plays')):
        raise ValueError('A production final fit requires a selection run without smoke play limits')
    output = Path(args.output).resolve()
    selection_path = Path(selection['directory'])
    if not output.is_relative_to(ROOT) or output == ROOT:
        raise ValueError('Output must be a new directory inside the project')
    if output == selection_path or output.is_relative_to(selection_path):
        raise ValueError('Output must not be inside the selection run')
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    import numpy as np
    import pandas as pd
    import torch
    ref.np, ref.pd, ref.torch = np, pd, torch
    reference, cfg, extraction = ref.load_reference()
    torch.set_num_threads(args.threads)
    reference['fix_seed'](args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    device = torch.device(args.device)
    if device.type not in ('cpu', 'cuda'):
        raise ValueError('Use a CPU or CUDA device')
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('Requested CUDA device is unavailable')
        torch.cuda.set_device(device)
    output.mkdir(parents=True, exist_ok=False)
    try:
        run(args, output, device, reference, cfg, extraction, selection, snapshots, passes)
    except BaseException as error:
        ref.emit(output, 'failed', error_type=type(error).__name__, message=str(error))
        raise


if __name__ == '__main__':
    main()
