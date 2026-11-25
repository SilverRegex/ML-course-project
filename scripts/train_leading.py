"""Compare leading-method reconstructions under one numerical training recipe."""
import argparse
import copy
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
from torch.utils.data import DataLoader

from nfl_leading_dataset import LeadingPlayDataset, leading_collate, reference_rows
from nfl_losses import trajectory_loss
from nfl_reference_predict import _load_reference
from nfl_sequence import sha256
from train_neural import set_seed, atomic_json
import train_champion_reference as reference_runner
reference_runner.torch = torch
ReferenceEma = reference_runner.ReferenceEma


def make_model(name, hidden_dim=128, **controls):
    if name == 'champion':
        from nfl_champion import ChampionModel
        return ChampionModel()
    if name == 'target_interaction':
        from nfl_target_interaction import TargetInteractionModel
        return TargetInteractionModel(hidden_dim=hidden_dim, **controls)
    if name == 'spatiotemporal':
        from nfl_spatiotemporal import SpatioTemporalModel
        return SpatioTemporalModel(hidden_dim=hidden_dim, **controls)
    if name == 'coarse_to_fine':
        from nfl_coarse_to_fine import CoarseToFineModel
        return CoarseToFineModel(hidden_dim=hidden_dim, **controls)
    raise ValueError(f'Unknown model: {name}')


def evaluate(model, loader, dataset, device):
    model.eval()
    predictions = []
    with torch.inference_mode():
        for batch in loader:
            inputs = {key: value.to(device) for key, value in batch.items()
                      if key not in ('target', 'auxiliary_target', 'target_mask', 'index')}
            mean = model(inputs)['mean'].float().cpu().numpy()
            if mean.shape != (len(batch['index']), 22, 48, 2) or not np.isfinite(mean).all():
                raise ValueError('Invalid validation output shape or coordinates')
            predictions.extend(mean)
    frame = reference_rows(dataset, predictions)
    selected_plays = set(dataset.frame.game_play_id)
    expected_rows = sum(item['o_data'].shape[0] * item['o_data'].shape[1]
                        for play, item in dataset.data.items() if play in selected_plays)
    if len(frame) != expected_rows:
        raise ValueError('Validation does not cover every future key')
    score = float(np.sqrt(np.square(frame[['pred_x', 'pred_y']].to_numpy(dtype=np.float64)
                                   - frame[['x', 'y']].to_numpy(dtype=np.float64)).mean()))
    return score, frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', choices=['champion', 'target_interaction', 'spatiotemporal', 'coarse_to_fine'], required=True)
    parser.add_argument('--cache', type=Path, default=Path('data/cache/leading_reference'))
    parser.add_argument('--epochs', type=int, default=120)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--hidden-dim', type=int, default=128)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--ema-start', type=int, default=30)
    parser.add_argument('--controls', type=json.loads, default={})
    parser.add_argument('--limit-train-plays', type=int)
    parser.add_argument('--limit-val-plays', type=int)
    parser.add_argument('--progress-seconds', type=float, default=30)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads) <= 0 or args.workers < 0:
        raise ValueError('Invalid training dimensions')
    output = args.output.resolve()
    if not output.is_relative_to(ROOT):
        raise ValueError('Run must remain inside workspace')
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    set_seed(args.seed)
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    cache_path = args.cache / 'data.pkl'
    manifest = json.loads((args.cache / 'manifest.json').read_text())
    if sha256(cache_path) != manifest['cache_sha256']:
        raise ValueError('Shared cache checksum mismatch')
    with cache_path.open('rb') as stream:
        cache = pickle.load(stream)  # Locally built and checksum-verified only.
    source = ROOT / 'research/public_solutions/code/chack3/nfl2026-1st-place-train/source.py'
    reference, config = _load_reference(source)
    if json.loads(json.dumps(dict(config))) != cache['source_configuration']:
        raise ValueError('Cache and source configuration disagree')
    train, validation = cache['training'], cache['validation']
    if args.limit_train_plays:
        train = train.head(args.limit_train_plays)
    if args.limit_val_plays:
        validation = validation.head(args.limit_val_plays)
    train_data = LeadingPlayDataset(reference, config, train, cache['data'], train=True, seed=args.seed)
    val_data = LeadingPlayDataset(reference, config, validation, cache['data'])
    generator = torch.Generator().manual_seed(args.seed)
    options = {'batch_size': args.batch_size, 'num_workers': args.workers,
               'collate_fn': leading_collate, 'pin_memory': device.type == 'cuda'}
    train_loader = DataLoader(train_data, shuffle=True, drop_last=True, generator=generator, **options)
    val_loader = DataLoader(val_data, shuffle=False, drop_last=False, **options)
    if not len(train_loader) or not len(val_loader):
        raise ValueError('Empty train/validation loader')
    model = make_model(args.model, hidden_dim=args.hidden_dim, **args.controls).to(device)
    optimizer = torch.optim.RAdam(model.parameters(), lr=5e-4, weight_decay=1e-4, decoupled_weight_decay=True)
    conditions = {'arguments': {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
                  'started_at_utc': datetime.now(timezone.utc).isoformat(),
                  'git_commit': subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
                  'git_status': subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain'], text=True).splitlines(),
                  'cache_sha256': manifest['cache_sha256'], 'cache_manifest': manifest,
                  'source_sha256': {str(path.relative_to(ROOT)): sha256(path)
                                    for path in [Path(__file__), *sorted((ROOT / 'src').glob('*.py'))]},
                  'training_plays': len(train), 'validation_plays': len(validation),
                  'training_target_rows': len(train_data.source.valid_df),
                  'validation_target_rows': len(val_data.source.valid_df),
                  'parameter_count': sum(parameter.numel() for parameter in model.parameters()),
                  'gpu_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU',
                  'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
                  'dependencies': {name: importlib.metadata.version(name) for name in ['torch', 'numpy', 'pandas']},
                  'precision': 'FP16 CUDA autocast, FP32 validation; TF32 disabled; deterministic math attention',
                  'loss': '0.2 masked coordinate-mean Gaussian NLL + 0.8 masked auxiliary-coordinate-mean Gaussian NLL',
                  'augmentation': 'Source numerics; index/pass-seeded frame shift, rotation, reflection, translation',
                  'optimizer': 'RAdam constant 0.0005; decoupled weight decay 0.0001; gradient norm cap 200',
                  'selection': 'Best pooled raw-coordinate temporal validation RMSE; EMA after 30 passes unless smoke override',
                  'smoke_only': bool(args.limit_train_plays or args.limit_val_plays)}
    atomic_json(output / 'conditions.json', conditions)
    atomic_json(output / 'split.json', {'training': train.to_dict('records'), 'validation': validation.to_dict('records')})
    for name in conditions['source_sha256']:
        target = output / 'source' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / name).read_bytes())
    print(json.dumps({key: conditions[key] for key in ['training_plays', 'validation_plays', 'parameter_count', 'gpu_name']}), flush=True)
    best, best_pass, ema = float('inf'), 0, None
    started = time.monotonic()
    for epoch in range(1, args.epochs + 1):
        train_data.epoch = epoch
        if epoch == args.ema_start + 1:
            ema = ReferenceEma(model, 0.9995)
        model.train()
        loss_sum, batches, skipped = 0., 0, 0
        pass_started = last_report = time.monotonic()
        scaler = torch.amp.GradScaler('cuda', init_scale=1024., enabled=device.type == 'cuda')
        for batch in train_loader:
            data = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            inputs = {key: value for key, value in data.items()
                      if key not in ('target', 'auxiliary_target', 'target_mask', 'index')}
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
                prediction = model(inputs)
            # 0.2 * (primary + 4*auxiliary) gives the source's 0.2/0.8 ratio.
            loss = 0.2 * trajectory_loss(prediction, data, auxiliary_weight=4.0)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss pass={epoch} batch={batches}')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 200.)
            if device.type == 'cpu' and not torch.isfinite(norm):
                raise FloatingPointError('Nonfinite CPU gradients')
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            skipped += int(scaler.get_scale() < previous_scale)
            if ema is not None:
                ema.update(model)
            batches += 1
            loss_sum += float(loss.detach())
            if time.monotonic() - last_report >= args.progress_seconds:
                print(json.dumps({'event': 'training_progress', 'pass': epoch, 'batch': batches,
                                  'total_batches': len(train_loader), 'loss': loss_sum / batches,
                                  'skipped_optimizer_steps': skipped}), flush=True)
                last_report = time.monotonic()
        score, frame = evaluate(model if ema is None else ema.module, val_loader, val_data, device)
        if score < best:
            best, best_pass = score, epoch
            selected = model if ema is None else ema.module
            torch.save({'state_dict': selected.state_dict(), 'conditions': conditions,
                        'model': args.model, 'controls': args.controls, 'hidden_dim': args.hidden_dim,
                        'epoch': epoch, 'rmse_yards': score, 'model_kind': 'live' if ema is None else 'ema'}, output / 'best.pt')
            frame.to_parquet(output / 'validation_predictions.parquet', index=False)
        elapsed = time.monotonic() - started
        record = {'pass': epoch, 'total_passes': args.epochs, 'validation_rmse_yards': score,
                  'best_rmse_yards': best, 'best_pass': best_pass, 'train_loss': loss_sum / batches,
                  'pass_seconds': time.monotonic() - pass_started, 'elapsed_seconds': elapsed,
                  'estimated_remaining_seconds': elapsed / epoch * (args.epochs - epoch),
                  'skipped_optimizer_steps': skipped, 'evaluated_model': 'live' if ema is None else 'ema'}
        with (output / 'epochs.jsonl').open('a') as stream:
            stream.write(json.dumps(record) + '\n')
        atomic_json(output / 'status.json', {'state': 'running', **record})
        print(json.dumps(record), flush=True)
    result = {'best_rmse_yards': best, 'best_pass': best_pass, 'elapsed_seconds': time.monotonic() - started,
              'checkpoint_sha256': sha256(output / 'best.pt'),
              'prediction_sha256': sha256(output / 'validation_predictions.parquet'), 'conditions': conditions}
    atomic_json(output / 'result.json', result)
    atomic_json(output / 'status.json', {'state': 'complete', **record})


if __name__ == '__main__':
    main()
