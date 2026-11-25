"""Compare leading-method reconstructions under one numerical training recipe."""
import argparse
import copy
from datetime import datetime, timezone
import importlib.metadata
import json
import math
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
from nfl_leading_objectives import leading_objective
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
    if name == 'selective':
        from nfl_selective import SelectiveTrajectoryModel
        return SelectiveTrajectoryModel(hidden_dim=hidden_dim, **controls)
    if name == 'recurrent_delta':
        from nfl_recurrent_delta import RecurrentDeltaModel
        return RecurrentDeltaModel(hidden_dim=hidden_dim, **controls)
    if name == 'rope_recurrent':
        from nfl_rope_recurrent import RoPERecurrentModel
        return RoPERecurrentModel(hidden_dim=hidden_dim, **controls)
    if name == 'dual_auxiliary':
        from nfl_dual_auxiliary import DualAuxiliaryModel
        return DualAuxiliaryModel(hidden_dim=hidden_dim, **controls)
    raise ValueError(f'Unknown model: {name}')


def evaluate(model, loader, dataset, device):
    model.eval()
    for module in model.modules():
        if isinstance(module, torch.nn.RNNBase):
            module.flatten_parameters()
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
    parser.add_argument('--model', choices=['champion', 'target_interaction', 'spatiotemporal',
                                          'coarse_to_fine', 'selective', 'recurrent_delta',
                                          'rope_recurrent', 'dual_auxiliary'], required=True)
    parser.add_argument('--cache', type=Path, default=Path('data/cache/leading_reference'))
    parser.add_argument('--epochs', type=int, default=120)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--hidden-dim', type=int, default=128)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--ema-start', type=int, default=30)
    parser.add_argument('--ema-decay', type=float, default=0.9995)
    parser.add_argument('--loss', choices=['gaussian', 'temporal_huber', 'dual_auxiliary'], default='gaussian')
    parser.add_argument('--huber-delta-yards', type=float, default=0.5)
    parser.add_argument('--time-decay', type=float, default=0.03)
    parser.add_argument('--optimizer', choices=['radam', 'adamw'], default='radam')
    parser.add_argument('--learning-rate', type=float, default=5e-4)
    parser.add_argument('--transformer-learning-rate', type=float)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--clip-norm', type=float, default=200.)
    parser.add_argument('--scheduler', choices=['constant', 'cosine'], default='constant')
    parser.add_argument('--minimum-learning-rate', type=float, default=1e-5)
    parser.add_argument('--controls', type=json.loads, default={})
    parser.add_argument('--limit-train-plays', type=int)
    parser.add_argument('--limit-val-plays', type=int)
    parser.add_argument('--progress-seconds', type=float, default=30)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads) <= 0 or args.workers < 0:
        raise ValueError('Invalid training dimensions')
    positive = (args.learning_rate, args.clip_norm, args.huber_delta_yards,
                args.minimum_learning_rate)
    if any(not math.isfinite(value) or value <= 0 for value in positive):
        raise ValueError('Learning rates, Huber delta and gradient cap must be positive and finite')
    if not 0 <= args.ema_decay < 1 or args.ema_start < 0:
        raise ValueError('Invalid EMA conditions')
    if any(not math.isfinite(value) or value < 0 for value in (args.weight_decay, args.time_decay)):
        raise ValueError('Weight/time decay must be nonnegative and finite')
    if args.loss == 'dual_auxiliary' and args.model != 'dual_auxiliary':
        raise ValueError('Dense auxiliary loss requires the matching multi-head model')
    if args.model == 'dual_auxiliary' and args.loss == 'gaussian':
        raise ValueError('Dual-path model has placeholder variance fields; use its physical Huber objectives')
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
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    parameters = list(model.parameters())
    parameter_groups = None
    if args.transformer_learning_rate is not None:
        if (not math.isfinite(args.transformer_learning_rate) or
                args.transformer_learning_rate <= 0):
            raise ValueError('Transformer learning rate must be positive and finite')
        attention_ids = {id(parameter) for module in model.modules()
                         if isinstance(module, (torch.nn.MultiheadAttention,
                                                torch.nn.TransformerEncoderLayer))
                         for parameter in module.parameters()}
        if not attention_ids:
            raise ValueError('Transformer rate requested for a model without attention parameters')
        parameter_groups = [
            {'params': [parameter for parameter in parameters if id(parameter) not in attention_ids],
             'lr': args.learning_rate, 'name': 'remaining'},
            {'params': [parameter for parameter in parameters if id(parameter) in attention_ids],
             'lr': args.transformer_learning_rate, 'name': 'attention'},
        ]
        parameter_groups = [group for group in parameter_groups if group['params']]
    optimizer_parameters = parameters if parameter_groups is None else parameter_groups
    optimizer_class = torch.optim.RAdam if args.optimizer == 'radam' else torch.optim.AdamW
    optimizer_options = {'decoupled_weight_decay': True} if args.optimizer == 'radam' else {}
    optimizer = optimizer_class(optimizer_parameters, lr=args.learning_rate,
                                weight_decay=args.weight_decay, **optimizer_options)
    if args.scheduler == 'cosine' and args.minimum_learning_rate > min(group['lr'] for group in optimizer.param_groups):
        raise ValueError('Minimum cosine rate exceeds an initial parameter-group rate')
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.minimum_learning_rate)
        if args.scheduler == 'cosine' else None)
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
                  'loss': {'gaussian': '0.2 masked coordinate-mean Gaussian NLL + 0.8 masked auxiliary-coordinate-mean Gaussian NLL',
                           'temporal_huber': 'Position Huber in physical yards, once-weighted time numerator, unweighted valid-coordinate count',
                           'dual_auxiliary': 'Physical position Huber plus masked input-pair/endpoint/dense correspondence terms, weights 1/1/0.1/0.1'}[args.loss],
                  'augmentation': 'Source numerics; index/pass-seeded frame shift, rotation, reflection, translation',
                  'optimizer': {'name': args.optimizer, 'learning_rate': args.learning_rate,
                                'transformer_learning_rate': args.transformer_learning_rate,
                                'weight_decay': args.weight_decay, 'clip_norm': args.clip_norm,
                                'scheduler': args.scheduler, 'minimum_learning_rate': args.minimum_learning_rate,
                                'parameter_groups': [{'name': group.get('name', 'all'), 'lr': group['lr'],
                                                      'parameter_count': sum(item.numel() for item in group['params'])}
                                                     for group in optimizer.param_groups]},
                  'selection': f'Best pooled raw-coordinate temporal validation RMSE; EMA decay {args.ema_decay} after {args.ema_start} passes',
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
            ema = ReferenceEma(model, args.ema_decay)
        model.train()
        loss_sum, batches, skipped = 0., 0, 0
        component_sums = {}
        pass_started = last_report = time.monotonic()
        scaler = torch.amp.GradScaler('cuda', init_scale=1024., enabled=device.type == 'cuda')
        for batch in train_loader:
            data = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            inputs = {key: value for key, value in data.items()
                      if key not in ('target', 'auxiliary_target', 'target_mask', 'index')}
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
                prediction = model(inputs)
            components = leading_objective(prediction, data, kind=args.loss,
                                           delta_yards=args.huber_delta_yards,
                                           time_decay=args.time_decay)
            loss = components['loss']
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss pass={epoch} batch={batches}')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_norm)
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
            for name, value in components.items():
                if name != 'loss':
                    component_sums[name] = component_sums.get(name, 0.) + float(value.detach())
            if time.monotonic() - last_report >= args.progress_seconds:
                print(json.dumps({'event': 'training_progress', 'pass': epoch, 'batch': batches,
                                  'total_batches': len(train_loader), 'loss': loss_sum / batches,
                                  'skipped_optimizer_steps': skipped}), flush=True)
                last_report = time.monotonic()
        score, frame = evaluate(model if ema is None else ema.module, val_loader, val_data, device)
        learning_rates = [group['lr'] for group in optimizer.param_groups]
        if scheduler is not None:
            scheduler.step()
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
                  'skipped_optimizer_steps': skipped, 'learning_rates': learning_rates,
                  'train_components': {name: value / batches for name, value in component_sums.items()},
                  'peak_gpu_memory_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None,
                  'evaluated_model': 'live' if ema is None else 'ema'}
        with (output / 'epochs.jsonl').open('a') as stream:
            stream.write(json.dumps(record) + '\n')
        atomic_json(output / 'status.json', {'state': 'running', **record})
        print(json.dumps(record), flush=True)
    result = {'best_rmse_yards': best, 'best_pass': best_pass, 'elapsed_seconds': time.monotonic() - started,
              'peak_gpu_memory_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None,
              'checkpoint_sha256': sha256(output / 'best.pt'),
              'prediction_sha256': sha256(output / 'validation_predictions.parquet'), 'conditions': conditions}
    atomic_json(output / 'result.json', result)
    atomic_json(output / 'status.json', {'state': 'complete', **record})


if __name__ == '__main__':
    main()
