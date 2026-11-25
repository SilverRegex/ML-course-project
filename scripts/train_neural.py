"""Train one reproducible full-data neural experiment in its own directory."""
import argparse
import copy
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import pickle
import random
import subprocess
import sys
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from nfl_sequence import PlayDataset, sha256, validation_rows
from nfl_losses import trajectory_loss


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # The fused attention kernel has no deterministic backward on all versions.
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix('.partial')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def evaluate(model, loader, device):
    model.eval()
    predictions = []
    squared_error, coordinates = 0.0, 0
    with torch.inference_mode():
        for batch in loader:
            data = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            result = model(data)['mean'].float()
            valid = data['target_mask'].unsqueeze(-1).expand_as(result)
            errors = (result - data['target']).double()[valid]
            if not torch.isfinite(errors).all():
                raise FloatingPointError('Non-finite validation prediction')
            squared_error += float(errors.square().sum()) * 16.0
            coordinates += int(valid.sum())
            predictions.extend(result.cpu().numpy())
    return (squared_error / coordinates) ** 0.5, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--model', choices=['champion', 'gru', 'gru_individual'], default='champion')
    parser.add_argument('--loss', choices=['gnll', 'huber', 'mse'], default='gnll')
    parser.add_argument('--no-frame-shift', action='store_true')
    parser.add_argument('--no-rotation', action='store_true')
    parser.add_argument('--auxiliary-weight', type=float, default=0.8)
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--threads', type=int, default=6)
    parser.add_argument('--train-through-week', type=int, default=16)
    parser.add_argument('--validation-weeks', nargs='+', type=int, default=[17, 18])
    parser.add_argument('--limit-train-plays', type=int)
    parser.add_argument('--limit-val-plays', type=int)
    parser.add_argument('--cache', default='data/cache/sequences.pkl')
    parser.add_argument('--learning-rate', type=float, default=5e-4)
    parser.add_argument('--ema-decay', type=float, default=0.9995)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    if args.train_through_week >= min(args.validation_weeks):
        raise ValueError('Training weeks must precede every validation week')
    torch.set_num_threads(args.threads)
    set_seed(args.seed)
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('Requested CUDA device is unavailable')
    with open(args.cache, 'rb') as stream:
        cache = pickle.load(stream)  # Locally generated cache only.
    train = [p for p in cache['plays'] if p['week'] <= args.train_through_week]
    validation = [p for p in cache['plays'] if p['week'] in args.validation_weeks]
    if args.limit_train_plays:
        train = train[:args.limit_train_plays]
    if args.limit_val_plays:
        validation = validation[:args.limit_val_plays]
    if not train or not validation or {p['key'][0] for p in train} & {p['key'][0] for p in validation}:
        raise ValueError('Empty split or overlapping training and validation games')
    train_data = PlayDataset(train, train=True, seed=args.seed,
                             frame_shift=not args.no_frame_shift, rotation=not args.no_rotation)
    validation_data = PlayDataset(validation)
    generator = torch.Generator().manual_seed(args.seed)
    # Index/epoch-seeded augmentation allows reproducibility without dependence
    # on worker scheduling. num_workers=0 also avoids duplicated play-cache RAM.
    loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True,
                        generator=generator, num_workers=0, drop_last=False,
                        pin_memory=device.type == 'cuda')
    val_loader = DataLoader(validation_data, batch_size=args.batch_size, num_workers=0,
                            pin_memory=device.type == 'cuda')
    if args.model == 'champion':
        from nfl_champion import ChampionModel
        model = ChampionModel().to(device)
    else:
        from nfl_gru import GRUInteractionModel
        model = GRUInteractionModel(interaction=args.model == 'gru').to(device)
    ema = copy.deepcopy(model).eval()
    for parameter in ema.parameters():
        parameter.requires_grad_(False)
    optimizer = torch.optim.RAdam(model.parameters(), lr=args.learning_rate, weight_decay=1e-4,
                                  decoupled_weight_decay=True)
    conditions = {'arguments': vars(args), 'started_at_utc': datetime.now(timezone.utc).isoformat(),
                  'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                  'git_status': subprocess.check_output(['git', 'status', '--porcelain'], text=True).splitlines(),
                  'python': sys.version, 'torch_cuda': torch.version.cuda,
                  'gpu_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU',
                  'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
                  'dependencies': {name: importlib.metadata.version(name) for name in ['torch','numpy','pandas','pyarrow']},
                  'deterministic_algorithms': True, 'precision': 'float32; TF32 disabled',
                  'optimizer': 'RAdam; decoupled weight decay; constant learning rate', 'ema_start_epoch': 6,
                  'parameter_count': sum(p.numel() for p in model.parameters()),
                  'training_plays': len(train), 'training_target_rows': sum(p['future'].shape[0]*p['future'].shape[1] for p in train),
                  'validation_plays': len(validation), 'validation_target_rows': sum(p['future'].shape[0]*p['future'].shape[1] for p in validation),
                  'cache_metadata': cache['metadata'], 'cache_sha256': sha256(args.cache),
                  'source_sha256': {str(p):sha256(p) for p in [Path(__file__), *sorted(Path('src').glob('*.py'))]}}
    atomic_json(output / 'conditions.json', conditions)
    split_keys = {'training': [p['key'] for p in train], 'validation': [p['key'] for p in validation]}
    atomic_json(output / 'split.json', split_keys)
    # Retain exactly the executed sources, even before the next Git checkpoint.
    for source_name in conditions['source_sha256']:
        source = Path(source_name)
        target = output / 'source' / (Path('scripts') / source.name if source.is_absolute() else source)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
    print(json.dumps({k: conditions[k] for k in ['training_plays','training_target_rows','validation_plays','validation_target_rows','gpu_name','parameter_count']}), flush=True)
    best, best_epoch, started, ema_updates = float('inf'), 0, time.monotonic(), 0
    with (output / 'epochs.jsonl').open('w', buffering=1) as metrics:
        for epoch in range(1, args.epochs + 1):
            train_data.epoch = epoch
            model.train()
            loss_sum, batches = 0.0, 0
            epoch_started = time.monotonic()
            last_progress = epoch_started
            for batch in loader:
                data = {key:value.to(device, non_blocking=True) for key,value in batch.items()}
                optimizer.zero_grad(set_to_none=True)
                result = model(data)
                loss = trajectory_loss(result, data, kind=args.loss, auxiliary_weight=args.auxiliary_weight)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'Non-finite loss at epoch {epoch}, batch {batches}')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 200.0, error_if_nonfinite=True)
                optimizer.step()
                with torch.no_grad():
                    if epoch < 6:
                        ema.load_state_dict(model.state_dict())
                    else:
                        for average, current in zip(ema.parameters(), model.parameters(), strict=True):
                            average.lerp_(current, 1 - args.ema_decay)
                        for average, current in zip(ema.buffers(), model.buffers(), strict=True):
                            if average.is_floating_point():
                                average.lerp_(current, 1 - args.ema_decay)
                            else:
                                average.copy_(current)
                        ema_updates += 1
                loss_sum += float(loss.detach())
                batches += 1
                if time.monotonic() - last_progress >= 30:
                    print(json.dumps({'event':'training_progress','epoch':epoch,
                                      'batch':batches,'batches':len(loader),
                                      'epoch_elapsed_seconds':time.monotonic()-epoch_started}), flush=True)
                    last_progress = time.monotonic()
            # Evaluate the SAME EMA policy for every configuration and epoch.
            score, predictions = evaluate(ema, val_loader, device)
            if score < best:
                best, best_epoch = score, epoch
                torch.save({'state_dict':ema.state_dict(), 'arguments':vars(args),
                            'epoch':epoch,'rmse_yards':score,'conditions':conditions}, output / 'best.pt')
                frame = validation_rows(validation, predictions)
                recomputed = float(np.sqrt(np.square(frame[['pred_x','pred_y']].to_numpy(dtype=np.float64) - frame[['x','y']].to_numpy(dtype=np.float64)).mean()))
                if not np.isclose(recomputed, score, atol=2e-6, rtol=0):
                    raise ValueError(f'Metric reconstruction mismatch {score} vs {recomputed}')
                frame.to_parquet(output / 'validation_predictions.parquet', index=False)
            elapsed = time.monotonic() - started
            record = {'epoch':epoch,'train_loss':loss_sum/batches,'validation_rmse_yards':score,
                      'best_rmse_yards':best,'best_epoch':best_epoch,
                      'epoch_seconds':time.monotonic()-epoch_started,'elapsed_seconds':elapsed,
                      'estimated_remaining_seconds':elapsed/epoch*(args.epochs-epoch),
                      'ema_updates':ema_updates}
            metrics.write(json.dumps(record, allow_nan=False) + '\n')
            print(json.dumps(record, allow_nan=False), flush=True)
            atomic_json(output / 'status.json', {'state':'running', **record})
    atomic_json(output / 'result.json', {'best_rmse_yards':best,'best_epoch':best_epoch,
                'epochs':args.epochs,'elapsed_seconds':time.monotonic()-started,
                'validation_prediction_sha256':sha256(output / 'validation_predictions.parquet'),
                'model_sha256':sha256(output / 'best.pt'), 'conditions':conditions})
    atomic_json(output / 'status.json', {'state':'complete',**record})


if __name__ == '__main__':
    main()
