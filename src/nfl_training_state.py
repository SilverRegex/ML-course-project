"""Atomic, complete end-of-pass training states for deterministic continuation.

Prediction checkpoints are separate from resumable states. Pickle payloads are
loaded only from verified local files with weights_only=True. Source/data/run
identities are checked before any model, optimizer or RNG state is mutated.
"""

import hashlib
import json
from pathlib import Path
import random
import re
import shutil

import numpy as np
import torch


FORMAT_VERSION = 1


def file_hash(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def capture_rng(generator, *, include_cuda=False):
    """Save Python/NumPy/Torch and loader RNGs without consuming a draw."""
    numpy_state = np.random.get_state()
    return {'python': random.getstate(),
            'numpy': {'kind': numpy_state[0], 'keys': torch.from_numpy(numpy_state[1].astype(np.int64)),
                      'position': numpy_state[2], 'has_gauss': numpy_state[3], 'cached_gauss': numpy_state[4]},
            'torch_cpu': torch.get_rng_state(), 'loader': generator.get_state(),
            'torch_cuda': torch.cuda.get_rng_state_all() if include_cuda else []}


def restore_rng(state, generator, *, include_cuda=False):
    if bool(state['torch_cuda']) != bool(include_cuda):
        raise ValueError('Checkpoint and destination CUDA RNG policies differ')
    if include_cuda and len(state['torch_cuda']) != torch.cuda.device_count():
        raise ValueError('Visible CUDA device count differs from checkpoint')
    numpy_state = state['numpy']
    random.setstate(state['python'])
    np.random.set_state((numpy_state['kind'], numpy_state['keys'].cpu().numpy().astype(np.uint32),
                         numpy_state['position'], numpy_state['has_gauss'], numpy_state['cached_gauss']))
    torch.set_rng_state(state['torch_cpu'].cpu())
    generator.set_state(state['loader'].cpu())
    if include_cuda:
        torch.cuda.set_rng_state_all([value.cpu() for value in state['torch_cuda']])


def _selected_directories(directory, selection):
    """Validate reference paths before committing or considering any deletion."""
    retained = set()
    if selection is None:
        return retained
    if not isinstance(selection, dict):
        raise ValueError('Selected artifacts must be a mapping or None')
    selected_root = (directory / 'selected').resolve()
    for record in selection.values():
        if not isinstance(record, dict) or not isinstance(record.get('file'), str):
            raise ValueError('Selected artifact requires a relative file path')
        relative = Path(record['file'])
        if (relative.is_absolute() or '..' in relative.parts or len(relative.parts) < 3
                or relative.parts[0] != 'selected'):
            raise ValueError('Selected artifact path must remain inside a selected directory')
        resolved = (directory / relative).resolve()
        if not resolved.is_relative_to(selected_root):
            raise ValueError('Selected artifact path escapes selected directory')
        retained.add(relative.parts[1])
    return retained


def _prune_selected(directory, retained, completed_pass):
    """After latest commits, remove only older complete unreferenced selections.

    Current/future pass directories, partial files, unknown layouts and symlinks
    are left alone. They may belong to an interrupted or in-flight save.
    """
    selected = directory / 'selected'
    if selected.is_symlink() or not selected.is_dir():
        return
    for path in selected.iterdir():
        match = re.fullmatch(r'pass_([0-9]{6,})', path.name)
        if (match is None or path.name in retained or int(match[1]) >= completed_pass
                or path.is_symlink() or not path.is_dir()):
            continue
        files = list(path.iterdir())
        if ({item.name for item in files} != {'best.pt', 'validation_predictions.parquet'}
                or any(item.is_symlink() or not item.is_file() for item in files)):
            continue
        shutil.rmtree(path)


def save_training_state(directory, *, identity, model, optimizer, scheduler, scaler,
                        ema, generator, completed_pass, best_pass, best_score,
                        elapsed_seconds, include_cuda=False, selection=None):
    """Commit immutable numbered state, then atomically publish its hash pointer.

    A crash during the next save leaves the preceding pointer/state intact.
    Keep the latest state, its referenced selected artifacts, and in-flight or
    future selections. Prune older complete unreferenced selected directories
    only after the atomic latest pointer is published.
    Persist after validation/selection/scheduler step, before the next loader.
    """
    if type(completed_pass) is not int or completed_pass < 1:
        raise ValueError('completed_pass must be a positive integer')
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    retained_selections = _selected_directories(directory, selection)
    pointer = directory / 'latest.json'
    previous = json.loads(pointer.read_text()) if pointer.is_file() else None
    target = directory / f'pass_{completed_pass:06d}.pt'
    if target.exists():
        raise FileExistsError(f'Refuse to overwrite a committed training state: {target}')
    payload = {'format_version': FORMAT_VERSION, 'identity': identity,
               'completed_pass': completed_pass, 'best_pass': best_pass,
               'best_score': best_score, 'elapsed_seconds': elapsed_seconds,
               'selection': selection,
               'model_state': model.state_dict(), 'optimizer_state': optimizer.state_dict(),
               'scheduler_state': None if scheduler is None else scheduler.state_dict(),
               'scaler_state': scaler.state_dict(),
               'ema': None if ema is None else {'state': ema.module.state_dict(),
                                               'decay': ema.decay, 'updates': ema.updates},
               'rng': capture_rng(generator, include_cuda=include_cuda)}
    temporary = target.with_suffix('.pt.partial')
    with temporary.open('xb') as stream:
        torch.save(payload, stream)
    temporary.replace(target)
    manifest = {'format_version': FORMAT_VERSION, 'file': target.name,
                'sha256': file_hash(target), 'completed_pass': completed_pass}
    temporary_pointer = pointer.with_suffix('.json.partial')
    temporary_pointer.write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    temporary_pointer.replace(pointer)
    _prune_selected(directory, retained_selections, completed_pass)
    if previous is not None:
        old = directory / previous['file']
        if old != target and old.parent.resolve() == directory.resolve() and old.is_file():
            old.unlink()
    return manifest


def load_training_state(pointer, expected_identity):
    """Verify commit/hash/run identity before exposing state; no mutations."""
    pointer = Path(pointer).resolve()
    manifest = json.loads(pointer.read_text())
    path = (pointer.parent / manifest['file']).resolve()
    if path.parent != pointer.parent or manifest.get('format_version') != FORMAT_VERSION:
        raise ValueError('Invalid training-state pointer path/version')
    if file_hash(path) != manifest['sha256']:
        raise ValueError('Training-state checksum mismatch')
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if (payload.get('format_version') != FORMAT_VERSION or
            payload.get('identity') != expected_identity or
            payload.get('completed_pass') != manifest['completed_pass']):
        raise ValueError('Training-state data/source/configuration identity mismatch')
    return payload


def restore_training_state(payload, *, model, optimizer, scheduler, scaler, ema_factory,
                           generator, include_cuda=False):
    """Apply a previously identity-verified state and restore RNG last."""
    if (scheduler is None) != (payload['scheduler_state'] is None):
        raise ValueError('Checkpoint and destination scheduler policies differ')
    if bool(payload['rng']['torch_cuda']) != bool(include_cuda):
        raise ValueError('Checkpoint and destination execution backends differ')
    model.load_state_dict(payload['model_state'], strict=True)
    optimizer.load_state_dict(payload['optimizer_state'])
    if scheduler is not None:
        scheduler.load_state_dict(payload['scheduler_state'])
    scaler.load_state_dict(payload['scaler_state'])
    ema = None
    if payload['ema'] is not None:
        ema = ema_factory(model, payload['ema']['decay'])
        ema.module.load_state_dict(payload['ema']['state'], strict=True)
        ema.updates = payload['ema']['updates']
    restore_rng(payload['rng'], generator, include_cuda=include_cuda)
    return ema
