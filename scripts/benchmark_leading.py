"""Benchmark restored leading-model checkpoints on fixed validation histories.

Only completed runs are accepted. --allow-smoke permits diagnostic measurements
of smoke checkpoints, never final performance evidence. Batch-one FP32 forward
latency excludes preparation, transfer, loading, warmup and output checks.
No model receives labels, future masks or training inputs; no GPU is selected
automatically. Run --help without importing torch or the model factory.
"""

import argparse
import ast
import builtins
from datetime import datetime, timezone
import gc
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import pickle
import sys
import time
from types import ModuleType

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MODELS = ('champion', 'target_interaction', 'spatiotemporal', 'coarse_to_fine',
          'selective', 'recurrent_delta', 'rope_recurrent', 'dual_auxiliary')
MODEL_SOURCES = {'champion': 'src/nfl_champion.py',
                 'target_interaction': 'src/nfl_target_interaction.py',
                 'spatiotemporal': 'src/nfl_spatiotemporal.py',
                 'coarse_to_fine': 'src/nfl_coarse_to_fine.py',
                 'selective': 'src/nfl_selective.py',
                 'recurrent_delta': 'src/nfl_recurrent_delta.py',
                 'rope_recurrent': 'src/nfl_rope_recurrent.py',
                 'dual_auxiliary': 'src/nfl_dual_auxiliary.py'}
MODEL_DEPENDENCIES = {'selective': ('src/nfl_champion.py', 'src/nfl_target_interaction.py')}
SNAPSHOT_SOURCES = ('scripts/train_leading.py', 'src/nfl_leading_dataset.py')
MODEL_INPUTS = ('dynamic', 'static', 'player_mask', 'history_mask', 'positions',
                'velocities', 'orientation', 'ball', 'target_mean', 'target_std', 'raw_motion')
OUTPUT_NAMES = ('mean', 'raw_variance', 'auxiliary_mean', 'auxiliary_raw_variance')
DUAL_OUTPUT_SHAPES = {'input_pair': (1, 22, 20, 20, 2), 'endpoint': (1, 22, 20, 2),
                      'correspondence': (1, 22, 20, 48, 2)}
THREADS = 4
RTOL, ATOL = 1e-5, 1e-6


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def read_json(path):
    value = json.loads(Path(path).read_text())
    if not isinstance(value, dict):
        raise ValueError(f'{path}: expected a JSON object')
    return value


def positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f'{name} must be a positive integer')
    return value


def timing_summary(seconds):
    """Pool every measured batch-one call; never pool warmup or startup time.

    Rows are plays, columns are repeats. Each play has equal repeat count.
    Median/p90 refer to individual calls; totals refer to the measured pool
    and to one complete repeat over the selected plays respectively.
    """
    values = np.asarray(seconds, dtype=np.float64)
    if values.ndim != 2 or min(values.shape) < 1:
        raise ValueError('Timing samples must be a nonempty [plays,repeats] matrix')
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('Timing samples must be finite and nonnegative')
    milliseconds = values * 1000.0
    total_per_repeat = values.sum(axis=0)
    return {
        'plays': values.shape[0], 'repeats': values.shape[1], 'measured_calls': values.size,
        'latency_median_ms': float(np.median(milliseconds)),
        'latency_p90_ms': float(np.quantile(milliseconds, 0.9, method='linear')),
        'latency_pooled_mean_ms': float(milliseconds.mean()),
        'total_measured_seconds': float(values.sum()),
        'mean_total_per_repeat_seconds': float(total_per_repeat.mean()),
        'total_per_repeat_seconds': total_per_repeat.tolist(),
    }


def validate_run(directory, allow_smoke=False):
    """Pure metadata/hash validation: never accept a moving best checkpoint."""
    directory = Path(directory).resolve()
    paths = {name: directory / name for name in
             ('result.json', 'conditions.json', 'status.json', 'split.json', 'best.pt')}
    if not paths['result.json'].is_file():
        raise ValueError(f'{directory}: completed result.json required; active runs cannot be profiled')
    for path in paths.values():
        if not path.is_file():
            raise ValueError(f'Missing completed-run artifact: {path}')
    result = read_json(paths['result.json'])
    conditions = read_json(paths['conditions.json'])
    status = read_json(paths['status.json'])
    split = read_json(paths['split.json'])
    if result.get('conditions') != conditions:
        raise ValueError(f'{directory}: result and conditions disagree')
    arguments = conditions.get('arguments', {})
    if not isinstance(arguments, dict) or arguments.get('model') not in MODELS:
        raise ValueError(f'{directory}: unsupported leading model')
    epochs = positive_integer(arguments.get('epochs'), 'epochs')
    best_pass = positive_integer(result.get('best_pass'), 'best_pass')
    if status.get('state') != 'complete' or status.get('pass') != epochs or best_pass > epochs:
        raise ValueError(f'{directory}: final complete status/pass required')
    score = result.get('best_rmse_yards')
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score) or score < 0:
        raise ValueError(f'{directory}: finite completed best score required')
    smoke = bool(conditions.get('smoke_only') or arguments.get('limit_train_plays')
                 or arguments.get('limit_val_plays'))
    if smoke and not allow_smoke:
        raise ValueError(f'{directory}: smoke checkpoint requires --allow-smoke; diagnostic only')
    controls = arguments.get('controls', {})
    if not isinstance(controls, dict):
        raise ValueError(f'{directory}: controls must be a mapping')
    positive_integer(arguments.get('hidden_dim'), 'hidden_dim')
    if not isinstance(split.get('validation'), list) or not split['validation']:
        raise ValueError(f'{directory}: nonempty validation split required')
    hashes = {name: digest(path) for name, path in paths.items()}
    if hashes['best.pt'] != result.get('checkpoint_sha256'):
        raise ValueError(f'{directory}: checkpoint checksum mismatch')
    return {'name': directory.name, 'directory': str(directory), 'result': result,
            'conditions': conditions, 'arguments': arguments, 'split': split,
            'smoke_only': smoke, 'artifact_sha256': hashes}


def validate_checkpoint(checkpoint, run):
    """Verify restored model identity/pass/config before allocating the model."""
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get('state_dict'), dict):
        raise ValueError('Checkpoint must contain a state_dict mapping')
    if checkpoint.get('conditions') != run['conditions']:
        raise ValueError('Checkpoint conditions differ from completed run')
    for name in ('model', 'hidden_dim', 'controls'):
        if checkpoint.get(name) != run['arguments'].get(name):
            raise ValueError(f'Checkpoint {name} differs from completed run')
    if checkpoint.get('epoch') != run['result']['best_pass']:
        raise ValueError('Checkpoint epoch differs from selected best_pass')
    if checkpoint.get('rmse_yards') != run['result']['best_rmse_yards']:
        raise ValueError('Checkpoint score differs from selected result')
    if checkpoint.get('model_kind') not in ('live', 'ema'):
        raise ValueError('Checkpoint model_kind must be live or ema')


def discover_runs(root):
    """Accept a launcher root, runs directory, or one run without scanning metadata."""
    root = Path(root)
    root = root / 'runs' if (root / 'runs').is_dir() else root
    markers = ('conditions.json', 'best.pt', 'result.json')
    if any((root / name).is_file() for name in markers):
        return [root]
    directories = sorted(path for path in root.iterdir()
                         if path.is_dir() and path.name not in ('jobs', 'source')
                         and any((path / name).is_file() for name in markers))
    if not directories:
        raise ValueError('No leading run directories under --root')
    return directories


def select_validation(frame, plays):
    """Numeric game/play sorting is independent of cache row order or score."""
    import pandas as pd

    positive_integer(plays, 'plays')
    keys = ['game_id', 'play_id', 'game_play_id', 'week']
    if frame.empty or not set(keys) <= set(frame.columns) or frame[keys].isna().any().any():
        raise ValueError('Validation needs complete play identities and week metadata')
    if frame['game_play_id'].duplicated().any() or frame.duplicated(['game_id', 'play_id']).any():
        raise ValueError('Duplicate validation play identities')
    if not frame['week'].isin([17, 18]).all():
        raise ValueError('Benchmark must use the cached weeks 17..18 validation split')
    ordered = frame.copy()
    for name in ('game_id', 'play_id'):
        values = pd.to_numeric(ordered[name], errors='raise')
        if not np.isfinite(values).all() or (values <= 0).any() or (values != np.floor(values)).any():
            raise ValueError('Validation game/play IDs must be positive integers')
        ordered[f'_{name}'] = values.astype(np.int64)
    ordered = ordered.sort_values(['_game_id', '_play_id']).drop(columns=['_game_id', '_play_id'])
    if plays > len(ordered):
        raise ValueError(f'Requested {plays} plays but validation has only {len(ordered)}')
    return ordered.head(plays).reset_index(drop=True)


def stationary_data(frame, data):
    """Replace future coordinates with last-position dummies before dataset use.

    Only the future array's shape supplies request count/horizon metadata.
    No original o_df coordinates, o_data values, or raw future truth are copied.
    Source TrainDataset may compute discarded dummy targets during preparation.
    """
    import pandas as pd

    result = {}
    for play in frame['game_play_id']:
        item = data[play]
        history = item['i_data']
        players, horizon, coordinates = item['o_data'].shape
        if coordinates != 2 or not 1 <= horizon <= 48 or not 1 <= players <= len(history):
            raise ValueError(f'Unsupported request shape for {play}')
        dummy = np.repeat(history[:players, -1:, :2], horizon, axis=1)
        result[play] = {name: item[name] for name in
                        ('i_data', 'i_info_df', 'ball_land_xy', 'passer_xy', 'receiver_xy')}
        result[play].update(o_data=dummy, o_df=pd.DataFrame(dummy.reshape(-1, 2), columns=['x', 'y']))
    return result


def inference_inputs(batch):
    """Allowlist removes supervision; raw_motion is optional for older adapters."""
    return {name: batch[name] for name in MODEL_INPUTS if name != 'raw_motion' or name in batch}


def verified_source_path(run, name, snapshot_allowed=False):
    """Resolve a recorded checksum without substituting an unrecorded source."""
    recorded = run['conditions']['source_sha256'].get(name)
    current = (ROOT / name).resolve()
    if not recorded or not current.is_relative_to(ROOT):
        raise ValueError(f'Missing or invalid recorded source: {name}')
    if current.is_file() and digest(current) == recorded:
        return current
    if snapshot_allowed:
        source_root = (Path(run['directory']) / 'source').resolve()
        archived = (source_root / name).resolve()
        if archived.is_relative_to(source_root) and archived.is_file() and digest(archived) == recorded:
            return archived
    raise ValueError(f'Restored source differs from training: {name}')


def verify_sources(run):
    hashes = run['conditions'].get('source_sha256', {})
    if not isinstance(hashes, dict) or not hashes:
        raise ValueError('Completed run is missing source hashes')
    selected_source = MODEL_SOURCES[run['arguments']['model']]
    dependencies = set(MODEL_DEPENDENCIES.get(run['arguments']['model'], ()))
    required = {'scripts/train_leading.py', 'src/nfl_leading_dataset.py',
                'src/nfl_reference_predict.py', selected_source} | dependencies
    if not required <= set(hashes):
        raise ValueError('Completed run is missing factory/dataset/model source hashes')
    unrelated_models = set(MODEL_SOURCES.values()) - {selected_source} - dependencies
    resolved = {}
    for name in hashes:
        # The trainer archives every model, including those unused by this
        # checkpoint. Changes to another model do not affect its restoration.
        if name in unrelated_models:
            continue
        snapshot_allowed = name in SNAPSHOT_SOURCES or name == selected_source or name in dependencies
        resolved[name] = verified_source_path(run, name, snapshot_allowed)
    return resolved


def load_recorded_factory(run):
    """Compile make_model and isolate its checksum-pinned model imports.

    Archived models and their local model dependencies use a private module
    cache. Global sys.modules and active trainers remain untouched. Ordinary
    torch/stdlib imports retain normal Python behavior.
    """
    path = verified_source_path(run, 'scripts/train_leading.py', snapshot_allowed=True)
    tree = ast.parse(path.read_bytes(), filename=str(path))
    definitions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'make_model']
    if len(definitions) != 1 or definitions[0].decorator_list:
        raise ValueError('Verified trainer must contain one undecorated make_model definition')
    selected = MODEL_SOURCES[run['arguments']['model']]
    source_names = {selected, *MODEL_DEPENDENCIES.get(run['arguments']['model'], ())}
    module_sources = {Path(name).stem: name for name in source_names}
    modules = {}

    def recorded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level == 0 and name in module_sources:
            if name not in modules:
                model_path = verified_source_path(run, module_sources[name], snapshot_allowed=True)
                module = ModuleType(name)
                module.__file__ = str(model_path)
                module.__dict__['__builtins__'] = private_builtins
                modules[name] = module
                exec(compile(model_path.read_bytes(), str(model_path), 'exec'), module.__dict__)
            return modules[name]
        return builtins.__import__(name, globals, locals, fromlist, level)

    private_builtins = {**vars(builtins), '__import__': recorded_import}
    namespace = {'__builtins__': private_builtins}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace['make_model']


def load_recorded_adapter(run):
    """Load only the checksum-verified, side-effect-free dataset module."""
    path = verified_source_path(run, 'src/nfl_leading_dataset.py', snapshot_allowed=True)
    spec = importlib.util.spec_from_file_location(f'_benchmark_adapter_{digest(path)}', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare_input_batches(run, reference, configuration, frame, data):
    """Use each run's frozen adapter while keeping identical histories/play order."""
    adapter = load_recorded_adapter(run)
    dataset = adapter.LeadingPlayDataset(reference, configuration, frame, data, train=False, seed=0)
    batches, descriptions = [], []
    for index, row in enumerate(frame.to_dict('records')):
        sample = inference_inputs(dataset[index])
        batch = inference_inputs(adapter.leading_collate([sample]))
        if batch['target_mean'].shape != (2,) or batch['target_std'].shape != (2,):
            raise ValueError('Batch-one target scales must remain unbatched [2]')
        batches.append(batch)
        item = data[row['game_play_id']]
        descriptions.append({**row, 'players': int(sample['player_mask'].sum()),
                             'observed_history_frames': int(sample['history_mask'].sum()),
                             'requested_players': item['o_data'].shape[0],
                             'requested_horizon': item['o_data'].shape[1]})
    return batches, descriptions


def forward_contract(model_name):
    if model_name == 'dual_auxiliary':
        return {'timed': 'Full compatible forward: primary prediction, three dense task predictions, zero compatibility fields',
                'standard_fields': 'mean learned; raw_variance/auxiliary_mean/auxiliary_raw_variance are zero placeholders',
                'extra_outputs': list(DUAL_OUTPUT_SHAPES),
                'inference_only_equivalence': False,
                'limitation': 'Includes dense auxiliary computation; not author/source primary-only serving cost or Gaussian uncertainty'}
    return {'timed': 'Full compatible forward returning all four learned prediction heads',
            'standard_fields': 'Learned means and raw variance logits', 'extra_outputs': [],
            'inference_only_equivalence': False,
            'limitation': 'All compatible heads computed; not claimed to equal author/source optimized inference-only cost'}


def verify_run_unchanged(run):
    for name, recorded in run['artifact_sha256'].items():
        if digest(Path(run['directory']) / name) != recorded:
            raise ValueError(f'Completed run changed during benchmark: {run["name"]}/{name}')


def check_outputs(output, expected=None, model_name=None):
    """Check standard fields and explicit dual task tensors outside timing."""
    import torch

    extra_shapes = DUAL_OUTPUT_SHAPES if model_name == 'dual_auxiliary' else {}
    if not isinstance(output, dict) or set(output) != set(OUTPUT_NAMES) | set(extra_shapes):
        raise ValueError('Model must return the four standard fields and its declared task tensors')
    copied, maximum = {}, 0.0
    for name in (*OUTPUT_NAMES, *extra_shapes):
        value = output[name]
        channels = 4 if name.startswith('auxiliary') else 2
        shape = extra_shapes.get(name, (1, 22, 48, channels))
        if (not isinstance(value, torch.Tensor) or value.shape != shape
                or not value.is_floating_point()):
            raise ValueError(f'Invalid benchmark output: {name}')
        value = value.detach().cpu().clone()
        if not torch.isfinite(value).all():
            raise ValueError(f'Nonfinite benchmark output: {name}')
        if model_name == 'dual_auxiliary' and name in OUTPUT_NAMES[1:] and torch.count_nonzero(value):
            raise ValueError(f'Dual auxiliary {name} must remain a zero compatibility placeholder')
        if expected is not None:
            maximum = max(maximum, float((value - expected[name]).abs().max()))
            if not torch.allclose(value, expected[name], rtol=RTOL, atol=ATOL):
                raise ValueError(f'Nondeterministic repeated evaluation: {name}')
        copied[name] = value
    return copied, maximum


def benchmark_model(model, batches, descriptions, device, repeats, warmup, emit, model_name=None):
    import torch

    sync = (lambda: torch.cuda.synchronize(device)) if device.type == 'cuda' else (lambda: None)
    sync()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
        baseline_memory = torch.cuda.memory_allocated(device)
    else:
        baseline_memory = None
    timings = np.empty((len(batches), repeats), dtype=np.float64)
    rows, max_difference = [], 0.0
    transfer_seconds = 0.0
    last_report = time.monotonic()
    model.eval()
    for module in model.modules():
        if isinstance(module, torch.nn.RNNBase):
            module.flatten_parameters()
    with torch.inference_mode():
        for index, batch in enumerate(batches):
            sync()
            transfer_start = time.perf_counter()
            inputs = {name: value.to(device) for name, value in batch.items()}
            sync()
            transfer_seconds += time.perf_counter() - transfer_start
            expected = None
            for _ in range(warmup):
                output = model(inputs)
                sync()
                copied, difference = check_outputs(output, expected, model_name)
                expected = copied if expected is None else expected
                max_difference = max(max_difference, difference)
                del output, copied
            for repeat in range(repeats):
                sync()
                begin = time.perf_counter_ns()
                output = model(inputs)
                sync()
                timings[index, repeat] = (time.perf_counter_ns() - begin) / 1e9
                copied, difference = check_outputs(output, expected, model_name)
                expected = copied if expected is None else expected
                max_difference = max(max_difference, difference)
                del output, copied
            row = {**descriptions[index], 'latency_mean_ms': float(timings[index].mean() * 1000),
                   'latency_median_ms': float(np.median(timings[index]) * 1000),
                   'latency_p90_ms': float(np.quantile(timings[index], 0.9) * 1000),
                   'repeat_seconds': timings[index].tolist()}
            rows.append(row)
            del inputs, expected
            if time.monotonic() - last_report >= 30:
                emit('inference_progress', completed_plays=index + 1, total_plays=len(batches))
                last_report = time.monotonic()
    sync()
    peak = torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None
    return {**timing_summary(timings), 'peak_cuda_memory_allocated_bytes': peak,
            'baseline_cuda_memory_allocated_bytes': baseline_memory,
            'peak_cuda_increment_bytes': None if peak is None else peak - baseline_memory,
            'input_transfer_seconds': transfer_seconds,
            'repeat_equality': {'rtol': RTOL, 'atol': ATOL, 'max_absolute_difference': max_difference,
                                'checked_calls': len(batches) * (repeats + warmup)}}, rows


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True, help='New evidence directory in this project')
    p.add_argument('--cache', type=Path, default=Path('data/cache/leading_reference'))
    p.add_argument('--device', default='cpu', help='cpu or an explicitly assigned cuda:N device')
    p.add_argument('--plays', type=int, default=143)
    p.add_argument('--repeats', type=int, default=5)
    p.add_argument('--warmup', type=int, default=2, help='Untimed forwards per selected play')
    p.add_argument('--allow-smoke', action='store_true', help='Accept completed smoke runs as diagnostics only')
    return p


def run(args):
    for name in ('plays', 'repeats'):
        positive_integer(getattr(args, name), name)
    if args.warmup < 0:
        raise ValueError('warmup must be nonnegative')
    root, cache_dir, output = args.root.resolve(), args.cache.resolve(), args.output.resolve()
    if not root.is_dir() or not cache_dir.is_dir():
        raise ValueError('Run root and cache must exist')
    if not output.is_relative_to(ROOT) or output == ROOT:
        raise ValueError('Output must remain inside the project workspace')
    if output.is_relative_to(root) or output.is_relative_to(cache_dir):
        raise ValueError('Output must not modify a run root or cache')
    if output.exists():
        raise FileExistsError(f'Output must be new: {output}')
    directories = discover_runs(root)
    runs = [validate_run(directory, args.allow_smoke) for directory in directories]
    if any(run['conditions'].get('normalization') is not None for run in runs):
        raise ValueError('Train-only normalization checkpoints require matching preprocessing; this legacy benchmark cannot evaluate them')
    manifest = read_json(cache_dir / 'manifest.json')
    cache_path = cache_dir / 'data.pkl'
    cache_hash = digest(cache_path)
    if cache_hash != manifest.get('cache_sha256'):
        raise ValueError('Shared cache checksum mismatch')
    source_paths = {}
    for record in runs:
        if record['conditions'].get('cache_sha256') != cache_hash:
            raise ValueError(f'{record["name"]}: benchmark cache differs from training cache')
        source_paths[record['directory']] = verify_sources(record)
    # Imports do not train or alter frozen files. Models are constructed only
    # through the common factory and restored with strict state-dict loading.
    sys.path.insert(0, str(ROOT / 'scripts'))
    sys.path.insert(0, str(ROOT / 'src'))
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    import pandas as pd
    import torch
    from train_neural import set_seed
    from nfl_reference_predict import SOURCE, _load_reference

    torch.set_num_threads(THREADS)
    set_seed(0)
    device = torch.device(args.device)
    if device.type not in ('cpu', 'cuda'):
        raise ValueError('Use cpu or an explicitly assigned cuda:N device')
    if device.type == 'cuda':
        if device.index is None or not torch.cuda.is_available():
            raise ValueError('CUDA benchmark requires an available explicit cuda:N device')
        torch.cuda.set_device(device)
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    with cache_path.open('rb') as stream:
        cache = pickle.load(stream)  # Trusted local cache, checksum-verified above.
    reference, config = _load_reference(SOURCE)
    if (cache.get('source_sha256') != manifest.get('source_sha256')
            or cache['source_configuration'] != json.loads(json.dumps(dict(config)))):
        raise ValueError('Cache/source configuration mismatch')
    frame = select_validation(cache['validation'], args.plays)
    expected_keys = set(cache['validation'][['game_id', 'play_id']].astype(str).itertuples(index=False, name=None))
    for record in runs:
        validation = record['split']['validation']
        recorded_keys = {(str(row['game_id']), str(row['play_id'])) for row in validation}
        if len(recorded_keys) != len(validation):
            raise ValueError('Duplicate run validation keys')
        if not record['smoke_only'] and recorded_keys != expected_keys:
            raise ValueError(f'{record["name"]}: full validation split differs from the benchmark cache')
        if not recorded_keys <= expected_keys:
            raise ValueError(f'{record["name"]}: validation contains plays outside the common cache split')
    data = stationary_data(frame, cache['data'])
    prepared = {}
    for record in runs:
        adapter_hash = record['conditions']['source_sha256']['src/nfl_leading_dataset.py']
        if adapter_hash not in prepared:
            prepared[adapter_hash] = prepare_input_batches(record, reference, config, frame, data)
    descriptions = next(iter(prepared.values()))[1]
    if any(items[1] != descriptions for items in prepared.values()):
        raise ValueError('Frozen adapters disagree on selected play/history/request sizes')
    cache_preparation_seconds = time.perf_counter() - start
    del cache, data
    gc.collect()
    output.mkdir(parents=True, exist_ok=False)

    def emit(event, **values):
        record = {'time_utc': datetime.now(timezone.utc).isoformat(), 'event': event, **values}
        line = json.dumps(record, allow_nan=False)
        print(line, flush=True)
        with (output / 'events.jsonl').open('a') as stream:
            stream.write(line + '\n')

    evidence = {
        'schema_version': 1, 'arguments': {name: str(value) if isinstance(value, Path) else value
                                          for name, value in vars(args).items()},
        'benchmark_source_sha256': digest(Path(__file__)),
        'cache_sha256': cache_hash, 'cache_manifest_sha256': digest(cache_dir / 'manifest.json'),
        'cache_preparation_seconds': cache_preparation_seconds,
        'reference_source_sha256': digest(SOURCE),
        'seed_helper_sha256': digest(ROOT / 'scripts/train_neural.py'),
        'allowed_input_fields': list(MODEL_INPUTS), 'selected_validation_plays': descriptions,
        'device': str(device), 'gpu_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
        'gpu_properties': str(torch.cuda.get_device_properties(device)) if device.type == 'cuda' else None,
        'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'), 'torch_cuda': torch.version.cuda,
        'cpu_threads': torch.get_num_threads(), 'interop_threads': torch.get_num_interop_threads(),
        'python': sys.version,
        'dependencies': {name: importlib.metadata.version(name) for name in ('torch', 'numpy', 'pandas')},
        'protocol': {'batch_size': 1, 'player_slots': 22, 'history_capacity': 20, 'forecast_capacity': 48,
                     'precision': 'FP32 evaluation; autocast/TF32 disabled', 'seed': 0,
                     'deterministic_algorithms': True, 'attention': 'math backend',
                     'timer': 'perf_counter_ns; CUDA synchronized before and after each forward',
                     'warmup_per_play': args.warmup, 'repeats_per_play': args.repeats,
                     'timed': 'Full model(inputs) returning four compatible fields plus declared model-specific tasks',
                     'excluded': 'load/imports, input preparation/transfer, warmup, output copies/checks, coordinate decoding'},
        'diagnostic_only': any(record['smoke_only'] for record in runs), 'models': [],
    }
    all_rows = []
    try:
        for record in runs:
            emit('restoring', run=record['name'])
            begin = time.perf_counter()
            checkpoint = torch.load(Path(record['directory']) / 'best.pt', map_location='cpu', weights_only=True)
            validate_checkpoint(checkpoint, record)
            make_model = load_recorded_factory(record)
            model = make_model(checkpoint['model'], hidden_dim=checkpoint['hidden_dim'], **checkpoint['controls'])
            model.load_state_dict(checkpoint['state_dict'], strict=True)
            model.to(device).eval()
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            load_seconds = time.perf_counter() - begin
            parameter_count = sum(parameter.numel() for parameter in model.parameters())
            if parameter_count != record['conditions'].get('parameter_count'):
                raise ValueError('Restored parameter count differs from training conditions')
            model_kind = checkpoint['model_kind']
            del checkpoint
            adapter_hash = record['conditions']['source_sha256']['src/nfl_leading_dataset.py']
            batches, _ = prepared[adapter_hash]
            requires_raw = (record['arguments']['model'] == 'dual_auxiliary'
                            or record['arguments']['model'] == 'recurrent_delta'
                            and record['arguments'].get('controls', {}).get('feature_source', 'raw') == 'raw')
            if requires_raw and any('raw_motion' not in batch for batch in batches):
                raise ValueError('Frozen adapter lacks raw_motion required by the selected model')
            measured, rows = benchmark_model(
                model, batches, descriptions, device, args.repeats, args.warmup,
                lambda event, **values: emit(event, run=record['name'], **values),
                model_name=record['arguments']['model'],
            )
            model_evidence = {'run': record['name'], 'model': record['arguments']['model'],
                              'controls': record['arguments'].get('controls', {}),
                              'hidden_dim': record['arguments']['hidden_dim'], 'parameter_count': parameter_count,
                              'checkpoint_sha256': record['artifact_sha256']['best.pt'],
                              'run_artifact_sha256': record['artifact_sha256'],
                              'training_source_sha256': record['conditions']['source_sha256'],
                              'verified_source_paths': {name: str(path) for name, path in source_paths[record['directory']].items()},
                              'input_fields': list(batches[0]),
                              'forward_contract': forward_contract(record['arguments']['model']),
                              'selected_pass': record['result']['best_pass'],
                              'model_kind': model_kind, 'load_seconds': load_seconds,
                              'diagnostic_only': record['smoke_only'], **measured}
            evidence['models'].append(model_evidence)
            all_rows.extend({'run': record['name'], **row} for row in rows)
            verify_run_unchanged(record)
            emit('model_complete', run=record['name'], latency_median_ms=measured['latency_median_ms'],
                 plays=len(batches), diagnostic_only=record['smoke_only'])
            del model
            gc.collect()
            if device.type == 'cuda':
                torch.cuda.empty_cache()
        if digest(cache_path) != cache_hash:
            raise ValueError('Cache changed during benchmark')
        for record in runs:
            verify_run_unchanged(record)
            verify_sources(record)
        (output / 'metrics.json').write_text(json.dumps(evidence, indent=2, allow_nan=False) + '\n')
        pd.DataFrame([{name: value for name, value in row.items()
                       if name not in ('run_artifact_sha256', 'training_source_sha256', 'repeat_equality',
                                       'controls', 'total_per_repeat_seconds', 'verified_source_paths',
                                       'input_fields', 'forward_contract')}
                      for row in evidence['models']]).to_csv(output / 'comparison.csv', index=False)
        pd.DataFrame(all_rows).to_csv(output / 'timings.csv', index=False)
        emit('complete', models=len(runs), plays=len(batches), diagnostic_only=evidence['diagnostic_only'])
    except BaseException as error:
        emit('failed', error_type=type(error).__name__, message=str(error))
        raise
    return evidence


if __name__ == '__main__':
    run(parser().parse_args())
