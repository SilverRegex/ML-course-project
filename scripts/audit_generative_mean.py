"""CPU audit of fixed, precomputed keyed samples; never run or select a model.

All four sample counts are nested prefixes of the saved sample axis. Labels
enter scoring only after prediction-only mean/variance/convergence arithmetic.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[1]
KEYS = ['game_id', 'play_id', 'nfl_id', 'frame_id']
SAMPLE_COUNTS = (1, 8, 32, 128)
SPACE = 'original_absolute'


def normalize_keys(values, label):
    """Return positive int64 keys in input order; never round float identifiers."""
    values = np.asarray(values)
    if values.ndim != 2 or values.shape[1] != 4 or not len(values):
        raise ValueError(f'{label}: keys must be nonempty [rows,4]')
    result = np.empty(values.shape, dtype=np.int64)
    for row, column in np.ndindex(values.shape):
        value = values[row, column]
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (str, np.str_, int, np.integer)):
            raise ValueError(f'{label}: keys must be decimal strings or integers, never floats/bools')
        text = str(value)
        if not text.isascii() or not text.isdecimal():
            raise ValueError(f'{label}: invalid positive decimal key')
        integer = int(text)
        if not 0 < integer <= np.iinfo(np.int64).max:
            raise ValueError(f'{label}: key outside positive int64')
        result[row, column] = integer
    if len(np.unique(result, axis=0)) != len(result):
        raise ValueError(f'{label}: duplicate keys after numeric normalization')
    return result


def key_order(keys):
    return np.lexsort(tuple(keys[:, column] for column in range(3, -1, -1)))


def key_digest(keys):
    """Hash sorted canonical key rows as little-endian signed int64 bytes."""
    canonical = normalize_keys(keys, 'key digest')
    return hashlib.sha256(canonical[key_order(canonical)].astype('<i8').tobytes()).hexdigest()


def align_artifact(truth_keys, keys, values, valid_mask=None):
    """Mask padding, then require the entire raw-truth universe; never inner join.

    values is [K,rows,2] for samples or [rows,2] for a deterministic mean.
    False padding keys/coordinates may be poisoned and are never inspected.
    """
    truth_keys = normalize_keys(truth_keys, 'raw truth')
    keys, values = np.asarray(keys), np.asarray(values)
    if keys.ndim != 2 or keys.shape[1] != 4:
        raise ValueError('Artifact keys must be [rows,4]')
    if values.ndim not in (2, 3) or values.shape[-2:] != (len(keys), 2):
        raise ValueError('Coordinates must be [rows,2] or [samples,rows,2]')
    if values.dtype.kind != 'f':
        raise ValueError('Physical coordinates must be floating point')
    if valid_mask is None:
        valid_mask = np.ones(len(keys), dtype=bool)
    valid_mask = np.asarray(valid_mask)
    if valid_mask.dtype != np.bool_ or valid_mask.shape != (len(keys),):
        raise ValueError('valid_mask must be boolean [rows], shared by all samples')
    real_keys = normalize_keys(keys[valid_mask], 'sample artifact')
    order = key_order(real_keys)
    if not np.array_equal(real_keys[order], truth_keys[key_order(truth_keys)]):
        raise ValueError('Artifact keys differ from complete raw truth; no subset join allowed')
    coordinates = values[..., valid_mask, :][..., order, :]
    if not np.isfinite(coordinates).all():
        raise ValueError('Nonfinite physical coordinates on valid keys')
    return coordinates


def pooled_mse(coordinates):
    coordinates = np.asarray(coordinates, dtype=np.float64)
    if coordinates.ndim != 2 or coordinates.shape[1] != 2 or not len(coordinates):
        raise ValueError('Pooled coordinate arithmetic requires nonempty [rows,2]')
    with np.errstate(over='ignore', invalid='ignore'):
        result = float(np.square(coordinates).sum() / coordinates.size)
    if not math.isfinite(result):
        raise ValueError('Nonfinite/overflowing pooled squared coordinates')
    return result


def prefix_statistics(samples):
    """Prediction-only online means and IID variance-of-mean estimates.

    No label argument, sorting, rejection, clipping or sample selection exists.
    Estimate each coordinate's Var(sample mean) as unbiased sample variance/K.
    K=1 has no variance estimate. Complete paths may have correlated coordinates.
    """
    samples = np.asarray(samples)
    if samples.ndim != 3 or samples.shape[-1] != 2 or samples.shape[0] < 128 or not samples.shape[1]:
        raise ValueError('Require at least 128 samples shaped [K,rows,2]')
    if samples.dtype.kind != 'f' or not np.isfinite(samples).all():
        raise ValueError('Samples must be finite floating physical coordinates')
    mean = np.zeros(samples.shape[1:], dtype=np.float64)
    second = np.zeros_like(mean)
    result = {}
    with np.errstate(over='ignore', invalid='ignore'):
        for count, sample in enumerate(samples[:128], 1):
            delta = sample.astype(np.float64) - mean
            mean += delta / count
            second += delta * (sample - mean)
            if count in SAMPLE_COUNTS:
                if not np.isfinite(mean).all() or not np.isfinite(second).all():
                    raise ValueError('Overflow in prefix mean/variance arithmetic')
                variance = None if count == 1 else second / ((count - 1) * count)
                if variance is not None and (variance < 0).any():
                    raise ValueError('Negative estimated variance of mean')
                result[count] = {'mean': mean.copy(), 'variance_of_mean': variance}
    return result


def audit_samples(truth_keys, raw_truth, keys, samples, valid_mask=None, deterministic=None):
    """Score every fixed prefix against independent raw float64 coordinates."""
    truth_keys = normalize_keys(truth_keys, 'raw truth')
    raw_truth = np.asarray(raw_truth)
    if raw_truth.dtype != np.float64 or raw_truth.shape != (len(truth_keys), 2) or not np.isfinite(raw_truth).all():
        raise ValueError('Raw truth must be finite float64 [rows,2] in physical yards')
    truth = raw_truth[key_order(truth_keys)]
    aligned = align_artifact(truth_keys, keys, samples, valid_mask)
    prefixes = prefix_statistics(aligned)
    result = {'sample_counts': list(SAMPLE_COUNTS), 'available_samples': len(aligned),
              'unused_suffix_samples': len(aligned) - 128, 'target_rows': len(truth),
              'coordinate_count': 2 * len(truth), 'complete_key_sha256': key_digest(truth_keys),
              'units': 'yards', 'coordinate_space': SPACE, 'prefixes': []}
    previous_mean, previous_rmse = None, None
    for count in SAMPLE_COUNTS:
        current = prefixes[count]
        mean, variance = current['mean'], current['variance_of_mean']
        mse = pooled_mse(mean - truth)
        rmse = math.sqrt(mse)
        variance_mean = None if variance is None else float(variance.mean())
        result['prefixes'].append({
            'num_samples': count, 'pooled_mse_yards2': mse, 'pooled_rmse_yards': rmse,
            'squared_error_sum_yards2': mse * (2 * len(truth)),
            'mean_change_from_previous_rms_yards': None if previous_mean is None else math.sqrt(pooled_mse(mean - previous_mean)),
            'rmse_change_from_previous_yards': None if previous_rmse is None else rmse - previous_rmse,
            'mean_change_to_128_rms_yards': math.sqrt(pooled_mse(mean - prefixes[128]['mean'])),
            'estimated_mean_coordinate_variance_of_mean_yards2': variance_mean,
            'estimated_mean_axis_variance_of_mean_yards2': None if variance is None else variance.mean(0).tolist(),
            'estimated_monte_carlo_rms_yards': None if variance_mean is None else math.sqrt(variance_mean),
        })
        previous_mean, previous_rmse = mean, rmse
    if deterministic is not None:
        baseline = align_artifact(truth_keys, deterministic['keys'], deterministic['mean'], deterministic.get('valid_mask'))
        baseline_rmse = math.sqrt(pooled_mse(baseline - truth))
        result['deterministic_reference'] = {'pooled_rmse_yards': baseline_rmse,
                                           'pooled_mse_yards2': pooled_mse(baseline - truth)}
        for row in result['prefixes']:
            row['rmse_minus_deterministic_reference_yards'] = row['pooled_rmse_yards'] - baseline_rmse
    return result


def workspace_path(path):
    path = Path(path).resolve()
    if not path.is_relative_to(PROJECT):
        raise ValueError('Audit paths must remain inside the project workspace')
    return path


def snapshot(path):
    before = path.stat()
    payload = path.read_bytes()
    after = path.stat()
    if (before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
            after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns):
        raise ValueError(f'Artifact changed during snapshot: {path}')
    return payload, {'sha256': hashlib.sha256(payload).hexdigest(), 'bytes': len(payload)}


def strict_json(payload):
    def invalid(value):
        raise ValueError(f'Nonfinite JSON number: {value}')
    return json.loads(payload, parse_constant=invalid)


def load_manifest(path):
    """Checksum-pinned NPZ tensors (allow_pickle=False) and raw-truth CSV."""
    path = workspace_path(path)
    payload, manifest_hash = snapshot(path)
    manifest = strict_json(payload)
    required = {'schema_version': 1, 'units': 'yards', 'coordinate_space': SPACE,
                'sample_order': 'saved_axis0_prefix', 'sample_dependence': 'conditionally_iid',
                'sample_selection': 'none', 'status': 'complete'}
    for name, value in required.items():
        if type(manifest.get(name)) is not type(value) or manifest.get(name) != value:
            raise ValueError(f'Manifest requires {name}={value!r}')
    for name in ('model_metadata', 'sampling_metadata', 'cost_metadata'):
        if not isinstance(manifest.get(name), dict):
            raise ValueError(f'Manifest requires separate {name} object')
    truth_spec = manifest['raw_truth']
    if truth_spec.get('origin') != 'independent_raw_output_coordinates':
        raise ValueError('Truth must declare independent raw output coordinates')
    if not isinstance(truth_spec.get('universe'), str) or not truth_spec['universe'].strip():
        raise ValueError('Truth must declare the complete evaluation universe')
    if type(truth_spec.get('expected_rows')) is not int or truth_spec['expected_rows'] < 1:
        raise ValueError('Truth requires a positive integer expected_rows')
    provenance = {'manifest': manifest_hash}
    def read(spec, label):
        file = workspace_path(path.parent / spec['path'])
        payload, digest = snapshot(file)
        if digest['sha256'] != spec.get('sha256'):
            raise ValueError(f'{label}: artifact checksum mismatch')
        provenance[label] = {'path': str(file.relative_to(PROJECT)), **digest}
        return payload
    truth_payload = read(truth_spec, 'raw_truth')
    truth = pd.read_csv(io.BytesIO(truth_payload), dtype={key: str for key in KEYS}, float_precision='round_trip')
    if not set(KEYS + ['x', 'y']) <= set(truth):
        raise ValueError('Raw truth is missing key/coordinate columns')
    truth_keys = normalize_keys(truth[KEYS].to_numpy(), 'raw truth')
    if len(truth) != truth_spec['expected_rows'] or key_digest(truth_keys) != truth_spec.get('complete_key_sha256'):
        raise ValueError('Raw-truth row count/complete key digest differs from declared universe')
    def array_artifact(spec, label, field):
        with np.load(io.BytesIO(read(spec, label)), allow_pickle=False) as saved:
            if not {'keys', field} <= set(saved.files):
                raise ValueError(f'{label}: missing keys/{field}')
            result = {'keys': saved['keys'], field: saved[field]}
            if 'valid_mask' in saved:
                result['valid_mask'] = saved['valid_mask']
            if field == 'samples':
                if 'sample_ids' not in saved:
                    raise ValueError('Samples require fixed-order sample_ids')
                ids = saved['sample_ids']
                if ids.ndim != 1 or len(ids) != len(result[field]) or ids.dtype.kind not in 'iuUS':
                    raise ValueError('sample_ids must identify every sample in saved order')
                if len(np.unique(ids.astype(str))) != len(ids):
                    raise ValueError('Duplicate sample_ids')
                result['sample_ids'] = ids.astype(str).tolist()
        return result
    samples = array_artifact(manifest['samples'], 'samples', 'samples')
    reference = None
    if 'deterministic_reference' in manifest:
        spec = manifest['deterministic_reference']
        for name in ('model_metadata', 'cost_metadata', 'matched_conditions'):
            if not isinstance(spec.get(name), dict):
                raise ValueError(f'Deterministic reference requires separate {name} object')
        reference = array_artifact(spec, 'deterministic_reference', 'mean')
    return manifest, truth_keys, truth[['x', 'y']].to_numpy(dtype=np.float64), samples, reference, provenance


def run_audit(manifest_path, output, command=None):
    output = workspace_path(output)
    if output.exists():
        raise ValueError('Audit output must be a new directory; preserve prior evidence')
    started = time.perf_counter()
    manifest, truth_keys, truth, samples, reference, provenance = load_manifest(manifest_path)
    result = audit_samples(truth_keys, truth, samples['keys'], samples['samples'], samples.get('valid_mask'), reference)
    result.update({'status': 'complete', 'scientific_scope': 'Fixed-prefix artifact diagnostics only; no model training or improvement claim',
                   'command': command, 'completed_at_utc': datetime.now(timezone.utc).isoformat(),
                   'audit_cpu_elapsed_seconds': time.perf_counter() - started,
                   'model_metadata': manifest['model_metadata'], 'sampling_metadata': manifest['sampling_metadata'],
                   'cost_metadata': manifest['cost_metadata'], 'raw_truth_universe': manifest['raw_truth']['universe'],
                   'sample_ids_first_128': samples['sample_ids'][:128], 'provenance': provenance,
                   'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   'variance_estimator_assumption': 'Conditionally IID paths; not observation noise, calibration or game uncertainty',
                   'reference_128_is_exact_conditional_mean': False})
    if reference is not None:
        result['deterministic_reference']['metadata'] = {
            name: manifest['deterministic_reference'][name]
            for name in ('model_metadata', 'cost_metadata', 'matched_conditions')}
    serialized = json.dumps(result, indent=2, allow_nan=False) + '\n'
    output.mkdir(parents=True, exist_ok=False)
    (output / 'result.json').write_text(serialized)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    result = run_audit(args.manifest, args.output, command=list(sys.argv if argv is None else argv))
    print(json.dumps({'status': result['status'], 'target_rows': result['target_rows'],
                      'sample_counts': result['sample_counts'], 'output': str(args.output)}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
