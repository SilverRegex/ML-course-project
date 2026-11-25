"""Analytic CPU artifact audit checks; no model or empirical score evidence."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import pandas as pd
import pytest

import audit_generative_mean as audit


@pytest.fixture
def workspace_tmp():
    # Other suites use tests/.tmp as pytest basetemp and may remove it wholesale.
    root = Path(__file__).resolve().parents[1] / 'tests/.tmp_generative_mean'
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as directory:
        yield Path(directory)


@pytest.fixture
def fixture():
    keys = np.array([[101, 10, 7, 1], [101, 10, 7, 2], [202, 20, 9, 1]], dtype=np.int64)
    truth = np.array([[30.123456789, 12.912345678], [32.0, 13.0], [65.0, 22.0]], dtype=np.float64)
    offset = np.array([[0., 0.], [2., 0.], [0., 6.]])
    alternating = np.tile(np.array([1., -1.]), 64)
    samples = truth[None] + offset[None] + alternating[:, None, None] * np.array([2., 4.])
    return keys, truth, samples


def write_manifest(root, fixture):
    keys, truth, samples = fixture
    frame = pd.DataFrame(keys, columns=audit.KEYS)
    frame[['x', 'y']] = truth
    frame.to_csv(root / 'truth.csv', index=False)
    np.savez(root / 'samples.npz', keys=keys, samples=samples,
             sample_ids=np.array([f'draw_{i}' for i in range(len(samples))]))
    np.savez(root / 'reference.npz', keys=keys[::-1], mean=truth[::-1])
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {'schema_version': 1, 'units': 'yards', 'coordinate_space': 'original_absolute',
                'sample_order': 'saved_axis0_prefix', 'sample_dependence': 'conditionally_iid',
                'sample_selection': 'none', 'status': 'complete',
                'model_metadata': {'family': 'synthetic_fixture', 'seed': 0},
                'sampling_metadata': {'steps': 8, 'generator_seed': 17},
                'cost_metadata': {'measurement_status': 'not_measured'},
                'raw_truth': {'path': 'truth.csv', 'sha256': digest(root / 'truth.csv'),
                              'origin': 'independent_raw_output_coordinates',
                              'universe': 'complete analytic fixture, three keyed rows',
                              'expected_rows': 3, 'complete_key_sha256': audit.key_digest(keys)},
                'samples': {'path': 'samples.npz', 'sha256': digest(root / 'samples.npz')},
                'deterministic_reference': {'path': 'reference.npz', 'sha256': digest(root / 'reference.npz'),
                                            'model_metadata': {'family': 'exact_analytic_mean'},
                                            'cost_metadata': {'measurement_status': 'not_measured'},
                                            'matched_conditions': {'status': 'synthetic_arithmetic_only'}}}
    path = root / 'manifest.json'
    path.write_text(json.dumps(manifest))
    return path, manifest


def test_pooled_denominator_nested_prefixes_and_analytic_variance(fixture):
    keys, truth, samples = fixture
    result = audit.audit_samples(keys, truth, keys, samples)
    assert result['coordinate_count'] == 6 and result['target_rows'] == 3
    assert result['sample_counts'] == [1, 8, 32, 128]
    # Even prefixes cancel +/- noise. Residual sum is 2^2 + 6^2 = 40.
    for row in result['prefixes'][1:]:
        count = row['num_samples']
        assert row['pooled_rmse_yards'] == pytest.approx(np.sqrt(40 / 6))
        assert row['squared_error_sum_yards2'] == pytest.approx(40.)
        # Unbiased sample variance per axis is K/(K-1) * [4,16].
        np.testing.assert_allclose(row['estimated_mean_axis_variance_of_mean_yards2'], [4 / (count - 1), 16 / (count - 1)])
        assert row['estimated_mean_coordinate_variance_of_mean_yards2'] == pytest.approx(10 / (count - 1))
        assert row['mean_change_to_128_rms_yards'] == pytest.approx(0, abs=1e-14)
    assert result['prefixes'][0]['estimated_monte_carlo_rms_yards'] is None
    assert result['prefixes'][0]['mean_change_from_previous_rms_yards'] is None
    assert result['prefixes'][1]['mean_change_from_previous_rms_yards'] == pytest.approx(np.sqrt(10))
    assert result['prefixes'][0]['pooled_rmse_yards'] != pytest.approx(np.mean(np.sqrt(np.square(samples[0] - truth).mean(1))))
    game_average = (np.sqrt(4 / 4) + np.sqrt(36 / 2)) / 2
    assert result['prefixes'][1]['pooled_rmse_yards'] != pytest.approx(game_average)


def test_analytic_ramp_means_and_unbiased_variance_have_no_prefix_reordering(fixture):
    keys, truth, _ = fixture
    samples = truth[None] + np.arange(128, dtype=np.float64)[:, None, None]
    result = audit.audit_samples(keys, truth, keys, samples)
    for row in result['prefixes']:
        count = row['num_samples']
        assert row['pooled_rmse_yards'] == pytest.approx((count - 1) / 2)
        assert row['mean_change_to_128_rms_yards'] == pytest.approx((128 - count) / 2)
        if count > 1:
            # Uniform integer prefix 0..K-1: sample variance K*(K+1)/12.
            assert row['estimated_mean_coordinate_variance_of_mean_yards2'] == pytest.approx((count + 1) / 12)


def test_key_permutation_numeric_strings_and_poisoned_padding(fixture):
    keys, truth, samples = fixture
    perm = [2, 0, 1]
    padded_keys = np.concatenate([keys[perm].astype(str), np.full((2, 4), 'poison')])
    padded_samples = np.concatenate([samples[:, perm], np.full((128, 2, 2), np.nan)], axis=1)
    padded_samples[:, -1] = np.inf
    expected = audit.audit_samples(keys, truth, keys, samples)
    actual = audit.audit_samples(keys[::-1], truth[::-1], padded_keys, padded_samples,
                                np.array([True, True, True, False, False]))
    assert actual == expected
    assert np.isnan(padded_samples[:, -2]).all()  # No caller mutation.


def test_fixed_sample_order_and_no_best_of_truth_selection(fixture):
    keys, truth, samples = fixture
    samples = np.repeat(truth[None], 128, axis=0)
    samples[1:] += 100.
    expected = audit.audit_samples(keys, truth, keys, samples)
    assert expected['prefixes'][0]['pooled_rmse_yards'] == 0
    assert expected['prefixes'][1]['pooled_rmse_yards'] == pytest.approx(87.5)
    assert expected['prefixes'][-1]['pooled_rmse_yards'] == pytest.approx(12700 / 128)
    reversed_result = audit.audit_samples(keys, truth, keys, samples[::-1])
    assert reversed_result['prefixes'][0]['pooled_rmse_yards'] == pytest.approx(100.)
    shifted_truth = audit.audit_samples(keys, truth + 37., keys, samples)
    for original, shifted in zip(expected['prefixes'], shifted_truth['prefixes']):
        for field in ('mean_change_to_128_rms_yards', 'mean_change_from_previous_rms_yards',
                      'estimated_mean_coordinate_variance_of_mean_yards2'):
            assert original[field] == shifted[field]


def test_suffix_samples_never_change_fixed_prefixes_and_baseline_alignment(fixture):
    keys, truth, samples = fixture
    longer = np.concatenate([samples, np.full((20, 3, 2), 700.)])
    result = audit.audit_samples(keys, truth, keys, longer,
                                deterministic={'keys': keys[::-1], 'mean': truth[::-1]})
    assert result['unused_suffix_samples'] == 20
    assert result['deterministic_reference']['pooled_rmse_yards'] == 0
    assert result['prefixes'][1]['rmse_minus_deterministic_reference_yards'] == pytest.approx(np.sqrt(40 / 6))
    raw_result = audit.audit_samples(keys, truth, keys, samples)
    assert [row['pooled_rmse_yards'] for row in raw_result['prefixes']] == [row['pooled_rmse_yards'] for row in result['prefixes']]


@pytest.mark.parametrize('problem', ['missing', 'extra', 'duplicate', 'fractional', 'bool', 'overflow',
                                     'zero', 'negative', 'mask_dtype', 'mask_shape', 'valid_nan', 'sample_mask',
                                     'short_samples', 'coordinate_shape', 'integer_coords', 'float_keys'])
def test_bad_alignment_masks_and_samples_fail(fixture, problem):
    keys, truth, samples = fixture
    mask = None
    if problem == 'missing':
        keys, samples = keys[:-1], samples[:, :-1]
    elif problem == 'extra':
        keys = np.vstack([keys, [999, 9, 9, 9]])
        samples = np.concatenate([samples, samples[:, :1]], axis=1)
    elif problem == 'duplicate':
        keys = keys.copy()
        keys[0] = keys[1]
    elif problem in ('fractional', 'bool', 'overflow', 'zero', 'negative'):
        keys = keys.astype(object)
        keys[0, 0] = {'fractional': '101.5', 'bool': True, 'overflow': str(2**64), 'zero': 0, 'negative': -1}[problem]
    elif problem == 'mask_dtype':
        mask = np.ones(3)
    elif problem == 'mask_shape':
        mask = np.ones(2, dtype=bool)
    elif problem == 'sample_mask':
        mask = np.ones((128, 3), dtype=bool)
    elif problem == 'valid_nan':
        samples = samples.copy()
        samples[64, 0, 0] = np.nan
    elif problem == 'short_samples':
        samples = samples[:127]
    elif problem == 'coordinate_shape':
        samples = samples[..., :1]
    elif problem == 'integer_coords':
        samples = samples.astype(int)
    else:
        keys = keys.astype(float)
    with pytest.raises(ValueError):
        audit.audit_samples(fixture[0], truth, keys, samples, mask)


@pytest.mark.parametrize('problem', ['float32', 'nan', 'shape', 'duplicate'])
def test_complete_raw_truth_is_mandatory(fixture, problem):
    keys, truth, samples = fixture
    if problem == 'float32':
        truth = truth.astype(np.float32)
    elif problem == 'nan':
        truth = truth.copy()
        truth[0, 0] = np.nan
    elif problem == 'shape':
        truth = truth[:-1]
    else:
        keys = keys.copy()
        keys[0] = keys[1]
    with pytest.raises(ValueError):
        audit.audit_samples(keys, truth, fixture[0], samples)


def test_overflow_fails_explicitly(fixture):
    keys, truth, samples = fixture
    samples = np.full_like(samples, 1e308)
    with pytest.raises(ValueError, match='Overflow|overflow'):
        audit.audit_samples(keys, truth, keys, samples)


def test_manifest_roundtrip_raw_truth_precision_cost_separation_and_no_overwrite(workspace_tmp, fixture):
    path, manifest = write_manifest(workspace_tmp, fixture)
    before = {name: (workspace_tmp / name).read_bytes() for name in ('truth.csv', 'samples.npz', 'reference.npz', 'manifest.json')}
    result = audit.run_audit(path, workspace_tmp / 'audit', command=['synthetic acceptance'])
    assert result['status'] == 'complete'
    assert result['model_metadata'] == manifest['model_metadata']
    assert result['cost_metadata'] == {'measurement_status': 'not_measured'}
    assert result['sampling_metadata'] == manifest['sampling_metadata']
    assert result['deterministic_reference']['pooled_rmse_yards'] == 0
    assert result['deterministic_reference']['metadata'] == {
        name: manifest['deterministic_reference'][name]
        for name in ('model_metadata', 'cost_metadata', 'matched_conditions')}
    assert result['sample_ids_first_128'][0:2] == ['draw_0', 'draw_1']
    assert result['prefixes'][1]['pooled_rmse_yards'] == pytest.approx(np.sqrt(40 / 6))
    assert json.loads((workspace_tmp / 'audit/result.json').read_text()) == result
    assert result['reference_128_is_exact_conditional_mean'] is False
    assert before == {name: (workspace_tmp / name).read_bytes() for name in before}
    with pytest.raises(ValueError, match='new directory'):
        audit.run_audit(path, workspace_tmp / 'audit')


def test_manifest_without_optional_reference_is_complete(workspace_tmp, fixture):
    path, manifest = write_manifest(workspace_tmp, fixture)
    del manifest['deterministic_reference']
    path.write_text(json.dumps(manifest))
    result = audit.run_audit(path, workspace_tmp / 'audit')
    assert 'deterministic_reference' not in result
    assert set(result['provenance']) == {'manifest', 'samples', 'raw_truth'}


@pytest.mark.parametrize('field,bad', [('units', 'normalized'), ('coordinate_space', 'canonical_displacement'),
                                    ('sample_order', 'truth_ranked'), ('sample_selection', 'best_of_truth'),
                                    ('sample_dependence', 'antithetic'), ('schema_version', True), ('status', 'running'),
                                    ('cost_metadata', None), ('model_metadata', None)])
def test_manifest_rejects_wrong_units_selection_dependence_and_metadata(workspace_tmp, fixture, field, bad):
    path, manifest = write_manifest(workspace_tmp, fixture)
    manifest[field] = bad
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='Manifest requires'):
        audit.run_audit(path, workspace_tmp / 'invalid')
    assert not (workspace_tmp / 'invalid').exists()


@pytest.mark.parametrize('problem', ['hash', 'truth_origin', 'row_count', 'key_digest', 'universe', 'duplicate_sample_ids', 'missing_sample_ids'])
def test_manifest_provenance_and_sample_order_integrity(workspace_tmp, fixture, problem):
    path, manifest = write_manifest(workspace_tmp, fixture)
    if problem == 'hash':
        manifest['samples']['sha256'] = '0' * 64
    elif problem == 'truth_origin':
        manifest['raw_truth']['origin'] = 'training_tensor'
    elif problem == 'row_count':
        manifest['raw_truth']['expected_rows'] = 2
    elif problem == 'key_digest':
        manifest['raw_truth']['complete_key_sha256'] = '0' * 64
    elif problem == 'universe':
        manifest['raw_truth']['universe'] = ''
    else:
        keys, truth, samples = fixture
        arrays = dict(keys=keys, samples=samples)
        if problem == 'duplicate_sample_ids':
            arrays['sample_ids'] = np.ones(128, dtype=int)
        np.savez(workspace_tmp / 'samples.npz', **arrays)
        manifest['samples']['sha256'] = hashlib.sha256((workspace_tmp / 'samples.npz').read_bytes()).hexdigest()
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        audit.run_audit(path, workspace_tmp / 'invalid')
    assert not (workspace_tmp / 'invalid').exists()


def test_deterministic_reference_cannot_hide_incomplete_keys_or_missing_conditions(workspace_tmp, fixture):
    path, manifest = write_manifest(workspace_tmp, fixture)
    del manifest['deterministic_reference']['matched_conditions']
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='matched_conditions'):
        audit.run_audit(path, workspace_tmp / 'invalid')
    keys, truth, _ = fixture
    with pytest.raises(ValueError, match='complete raw truth'):
        audit.audit_samples(keys, truth, keys, fixture[2],
                            deterministic={'keys': keys[:-1], 'mean': truth[:-1]})


def test_cli_cpu_only_on_precomputed_artifacts(workspace_tmp, fixture):
    path, _ = write_manifest(workspace_tmp, fixture)
    project = Path(__file__).resolve().parents[1]
    command = [str(project / '.venv-neural/bin/python'), '-B', str(project / 'scripts/audit_generative_mean.py'),
               '--manifest', str(path), '--output', str(workspace_tmp / 'cli_result')]
    completed = subprocess.run(command, cwd=project,
                               env=dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1'),
                               capture_output=True, text=True, timeout=30)
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout)['sample_counts'] == [1, 8, 32, 128]
    assert json.loads((workspace_tmp / 'cli_result/result.json').read_text())['command'] == command[2:]
