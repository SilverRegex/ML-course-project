"""Synthetic regression checks for strict, CPU-only leading-method analysis."""
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
import pytest
import torch

import analyze_leading as analysis


ORIGINAL_RUNS = ('champion_common_seed0', 'target_interaction_seed0',
                 'spatiotemporal_seed0', 'coarse_to_fine_seed0')


@pytest.fixture(scope='module', autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def truth():
    return pd.DataFrame({
        'game_id': [101, 101, 101, 202, 303, 303],
        'play_id': [10, 10, 11, 20, 30, 30],
        'nfl_id': [7, 7, 8, 9, 10, 10], 'frame_id': [1, 2, 1, 1, 1, 2],
        'week': [17, 17, 17, 18, 18, 18],
        'play_direction': ['right', 'right', 'left', 'left', 'right', 'right'],
        'player_role': ['Defensive Coverage', 'Defensive Coverage', 'Targeted Receiver',
                        'Targeted Receiver', 'Defensive Coverage', 'Defensive Coverage'],
        'x': np.array([30.123456789, 30.3, 61.7, 50.9, 70.1, 70.2]),
        'y': np.array([12.912345678, 12.3, 21.7, 25.9, 30.1, 30.2]),
    })


def prediction_frame(truth, residual=None):
    result = truth.drop(columns='player_role').copy()
    result[['pred_x', 'pred_y']] = truth[['x', 'y']].to_numpy() + (
        np.full((len(truth), 2), 0.25) if residual is None else residual)
    return result


def test_identical_keys_align_numeric_strings_and_sort_without_mutating_inputs(truth):
    predictions = prediction_frame(truth)
    expected = predictions[['pred_x', 'pred_y']].to_numpy().copy()
    for column in analysis.KEYS[:3]:
        predictions[column] = predictions[column].map(lambda value: f'000{value}')
    predictions = predictions.sample(frac=1, random_state=4)
    original = predictions.copy(deep=True)
    aligned, residual, delta = analysis.align_predictions(truth.sample(frac=1, random_state=7), predictions, 'model')
    np.testing.assert_array_equal(aligned, expected)
    np.testing.assert_array_equal(residual, np.full((6, 2), 0.25))
    assert delta == 0
    pd.testing.assert_frame_equal(predictions, original)


@pytest.mark.parametrize('problem', [
    'missing', 'extra', 'duplicate', 'duplicate_after_normalization', 'null_key',
    'fractional_key', 'fractional_string', 'key_overflow', 'nan_prediction',
    'inf_prediction', 'nan_label', 'label_mismatch', 'wrong_week', 'wrong_direction',
])
def test_invalid_prediction_tables_fail_explicitly(truth, problem):
    frame = prediction_frame(truth)
    if problem == 'missing':
        frame = frame.iloc[:-1]
    elif problem == 'extra':
        extra = frame.iloc[:1].copy()
        extra['frame_id'] = 99
        frame = pd.concat([frame, extra], ignore_index=True)
    elif problem in ('duplicate', 'duplicate_after_normalization'):
        extra = frame.iloc[:1].copy()
        if problem == 'duplicate_after_normalization':
            frame['game_id'] = frame['game_id'].astype(str)
            extra['game_id'] = '000101'
        frame = pd.concat([frame, extra], ignore_index=True)
    elif problem == 'null_key':
        frame['nfl_id'] = frame['nfl_id'].astype('Int64')
        frame.loc[0, 'nfl_id'] = pd.NA
    elif problem == 'fractional_key':
        frame['frame_id'] = frame['frame_id'].astype(float)
        frame.loc[0, 'frame_id'] = 1.25
    elif problem == 'fractional_string':
        frame['game_id'] = frame['game_id'].astype(str)
        frame.loc[0, 'game_id'] = '101.5'
    elif problem == 'key_overflow':
        frame['game_id'] = frame['game_id'].astype(str)
        frame.loc[0, 'game_id'] = str(2**64)
    elif problem == 'nan_prediction':
        frame.loc[0, 'pred_x'] = np.nan
    elif problem == 'inf_prediction':
        frame.loc[0, 'pred_y'] = np.inf
    elif problem == 'nan_label':
        frame.loc[0, 'x'] = np.nan
    elif problem == 'label_mismatch':
        frame.loc[0, 'y'] += 1e-5
    elif problem == 'wrong_week':
        frame.loc[0, 'week'] = 1
    else:
        frame.loc[0, 'play_direction'] = 'left'
    with pytest.raises(ValueError):
        analysis.align_predictions(truth, frame, problem)


def test_shared_subsets_and_corrupted_truth_are_also_rejected(truth):
    frame = prediction_frame(truth).iloc[:-1]
    with pytest.raises(ValueError, match='keys differ'):
        analysis.align_predictions(truth, frame, 'both models omitted same row')
    damaged = pd.concat([truth, truth.iloc[:1]], ignore_index=True)
    with pytest.raises(ValueError, match='duplicate'):
        analysis.align_predictions(damaged, prediction_frame(truth), 'duplicate truth')
    damaged = truth.copy()
    damaged.loc[0, 'x'] = np.inf
    with pytest.raises(ValueError, match='nonfinite'):
        analysis.align_predictions(damaged, prediction_frame(truth), 'nonfinite truth')


def test_scoring_uses_raw_float64_labels_even_for_permitted_tiny_storage_roundoff(truth):
    frame = prediction_frame(truth)
    frame[['x', 'y']] += analysis.LABEL_TOLERANCE / 2
    predictions, residual, delta = analysis.align_predictions(truth, frame, 'roundoff')
    np.testing.assert_array_equal(residual, predictions - truth[['x', 'y']].to_numpy())
    assert 0 < delta <= analysis.LABEL_TOLERANCE


def test_pooled_rmse_is_coordinate_weighted_not_mean_row_or_play_rmse(truth):
    errors = np.array([0.0, 0.0, 8.0, 18.0, 0.0, 0.0])
    expected = np.sqrt(26.0 / 12.0)
    assert analysis.pooled_rmse(errors) == expected
    assert not np.isclose(expected, np.mean(np.sqrt(errors / 2)))
    grouped = analysis.grouped_errors(truth, errors, analysis.KEYS[:2])
    assert grouped['target_rows'].tolist() == [2, 1, 1, 2]
    assert not np.isclose(expected, grouped['rmse_yards'].mean())
    assert grouped['squared_error_sum'].sum() == errors.sum()
    assert grouped['coordinate_count'].sum() == 2 * len(truth)
    assert grouped['total_squared_error_share'].sum() == 1.0
    assert np.sqrt(grouped['squared_error_sum'].sum() / grouped['coordinate_count'].sum()) == expected


def test_paired_game_bootstrap_matches_explicit_cluster_resampling_and_sign():
    games = np.array([10, 10, 10, 20, 30, 30])
    first = np.array([2.0, 4.0, 8.0, 2.0, 0.5, 1.0])
    second = first * 2.0
    count = 2000
    result = analysis.paired_game_bootstrap(first, second, games, resamples=count, seed=0)
    # Draw exactly the same complete-game samples and recompute from row errors.
    identities = np.unique(games)
    draws = np.random.default_rng(0).integers(0, len(identities), size=(count, len(identities)))
    expected = []
    for sample in draws:
        rows = np.concatenate([np.flatnonzero(games == identities[index]) for index in sample])
        expected.append(analysis.pooled_rmse(second[rows]) - analysis.pooled_rmse(first[rows]))
    np.testing.assert_allclose([result['ci95_low_yards'], result['ci95_high_yards']],
                               np.quantile(expected, [0.025, 0.975]), rtol=0, atol=1e-15)
    assert result['improvement_yards'] > 0 and result['ci95_low_yards'] > 0
    assert result == analysis.paired_game_bootstrap(first, second, games)
    reverse = analysis.paired_game_bootstrap(second, first, games)
    np.testing.assert_allclose([reverse['ci95_low_yards'], reverse['ci95_high_yards']],
                               [-result['ci95_high_yards'], -result['ci95_low_yards']], rtol=0, atol=1e-15)
    equal = analysis.paired_game_bootstrap(first, first, games)
    assert equal['improvement_yards'] == equal['ci95_low_yards'] == equal['ci95_high_yards'] == 0
    one_game = analysis.paired_game_bootstrap(first, second, np.ones(len(first)))
    assert one_game['ci95_low_yards'] == one_game['ci95_high_yards'] == one_game['improvement_yards']


def test_fixed_equal_blend_uses_predictions_only_and_handles_complementary_residuals(truth):
    labels = truth[['x', 'y']].to_numpy()
    offsets = np.array([[1, -1], [-2, 2], [3, -3], [-4, 4], [5, -5], [-6, 6]], dtype=float)
    first, second = labels + offsets, labels - offsets
    first_before, second_before = first.copy(), second.copy()
    blended = analysis.equal_blend(first, second)
    np.testing.assert_allclose(blended, labels, rtol=0, atol=1e-14)
    result, tables = analysis.compare_arrays(truth, {'first': first, 'second': second})
    pair = result['pairs'][0]
    assert pair['blend_weights'] == [0.5, 0.5]
    assert pair['equal_blend_rmse_yards'] < 1e-14
    assert pair['improvement_over_best_constituent_yards'] > 0
    assert pair['residual_pearson_xy_flattened'] == pytest.approx(-1.0, abs=1e-15)
    np.testing.assert_array_equal(first, first_before)
    np.testing.assert_array_equal(second, second_before)
    changed_truth = truth.copy()
    changed_truth[['x', 'y']] += 100
    changed, _ = analysis.compare_arrays(changed_truth, {'first': first, 'second': second})
    # Labels change scores, never the fixed blend predictions or weights.
    assert changed['pairs'][0]['blend_weights'] == [0.5, 0.5]
    np.testing.assert_array_equal(analysis.equal_blend(first, second), blended)
    assert changed['pairs'][0]['equal_blend_rmse_yards'] == 100.0
    np.testing.assert_allclose(tables['horizon']['horizon_seconds'].unique(), [0.1, 0.2])
    assert set(tables['roles']['player_role']) == set(truth['player_role'])


def test_worst_tail_ranks_contribution_and_defines_zero_error():
    errors = np.zeros(100)
    errors[-1] = 20.0
    plays = pd.DataFrame({'squared_error_sum': [20.0, 0.0]})
    result = analysis.worst_tail(errors, plays)
    assert result[0]['unit'] == 'rows' and result[0]['selected_count'] == 1
    assert all(row['squared_error_share'] == 1 for row in result)
    result = analysis.worst_tail(np.zeros(100), pd.DataFrame({'squared_error_sum': [0.0]}))
    assert all(row['squared_error_share'] == 0 for row in result)
    assert analysis.correlation(np.ones(10), np.arange(10)) is None


def write_json(path, value):
    path.write_text(json.dumps(value, allow_nan=False) + '\n')


def synthetic_split(predictions):
    return {'training': [{'game_id': '1', 'play_id': '1', 'game_play_id': '1_1', 'week': 1}],
            'validation': predictions[['game_id', 'play_id', 'week']].drop_duplicates().to_dict('records')}


def make_run(path, predictions, state='complete', cache_path=None, cache_hash='synthetic-cache',
             model='champion', seed=0, controls=None, loss=None):
    path.mkdir(parents=True)
    conditions = {'arguments': {'epochs': 2, 'model': model, 'seed': seed, 'controls': controls or {},
                                'cache': str(cache_path or path / 'cache'),
                                'limit_train_plays': None, 'limit_val_plays': None},
                  'parameter_count': 123, 'cache_sha256': cache_hash, 'smoke_only': False,
                  'loss': '0.2 primary Gaussian NLL + 0.8 auxiliary Gaussian NLL',
                  'validation_target_rows': len(predictions), 'source_sha256': {'synthetic.py': 'source-hash'}}
    if loss is not None:
        conditions['arguments']['loss'] = loss
        conditions['loss'] = f'Recorded numerical recipe for {loss}'
    residual = predictions[['pred_x', 'pred_y']].to_numpy() - predictions[['x', 'y']].to_numpy()
    score = analysis.pooled_rmse(analysis.squared_errors(residual))
    records = [dict(pass_index=index, score=score) for index in (1, 2)]
    records = [{'pass': row['pass_index'], 'total_passes': 2, 'best_pass': 1, 'best_rmse_yards': score,
                'validation_rmse_yards': score, 'evaluated_model': 'live', 'elapsed_seconds': row['pass_index'] * 2.5}
               for row in records]
    write_json(path / 'conditions.json', conditions)
    write_json(path / 'split.json', synthetic_split(predictions))
    write_json(path / 'status.json', {'state': state, **records[-1]})
    (path / 'epochs.jsonl').write_text(''.join(json.dumps(record) + '\n' for record in records))
    torch.save({'state_dict': {'weight': torch.zeros(1)}, 'conditions': conditions, 'epoch': 1,
                'model_kind': 'live', 'rmse_yards': score}, path / 'best.pt')
    predictions.to_parquet(path / 'validation_predictions.parquet', index=False)
    if state == 'complete':
        write_json(path / 'result.json', {'conditions': conditions, 'best_pass': 1, 'best_rmse_yards': score,
                   'elapsed_seconds': 5.0,
                   'checkpoint_sha256': hashlib.sha256((path / 'best.pt').read_bytes()).hexdigest(),
                   'prediction_sha256': hashlib.sha256((path / 'validation_predictions.parquet').read_bytes()).hexdigest()})
    return conditions


def test_completed_and_running_artifact_policy(tmp_path, truth):
    complete = tmp_path / 'complete'
    make_run(complete, prediction_frame(truth))
    loaded, skipped = analysis.load_run(complete)
    assert skipped is None and loaded['metadata']['analysis_state'] == 'complete'
    assert loaded['metadata']['selected_pass'] == 1
    assert loaded['metadata']['completed_passes'] == 2
    assert loaded['metadata']['epoch_records'][1]['elapsed_seconds'] == 5.0
    running = tmp_path / 'running'
    make_run(running, prediction_frame(truth), state='running')
    loaded, skipped = analysis.load_run(running)
    assert loaded is None and '--allow-running' in skipped['reason']
    loaded, skipped = analysis.load_run(running, allow_running=True)
    assert skipped is None and loaded['metadata']['analysis_state'] == 'interim'
    assert loaded['metadata']['result_snapshot'] is None
    (complete / 'best.pt').unlink()
    loaded, skipped = analysis.load_run(complete)
    assert loaded is None and 'Missing' in skipped['reason']


def test_complete_hash_mismatch_fails_and_running_mixed_best_is_skipped(tmp_path, truth):
    complete = tmp_path / 'complete'
    make_run(complete, prediction_frame(truth))
    result = json.loads((complete / 'result.json').read_text())
    result['checkpoint_sha256'] = 'invalid'
    write_json(complete / 'result.json', result)
    with pytest.raises(ValueError, match='hashes'):
        analysis.load_run(complete)
    running = tmp_path / 'running'
    make_run(running, prediction_frame(truth), state='running')
    checkpoint = torch.load(running / 'best.pt', weights_only=True)
    checkpoint['epoch'] = 2
    torch.save(checkpoint, running / 'best.pt')
    loaded, skipped = analysis.load_run(running, allow_running=True)
    assert loaded is None and 'published best' in skipped['reason']


def test_byte_snapshot_rejects_mid_read_rewrites(tmp_path, monkeypatch):
    first, second = tmp_path / 'first', tmp_path / 'second'
    first.write_bytes(b'first snapshot')
    second.write_bytes(b'old')
    original = Path.read_bytes

    def rewrite_other_file(path):
        result = original(path)
        if path == first:
            second.write_bytes(b'new content with different length')
        return result

    monkeypatch.setattr(Path, 'read_bytes', rewrite_other_file)
    with pytest.raises(analysis.SnapshotUnavailable, match='changed'):
        analysis.snapshot_files(tmp_path, ['first', 'second'])


@pytest.fixture
def synthetic_project(tmp_path, monkeypatch, truth):
    monkeypatch.setattr(analysis, 'PROJECT', tmp_path)
    raw_dir = tmp_path / 'data/raw/train'
    raw_dir.mkdir(parents=True)
    files = []
    for week, rows in truth.groupby('week'):
        path = raw_dir / f'output_2023_w{week:02d}.csv'
        rows[analysis.KEYS + ['x', 'y']].to_csv(path, index=False, float_format='%.17g')
        files.append({'path': str(path.relative_to(tmp_path)), 'sha256': analysis.digest(path.read_bytes())})
    validation, data = [], {}
    for (game, play), rows in truth.groupby(analysis.KEYS[:2]):
        identity = f'{game}_{play}'
        validation.append({'game_id': str(game), 'play_id': str(play), 'game_play_id': identity,
                           'week': int(rows['week'].iloc[0])})
        info = rows[['nfl_id', 'player_role']].drop_duplicates().copy()
        info['nfl_id'] = info['nfl_id'].astype(str)
        info['player_to_predict'] = True
        data[identity] = {'o_df': rows[analysis.KEYS + ['play_direction']].copy(), 'i_info_df': info}
    cache_path = tmp_path / 'data/cache/leading_reference/data.pkl'
    cache_path.parent.mkdir(parents=True)
    cache = {'training': pd.DataFrame(synthetic_split(truth)['training']),
             'validation': pd.DataFrame(validation), 'data': data,
             'source_sha256': 'pinned-source-hash', 'source_version': 13}
    cache_path.write_bytes(pickle.dumps(cache))
    cache_hash = analysis.digest(cache_path.read_bytes())
    write_json(cache_path.parent / 'manifest.json', {'cache_sha256': cache_hash, 'dataset_files': files})
    return tmp_path, cache_path, cache_hash


def test_truth_is_read_independently_from_raw_csv_and_roles_are_keyed(synthetic_project, truth):
    _, cache_path, _ = synthetic_project
    actual, provenance = analysis.load_truth(cache_path)
    pd.testing.assert_frame_equal(actual[truth.columns], truth, check_dtype=False)
    assert actual['x'].dtype == actual['y'].dtype == np.float64
    assert provenance['cache_source_version'] == 13
    assert provenance['role_source'].startswith('Raw input')


def test_cache_subset_cannot_define_smaller_truth_universe(synthetic_project):
    _, cache_path, _ = synthetic_project
    cache = pickle.loads(cache_path.read_bytes())
    cache['validation'] = cache['validation'].iloc[:-1]
    cache_path.write_bytes(pickle.dumps(cache))
    manifest_path = cache_path.parent / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['cache_sha256'] = analysis.digest(cache_path.read_bytes())
    write_json(manifest_path, manifest)
    with pytest.raises(ValueError, match='subset'):
        analysis.load_truth(cache_path)


@pytest.mark.parametrize('problem', ['missing_role', 'cache_hash', 'raw_hash'])
def test_role_coverage_and_cache_raw_provenance_are_required(synthetic_project, problem):
    project, cache_path, _ = synthetic_project
    if problem == 'raw_hash':
        path = project / 'data/raw/train/output_2023_w17.csv'
        path.write_bytes(path.read_bytes() + b'\n')
        message = 'Raw target file differs'
    else:
        cache = pickle.loads(cache_path.read_bytes())
        play = next(iter(cache['data']))
        cache['data'][play]['i_info_df'] = cache['data'][play]['i_info_df'].iloc[0:0]
        cache_path.write_bytes(pickle.dumps(cache))
        message = 'cache checksum'
        if problem == 'missing_role':
            manifest_path = cache_path.parent / 'manifest.json'
            manifest = json.loads(manifest_path.read_text())
            manifest['cache_sha256'] = analysis.digest(cache_path.read_bytes())
            write_json(manifest_path, manifest)
            message = 'Missing target-player input role'
    with pytest.raises(ValueError, match=message):
        analysis.load_truth(cache_path)


def test_end_to_end_synthetic_comparison_preserves_conditions_and_output_hashes(synthetic_project, truth):
    project, cache_path, cache_hash = synthetic_project
    root = project / 'round'
    conditions = {}
    for index, name in enumerate(ORIGINAL_RUNS):
        conditions[name] = make_run(root / 'runs' / name, prediction_frame(truth, np.full((6, 2), 0.1 * (index + 1))),
                                    cache_path=cache_path.parent, cache_hash=cache_hash)
    summary, tables = analysis.analyze(root)
    assert summary['analysis_state'] == 'complete'
    assert len(summary['models']) == 4 and len(summary['pairs']) == 6
    assert len(summary['paired_bootstrap']) == 18
    assert summary['validation_rows'] == 6 and summary['validation_games'] == 3
    for name in ORIGINAL_RUNS:
        assert summary['models'][name]['conditions'] == conditions[name]
    output = project / 'comparison'
    analysis.write_outputs(output, summary, tables)
    saved = json.loads((output / 'comparison.json').read_text())
    assert saved['inference_latency_and_peak_memory']['state'] == 'not_measured'
    for name, expected in saved['output_csv_sha256'].items():
        assert analysis.digest((output / name).read_bytes()) == expected
    assert set(saved['output_csv_sha256']) == {'models.csv', 'pairs.csv', 'bootstrap.csv',
                                               'horizon.csv', 'roles.csv', 'plays.csv', 'games.csv'}


def test_no_completed_artifacts_reports_explicit_skips_without_loading_cache(tmp_path):
    summary, tables = analysis.analyze(tmp_path)
    assert summary['analysis_state'] == 'unavailable' and not summary['models']
    assert len(summary['skipped_runs']) == 1 and not tables
    assert summary['expected_run_count'] == 0
    output = tmp_path / 'output'
    output.mkdir()
    (output / 'plays.csv').write_text('stale-results\n')
    analysis.write_outputs(output, summary, tables)
    assert (output / 'plays.csv').read_text() == 'model\n'
    assert json.loads((output / 'comparison.json').read_text())['analysis_state'] == 'unavailable'


def test_two_roots_discover_selective_controls_and_seeds_preserve_metadata(synthetic_project, truth):
    project, cache_path, cache_hash = synthetic_project
    primary, reference = project / 'selective_round', project / 'prior_round'
    expected = {}
    for name, seed, controls in [('selective_seed0', 0, {}),
                                 ('selective_no_interaction_seed2', 2, {'interaction': False})]:
        expected[name] = make_run(primary / 'runs' / name, prediction_frame(truth),
                                  cache_path=cache_path.parent, cache_hash=cache_hash,
                                  model='selective', seed=seed, controls=controls)
    expected['champion_prior_seed0'] = make_run(reference / 'runs' / 'champion_prior_seed0', prediction_frame(truth),
                                              cache_path=cache_path.parent, cache_hash=cache_hash)
    write_json(primary / 'plan.json', {'jobs': [{'name': name} for name in expected if name.startswith('selective')]})
    write_json(reference / 'plan.json', {'jobs': [{'name': 'champion_prior_seed0'}]})
    summary, _ = analysis.analyze(primary, reference_roots=[reference / 'runs'])
    assert summary['analysis_state'] == 'complete'
    assert summary['expected_run_count'] == summary['included_run_count'] == 3
    assert len(summary['pairs']) == 3 and len(summary['paired_bootstrap']) == 9
    assert summary['training_seeds'] == {name: cfg['arguments']['seed'] for name, cfg in expected.items()}
    for name, cfg in expected.items():
        assert summary['models'][name]['conditions'] == cfg
    assert 'New selective' in summary['models']['selective_seed0']['attribution']
    assert summary['models']['champion_prior_seed0']['source_roots'][0]['role'] == 'reference'
    assert summary['roots'][1]['plan_sha256'] == analysis.digest((reference / 'plan.json').read_bytes())
    assert 'conditions' not in summary['models']['champion_prior_seed0']['result_snapshot']
    assert summary['models']['champion_prior_seed0']['result_conditions'] == 'conditions'


@pytest.mark.parametrize('count', [4, 5])
def test_plan_expected_names_include_unstarted_jobs_without_hardcoded_four(tmp_path, count):
    (tmp_path / 'runs').mkdir()
    names = [f'selective_control_{index}' for index in range(count)]
    write_json(tmp_path / 'plan.json', {'jobs': [{'name': name} for name in names]})
    summary, _ = analysis.analyze(tmp_path / 'runs')
    assert summary['analysis_state'] == 'unavailable'
    assert summary['expected_runs'] == sorted(names)
    assert summary['expected_run_count'] == count
    assert len(summary['skipped_runs']) == count


def test_missing_planned_job_and_unplanned_actual_job_both_are_visible(synthetic_project, truth):
    project, cache_path, cache_hash = synthetic_project
    root = project / 'round'
    make_run(root / 'runs' / 'unplanned_actual', prediction_frame(truth), cache_path=cache_path.parent, cache_hash=cache_hash)
    write_json(root / 'plan.json', {'jobs': [{'name': 'not_started'}]})
    summary, _ = analysis.analyze(root)
    assert summary['analysis_state'] == 'interim'
    assert summary['expected_run_count'] == 2 and summary['included_run_count'] == 1
    assert summary['skipped_runs'][0]['run'] == 'not_started'
    assert summary['roots'][0]['discovered_runs'] == ['unplanned_actual']


def test_duplicate_name_across_distinct_roots_refused(tmp_path, truth):
    first, second = tmp_path / 'first', tmp_path / 'second'
    make_run(first / 'same_name', prediction_frame(truth))
    make_run(second / 'same_name', prediction_frame(truth))
    with pytest.raises(ValueError, match='Duplicate run name'):
        analysis.analyze(first, reference_roots=[second])


def test_same_canonical_run_path_is_loaded_once(synthetic_project, truth):
    project, cache_path, cache_hash = synthetic_project
    root = project / 'round'
    make_run(root / 'runs' / 'one_seed2', prediction_frame(truth), cache_path=cache_path.parent, cache_hash=cache_hash, seed=2)
    alias = project / 'alias'
    alias.symlink_to(root / 'runs', target_is_directory=True)
    summary, _ = analysis.analyze(root, reference_roots=[root / 'runs', alias])
    assert summary['analysis_state'] == 'complete'
    assert summary['expected_run_count'] == summary['included_run_count'] == 1
    assert not summary['pairs']
    assert len(summary['models']['one_seed2']['source_roots']) == 2


def test_allow_running_only_applies_to_primary_not_reference_roots(synthetic_project, truth):
    project, cache_path, cache_hash = synthetic_project
    primary, reference = project / 'new', project / 'prior'
    for root, name in [(primary, 'new_seed2'), (reference, 'old_seed0')]:
        make_run(root / name, prediction_frame(truth), state='running', cache_path=cache_path.parent, cache_hash=cache_hash)
    summary, _ = analysis.analyze(primary, allow_running=True, reference_roots=[reference])
    assert summary['analysis_state'] == 'interim'
    assert set(summary['models']) == {'new_seed2'}
    assert summary['skipped_runs'][0]['run'] == 'old_seed0'


@pytest.mark.parametrize('split_name', ['training', 'validation'])
def test_cross_root_split_mismatch_rejected_even_when_prediction_keys_match(synthetic_project, truth, split_name):
    project, cache_path, cache_hash = synthetic_project
    primary, reference = project / 'new', project / 'prior'
    for root, name in [(primary, 'new_seed2'), (reference, 'champion_seed0')]:
        make_run(root / name, prediction_frame(truth), cache_path=cache_path.parent, cache_hash=cache_hash)
    split_path = reference / 'champion_seed0' / 'split.json'
    split = json.loads(split_path.read_text())
    split[split_name][0]['week'] += 1
    write_json(split_path, split)
    with pytest.raises(ValueError, match='split mismatch'):
        analysis.analyze(primary, reference_roots=[reference])


def test_cross_root_prediction_key_mismatch_is_not_joined_away(synthetic_project, truth):
    project, cache_path, cache_hash = synthetic_project
    primary, reference = project / 'new', project / 'prior'
    make_run(primary / 'new_seed2', prediction_frame(truth), cache_path=cache_path.parent, cache_hash=cache_hash)
    damaged = prediction_frame(truth)
    damaged.loc[0, 'nfl_id'] = 999
    make_run(reference / 'prior_seed0', damaged, cache_path=cache_path.parent, cache_hash=cache_hash)
    with pytest.raises(ValueError, match='keys differ'):
        analysis.analyze(primary, reference_roots=[reference])


@pytest.mark.parametrize('jobs', [[{'name': 'same'}, {'name': 'same'}], [{'name': '../escape'}], [{}]])
def test_invalid_plan_job_names_fail(tmp_path, jobs):
    write_json(tmp_path / 'plan.json', {'jobs': jobs})
    with pytest.raises(ValueError, match='invalid job name'):
        analysis.discover_runs(tmp_path)


@pytest.mark.parametrize('model,loss,seed', [
    ('recurrent_delta', 'temporal_huber', 0),
    ('rope_recurrent', 'huber_delta', 2),
    ('dual_auxiliary', 'dual_source_objective', 1),
])
def test_first_five_candidate_labels_preserved_with_previous_root(synthetic_project, truth, model, loss, seed):
    project, cache_path, cache_hash = synthetic_project
    root, reference = project / 'new', project / 'prior'
    name = f'{model}_{loss}_seed{seed}'
    conditions = make_run(root / 'runs' / name, prediction_frame(truth), cache_path=cache_path.parent,
                          cache_hash=cache_hash, model=model, loss=loss, seed=seed)
    make_run(reference / 'runs' / 'champion_seed0', prediction_frame(truth),
             cache_path=cache_path.parent, cache_hash=cache_hash)
    write_json(root / 'plan.json', {'jobs': [{'name': name, 'model': model, 'loss': loss, 'seed': seed}]})
    summary, tables = analysis.analyze(root, reference_roots=[reference])
    assert summary['analysis_state'] == 'complete' and summary['validation_rows'] == len(truth)
    candidate = summary['models'][name]
    assert (candidate['model_name'], candidate['loss_name'], candidate['seed']) == (model, loss, seed)
    assert candidate['loss_label_source'] == 'arguments.loss'
    assert candidate['conditions'] == conditions
    assert 'not a verified original author' in candidate['attribution']
    baseline = summary['models']['champion_seed0']
    assert baseline['loss_name'] == baseline['conditions']['loss']
    assert baseline['loss_label_source'] == 'conditions.loss'
    output = project / 'comparison'
    analysis.write_outputs(output, summary, tables)
    models = pd.read_csv(output / 'models.csv').set_index('run')
    assert models.loc[name, 'model_name'] == model
    assert models.loc[name, 'loss_name'] == loss
    assert models.loc[name, 'seed'] == seed


def test_missing_loss_label_is_explicitly_unknown_not_inferred_from_model():
    labels = analysis.run_labels({'arguments': {'model': 'recurrent_delta', 'seed': 2}})
    assert labels['model_name'] == 'recurrent_delta' and labels['seed'] == 2
    assert labels['loss_name'] is None and labels['loss_label_source'] == 'not_recorded'


def test_remote_absolute_cache_path_uses_explicit_identical_replica(synthetic_project, truth):
    project, cache_path, cache_hash = synthetic_project
    root = project / 'remote_artifacts'
    remote = Path('/remote/immutable/release/data/cache/leading_reference')
    conditions = make_run(root / 'remote_seed0', prediction_frame(truth),
                          cache_path=remote, cache_hash=cache_hash)
    summary, _ = analysis.analyze(root, cache_override=cache_path.parent)
    assert summary['analysis_state'] == 'complete'
    assert summary['models']['remote_seed0']['conditions'] == conditions
    assert summary['cache_location']['recorded_paths'] == [str(remote / 'data.pkl')]
    assert summary['cache_location']['actual_path'] == str(cache_path.resolve())
    assert summary['cache_location']['override_directory'] == str(cache_path.parent.resolve())


def test_replica_cannot_override_different_run_cache_identity(synthetic_project, truth):
    project, cache_path, _ = synthetic_project
    root = project / 'remote_artifacts'
    make_run(root / 'wrong_cache', prediction_frame(truth),
             cache_path=Path('/remote/immutable/cache'), cache_hash='different-bytes')
    with pytest.raises(ValueError, match='cache provenance differs'):
        analysis.analyze(root, cache_override=cache_path.parent)
