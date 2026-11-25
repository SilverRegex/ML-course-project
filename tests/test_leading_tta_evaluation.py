"""CPU evaluation gates: complete runs, independent raw keys and fixed means."""

from copy import deepcopy
import json

import numpy as np
import pandas as pd
import pytest

import evaluate_leading_tta as evaluation


@pytest.fixture
def rows():
    return pd.DataFrame({'game_id': ['2023122800'] * 2, 'play_id': ['1094'] * 2,
                         'nfl_id': ['47846'] * 2, 'frame_id': [1, 2], 'week': [17, 17],
                         'x': [10., 12.], 'y': [4., 6.], 'pred_x': [11., 13.], 'pred_y': [6., 8.]})


def test_raw_rmse_uses_both_coordinates_and_key_alignment(rows):
    shuffled = rows.iloc[::-1].copy()
    shuffled[['game_id', 'play_id', 'nfl_id']] = shuffled[['game_id', 'play_id', 'nfl_id']].astype(np.int64)
    assert evaluation.verify_raw_score(shuffled, rows) == pytest.approx(np.sqrt(2.5))
    assert evaluation.identity_gate(rows, shuffled, rows, np.sqrt(2.5))['passed']


@pytest.mark.parametrize('problem', ['missing', 'extra', 'substituted', 'duplicate', 'null', 'fractional'])
def test_full_raw_key_coverage_rejects_every_mismatch(rows, problem):
    changed = rows.copy()
    if problem == 'missing':
        changed = changed.iloc[:1]
    elif problem == 'extra':
        changed = pd.concat([changed, changed.assign(frame_id=[3, 4])])
    elif problem == 'substituted':
        changed.loc[0, 'nfl_id'] = '47847'
    elif problem == 'duplicate':
        changed.loc[0, 'frame_id'] = 2
    elif problem == 'null':
        changed.loc[0, 'nfl_id'] = None
    else:
        changed['frame_id'] = [1.5, 2.]
    with pytest.raises(ValueError):
        evaluation.align_full_keys(changed, rows)


@pytest.mark.parametrize('field', ['x', 'y', 'week'])
def test_independent_raw_coordinates_and_weeks_are_checked(rows, field):
    changed = rows.copy()
    changed.loc[0, field] += 1
    with pytest.raises(ValueError, match='independent raw CSV'):
        evaluation.verify_raw_score(changed, rows)


def test_identity_rmse_cannot_pass_with_widened_tolerance(rows):
    changed = rows.copy()
    changed['pred_x'] += 1e-4
    with pytest.raises(ValueError, match='Identity restoration score differs'):
        evaluation.identity_gate(changed, rows, rows, evaluation.score(rows))


def test_identity_coordinate_gate_catches_equal_score_different_predictions(rows):
    changed = rows.copy()
    changed['pred_x'] = changed['x'] - 1
    assert evaluation.score(changed) == evaluation.score(rows)
    with pytest.raises(ValueError, match='Identity coordinate difference'):
        evaluation.identity_gate(changed, rows, rows, evaluation.score(rows))


def test_saved_predictions_must_independently_match_recorded_score(rows):
    with pytest.raises(ValueError, match='Saved predictions'):
        evaluation.identity_gate(rows, rows, rows, evaluation.score(rows) + 1e-7)


def test_four_means_are_equal_fp32_weights_without_selection():
    values = {name: np.full((2, 3, 4, 2), fill, np.float32)
              for (name, _, _), fill in zip(evaluation.REFLECTIONS, [0, 1, 4, 11])}
    output = evaluation.equal_reflection_mean(values)
    assert output.dtype == np.float32
    np.testing.assert_array_equal(output, np.full((2, 3, 4, 2), 4, np.float32))
    assert [name for name, _, _ in evaluation.REFLECTIONS] == ['identity', 'x', 'y', 'both']


@pytest.mark.parametrize('problem', ['missing', 'extra', 'shape', 'nonfinite'])
def test_mean_requires_exactly_four_matching_finite_reflections(problem):
    values = {name: np.zeros((2, 3, 4, 2), np.float32) for name, _, _ in evaluation.REFLECTIONS}
    if problem == 'missing':
        del values['x']
    elif problem == 'extra':
        values['fitted'] = values['x']
    elif problem == 'shape':
        values['x'] = np.zeros((1, 3, 4, 2), np.float32)
    else:
        values['x'][0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        evaluation.equal_reflection_mean(values)


@pytest.mark.parametrize('state,completed_pass', [('running', 120), ('interrupted', 119), ('complete', 119)])
def test_interrupted_runs_never_count_as_complete(tmp_path, state, completed_pass):
    directory = tmp_path / 'checkpoint'
    directory.mkdir()
    (directory / 'best.pt').write_bytes(b'fixture only')
    conditions = {'arguments': {'model': 'champion', 'epochs': 120, 'hidden_dim': 128, 'controls': {}},
                  'smoke_only': False}
    result = {'conditions': deepcopy(conditions), 'best_pass': 113, 'best_rmse_yards': .4778751235568051,
              'checkpoint_sha256': evaluation.sha256(directory / 'best.pt')}
    for name, value in [('result', result), ('conditions', conditions), ('status', {'state': state, 'pass': completed_pass}),
                        ('split', {'validation': [{'game_id': '2023122800', 'play_id': '1094', 'week': 17}]})]:
        (directory / f'{name}.json').write_text(json.dumps(value))
    with pytest.raises(ValueError, match='complete status'):
        evaluation.benchmark.validate_run(directory)


@pytest.mark.parametrize('threads', [0, 9])
def test_cpu_thread_limit_is_enforced(threads):
    with pytest.raises(ValueError, match='CPU threads'):
        evaluation.parse_arguments(['--run', '.', '--output', 'out/neural/cpu_reflection_20261125/test', '--threads', str(threads)])


def test_gpu_device_is_rejected():
    with pytest.raises(SystemExit):
        evaluation.parse_arguments(['--run', '.', '--output', 'out/neural/cpu_reflection_20261125/test', '--device', 'cuda:0'])
