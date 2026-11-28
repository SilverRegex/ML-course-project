"""Synthetic scientific checks: no campaign outcome scores are opened here."""
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.final_ensemble import selection


def population(*, reflection=True, identical=False):
    rng = np.random.default_rng(913)
    rows = []
    for i in range(18):
        count = 1+i % 4
        for frame in range(1, count+1):
            target = rng.normal(size=2)+[40., 20.]
            shared = rng.normal(scale=.15, size=2)
            error = np.stack([shared+[.8, -.3], shared+[-.4, .2], shared+[.05, .05]])
            if identical:
                error[:] = shared
            record = dict(game_id=100+i, play_id=1, nfl_id=1, frame_id=frame,
                          week=1+i % 6, fold=1+i//6,
                          role='Targeted Receiver' if i % 2 else 'Defensive Coverage',
                          x=target[0], y=target[1])
            for j, family in enumerate(selection.FAMILIES):
                record[family+'_x'], record[family+'_y'] = target+error[j]
                if reflection:
                    record[family+'_flip_x'], record[family+'_flip_y'] = target+.25*error[j]
            rows.append(record)
    frame = pd.DataFrame(rows)
    return prepared(frame)


def prepared(frame):
    folds = []
    all_games = set(map(int, frame.game_id))
    receipts = []
    for fold, part in frame.groupby('fold'):
        group = dict(fold=int(fold), held_games=sorted(map(int, part.game_id.unique())),
                     fit_games=sorted(all_games-set(part.game_id)), held_rows=len(part),
                     held_keys_sha256=selection.key_hash(part),
                     held_plays=len(part[selection.KEYS[:2]].drop_duplicates()))
        folds.append(group)
        for family in selection.FAMILIES:
            receipts.append(dict(family=family, fold=int(fold), smoke=False, seed=0,
                fit_games=group['fit_games'], held_games=group['held_games'], rows=len(part),
                keys_sha256=group['held_keys_sha256'], normalization_sha256=selection.digest(int(fold))))
    manifest = dict(schema='all18-game-folds-v1', folds=folds, rows=len(frame),
                    games=frame.game_id.nunique(), plays=len(frame[selection.KEYS[:2]].drop_duplicates()))
    return selection.prepare(frame, manifest=manifest, receipts=receipts)


def test_simplex_matches_analytic_strictly_positive_solution():
    gram = np.diag([.1, .4, 1.2])
    ridge = .1
    diagonal = np.diag(gram)+ridge
    multiplier = (1-(ridge*selection.PRIOR/diagonal).sum())/(1/diagonal).sum()
    expected = (ridge*selection.PRIOR+multiplier)/diagonal
    actual = selection._solve_simplex(gram, ridge)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-14)
    assert actual.min() > 0 and actual.sum() == pytest.approx(1.)


def test_simplex_boundary_is_nonnegative_and_shared_across_xy():
    truth = np.array([[10., 20.], [11., 22.], [13., 21.]])
    prediction = truth[:, None, :]+np.array([[[3., 2.], [1., 1.], [.1, .1]]])
    weights = selection.fit_simplex(prediction, truth, .01)
    np.testing.assert_allclose(weights, [0, 0, 1], rtol=0, atol=1e-14)
    translated = selection.fit_simplex(prediction+[100., -60.], truth+[100., -60.], .01)
    np.testing.assert_allclose(translated, weights, rtol=0, atol=1e-14)
    with pytest.raises(ValueError, match='Invalid ridge'):
        selection.fit_simplex(prediction, truth, 0.)


def test_prepare_rejects_wrong_key_coverage_even_with_same_row_count():
    source = population()
    wrong = source.frame.copy()
    wrong.loc[0, 'nfl_id'] = 77
    with pytest.raises(ValueError, match='key coverage'):
        selection.prepare(wrong, manifest=source.manifest, receipts=source.receipts)
    with pytest.raises(ValueError, match='duplicate'):
        selection.prepare(pd.concat([source.frame, source.frame.iloc[:1]]),
                          manifest=source.manifest, receipts=source.receipts)


@pytest.mark.parametrize('mutation', ['overlap', 'missing_receipt', 'normalization', 'seed', 'smoke'])
def test_prepare_rejects_receipt_contamination(mutation):
    source = population()
    receipts = deepcopy(source.receipts)
    if mutation == 'overlap':
        receipts[0]['fit_games'].append(receipts[0]['held_games'][0])
    elif mutation == 'missing_receipt':
        receipts[-1] = receipts[0]
    elif mutation == 'normalization':
        receipts[0]['normalization_sha256'] = selection.digest('wrong')
    elif mutation == 'seed':
        receipts[0]['seed'] = 1
    else:
        receipts[0]['smoke'] = True
    with pytest.raises(ValueError):
        selection.prepare(source.frame, manifest=source.manifest, receipts=receipts)


def test_prepare_rejects_coordinate_row_folds_and_partial_reflections():
    source = population()
    wrong = source.frame.copy()
    wrong.loc[wrong.game_id.eq(101) & wrong.frame_id.eq(2), 'fold'] = 2
    with pytest.raises(ValueError, match='crosses'):
        selection.prepare(wrong, manifest=source.manifest, receipts=source.receipts)
    with pytest.raises(ValueError, match='Partial reflection'):
        selection.prepare(source.frame.drop(columns='role_flip_y'),
                          manifest=source.manifest, receipts=source.receipts)


def test_inner_games_are_deterministic_complete_and_outcome_free():
    source = population()
    games, _ = selection._statistics(source.frame, selection._predictions(source.frame))
    first = selection.inner_game_folds(games)
    shuffled = games.sample(frac=1, random_state=4).reset_index(drop=True)
    second = selection.inner_game_folds(shuffled)
    assert dict(zip(games.game_id, first)) == dict(zip(shuffled.game_id, second))
    assert set(first) == set(range(5))
    for inner in range(5):
        assert not set(games.loc[first == inner, 'game_id']) & set(games.loc[first != inner, 'game_id'])


def test_paired_bootstrap_matches_coordinate_pooled_stratified_draws():
    frame = pd.DataFrame(dict(game_id=[11, 11, 12, 21, 22, 22], play_id=[1]*6,
        nfl_id=[1, 2, 1, 1, 1, 2], frame_id=[1]*6, week=[1]*6, fold=[1, 1, 1, 2, 2, 2],
        role=['Defensive Coverage']*6, x=[0.]*6, y=[0.]*6))
    baseline = np.column_stack([np.arange(1., 7.), np.zeros(6)])
    result, games = selection.paired_summary(frame, {'fallback': baseline, 'candidate': .5*baseline},
                                            resamples=2000, seed=0)
    assert result['rmse_yards']['fallback'] == pytest.approx(np.sqrt(np.mean(np.arange(1., 7.)**2)/2))
    assert result['comparisons']['candidate']['games_won'] == 4
    rng = np.random.default_rng(0)
    totals = np.zeros((2000, 3))
    for _, part in games.groupby('fold'):
        values = part[['coordinates', 'fallback_sse', 'candidate_sse']].to_numpy()
        totals += values[rng.integers(len(part), size=(2000, len(part)))].sum(1)
    gains = np.sqrt(totals[:, 1]/totals[:, 0])-np.sqrt(totals[:, 2]/totals[:, 0])
    assert result['comparisons']['candidate']['ci95_low_yards'] == np.quantile(gains, .025)
    assert result['comparisons']['candidate']['ci95_high_yards'] == np.quantile(gains, .975)


def test_outer_labels_cannot_change_its_view_ridge_or_weights():
    source = population()
    first = selection.final_decision(source, resamples=100)
    wrong = source.frame.copy()
    wrong.loc[wrong.fold.eq(1), ['x', 'y']] += [100., -120.]
    second = selection.final_decision(selection.prepare(wrong, manifest=source.manifest, receipts=source.receipts),
                                      resamples=100)
    assert first.report['outer_splits'][0] == second.report['outer_splits'][0]
    columns = ['fallback_x', 'fallback_y', 'learned_x', 'learned_y']
    np.testing.assert_array_equal(first.outer_predictions.loc[source.frame.fold.eq(1), columns],
                                  second.outer_predictions.loc[source.frame.fold.eq(1), columns])
    outer = first.report['outer_splits'][0]
    for inner in outer['inner']['splits']:
        assert set(inner['fit_games']).isdisjoint(inner['held_games'])
        assert set(inner['fit_games']+inner['held_games']) == set(outer['fit_games'])
        assert set(inner['fit_games']+inner['held_games']).isdisjoint(outer['held_games'])


def test_equal_errors_keep_fallback_and_strongest_ridge_without_final_fitting_score():
    decision = selection.final_decision(population(reflection=False, identical=True), resamples=100)
    assert decision.report['selected_rule'] == 'fallback'
    assert decision.report['selected_view'] == 'original'
    assert decision.report['selected_weights'] == [.25, .25, .5]
    assert all(row['selected_ridge'] == 10. for row in decision.report['outer_splits'])
    assert decision.report['final_learned_fit']['ridge'] == 10.
    assert decision.report['final_learned_fit']['full_oof_fits'] == 1
    assert decision.report['final_learned_fit']['fitting_score_reported'] is False
    assert 'final_learned_fit' not in decision.report['primary']['rmse_yards']


def test_nested_reflection_gate_and_final_gate_apply_uniformly_to_families():
    source = population()
    decision = selection.final_decision(source, resamples=100)
    assert decision.report['selected_view'] == 'reflection_average'
    assert all(row['selected_view'] == 'reflection_average' for row in decision.report['outer_splits'])
    reflected = selection._predictions(source.frame, True)
    for j, family in enumerate(selection.FAMILIES):
        np.testing.assert_allclose(decision.outer_predictions[[family+'_family_x', family+'_family_y']],
                                   reflected[:, j], rtol=0, atol=0)
    assert set(decision.report['primary']['rmse_yards']) >= {'fallback', 'original_fallback', 'reflection_fallback'}


def test_prepared_and_decision_replay_are_content_bound(tmp_path):
    source = population()
    output = tmp_path/'prepared'
    selection.save_prepared(source, output)
    restored = selection.load_prepared(output)
    pd.testing.assert_frame_equal(restored.frame, source.frame)
    decision = selection.final_decision(restored, resamples=100)
    selection.save_decision(decision, tmp_path/'decision')
    saved = json.loads((tmp_path/'decision/decision.json').read_text())
    assert saved['selected_weights'] == decision.report['selected_weights']
    for name, expected in saved['output_files'].items():
        assert selection.sha(tmp_path/'decision'/name) == expected
    with pytest.raises(FileExistsError):
        selection.save_prepared(source, output)
    (output/'receipts.json').write_text('[]')
    with pytest.raises(ValueError, match='Changed prepared'):
        selection.load_prepared(output)


def test_invalid_artifacts_fail_before_loading_any_labels(tmp_path, monkeypatch):
    assignment = dict(schema='all18-game-folds-v1', plays=14103, games=272, rows=561607, folds=[])
    universe = list(range(1, 273))
    for i, held in enumerate((universe[:91], universe[91:182], universe[182:]), 1):
        assignment['folds'].append(dict(fold=i, held_games=held,
            fit_games=sorted(set(universe)-set(held)), held_rows=[187000, 187000, 187607][i-1],
            held_plays=[4701, 4701, 4701][i-1]))
    path = tmp_path/'assignment.json'
    path.write_text(json.dumps(assignment))
    manifest = dict(schema=selection.INPUT_SCHEMA, assignment=str(path), assignment_sha256=selection.sha(path),
        selection_protocol_sha256=selection.sha(selection.PROTOCOL),
        selection_source_sha256=selection.sha(Path(selection.__file__)), artifacts=[
            dict(family=family, fold=fold, directory=str(tmp_path/f'{family}_{fold}'),
                 identity_sha256='0'*64, fit_sha256='0'*64, predictions_sha256='0'*64,
                 normalization_sha256='0'*64, seal_sha256='0'*64)
            for fold in (1, 2, 3) for family in selection.FAMILIES])
    input_path = tmp_path/'inputs.json'
    input_path.write_text(json.dumps(manifest))
    opened = []
    monkeypatch.setattr(selection, '_load_truth', lambda _: opened.append(True))
    with pytest.raises(FileNotFoundError):
        selection.prepare_from_manifest(input_path)
    assert opened == []
