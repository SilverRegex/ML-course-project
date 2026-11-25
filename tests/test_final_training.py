"""Synthetic contracts for final-fit selection and all-week data assembly."""

from copy import deepcopy
import hashlib
import json

import pandas as pd
import pytest

import train_champion_all as final


@pytest.fixture
def selection_run(tmp_path):
    directory = tmp_path / 'reference'
    directory.mkdir()
    conditions = {'source_version': 13, 'source_sha256': final.ref.SOURCE_SHA256,
                  'arguments': {'limit_train_plays': None, 'limit_val_plays': None}}
    result = {'best_pass': 124, 'actual_passes': 210, 'best_rmse_yards': 0.6,
              'conditions': conditions, 'checkpoint_sha256': 'a' * 64}
    (directory / 'conditions.json').write_text(json.dumps(conditions))
    (directory / 'result.json').write_text(json.dumps(result))
    return directory


def test_selection_requires_completed_result(tmp_path):
    (tmp_path / 'status.json').write_text('{"event":"pass_complete","best_pass":124}')
    with pytest.raises(ValueError, match='completed'):
        final.load_selection(tmp_path)


def test_selection_snapshot_is_read_only_and_fixed(selection_run):
    original = {path.name: path.read_bytes() for path in selection_run.iterdir()}
    selection, snapshots = final.load_selection(selection_run)
    assert selection['selected_actual_passes'] == 124
    assert final.fixed_pass_count(selection) == 124
    assert snapshots == original
    for name, content in original.items():
        assert selection['files'][name]['sha256'] == hashlib.sha256(content).hexdigest()
        assert (selection_run / name).read_bytes() == content
    final.verify_selection_unchanged(selection)
    (selection_run / 'result.json').write_text('{}')
    with pytest.raises(ValueError, match='changed'):
        final.verify_selection_unchanged(selection)


@pytest.mark.parametrize('best_pass', [0, -1, True, 1.5, 211])
def test_invalid_selected_pass_is_rejected(selection_run, best_pass):
    path = selection_run / 'result.json'
    value = json.loads(path.read_text())
    value['best_pass'] = best_pass
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match='best_pass'):
        final.load_selection(selection_run)


def test_selection_must_match_reference_and_conditions(selection_run):
    path = selection_run / 'conditions.json'
    value = json.loads(path.read_text())
    value['source_sha256'] = 'b' * 64
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match='agree'):
        final.load_selection(selection_run)
    result_path = selection_run / 'result.json'
    result = json.loads(result_path.read_text())
    result['conditions'] = value
    result_path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match='reference'):
        final.load_selection(selection_run)


def test_pass_override_is_only_for_limited_smoke(selection_run):
    selection, _ = final.load_selection(selection_run)
    with pytest.raises(ValueError, match='smoke-only'):
        final.fixed_pass_count(selection, epochs=2)
    assert final.fixed_pass_count(selection, epochs=2, limit_train_plays=8) == 2
    assert final.fixed_pass_count(selection, limit_train_plays=8) == 124
    assert selection['selected_actual_passes'] == 124


@pytest.fixture
def prepared():
    # Every week is represented; no raw transformation or model training occurs.
    plays = pd.DataFrame([{'game_play_id': f'{1000 + week}_1', 'game_id': str(1000 + week),
                           'play_id': '1', 'week': week} for week in range(1, 19)])
    data = {row.game_play_id: {'o_df': pd.DataFrame({'frame_id': range(1, row.week + 1)})}
            for row in plays.itertuples()}
    return plays[plays.week <= 16].copy(), plays[plays.week >= 17].copy(), data


def test_full_union_keeps_both_splits_and_target_count(prepared):
    training, validation, data = prepared
    saved_training, saved_validation = training.copy(deep=True), validation.copy(deep=True)
    combined, all_data, target_rows = final.combine_all_training(training, validation, data)
    assert len(combined) == 18
    assert set(combined.week) == set(range(1, 19))
    assert set(combined.game_play_id) == set(data) == set(all_data)
    assert target_rows == sum(range(1, 19)) == 171
    pd.testing.assert_frame_equal(training, saved_training)
    pd.testing.assert_frame_equal(validation, saved_validation)
    for name in all_data:
        assert all_data[name] is data[name]


def test_smoke_limit_applies_after_union(prepared):
    training, validation, data = prepared
    combined, subset, target_rows = final.combine_all_training(training, validation, data, 17)
    assert len(combined) == len(subset) == 17
    assert 17 in set(combined.week)
    assert target_rows == sum(range(1, 18)) == 153
    assert len(data) == 18


@pytest.mark.parametrize('problem', ['duplicate', 'overlapping_game', 'overlapping_play',
                                     'missing_data', 'extra_data', 'bad_week', 'known_exclusion'])
def test_invalid_union_fails_before_training(prepared, problem):
    training, validation, data = prepared
    data = deepcopy(data)
    if problem == 'duplicate':
        training = pd.concat([training, training.iloc[:1]], ignore_index=True)
    elif problem == 'overlapping_game':
        validation.loc[validation.index[0], 'game_id'] = training.iloc[0].game_id
    elif problem == 'overlapping_play':
        validation.loc[validation.index[0], 'game_play_id'] = training.iloc[0].game_play_id
    elif problem == 'missing_data':
        data.pop(training.iloc[0].game_play_id)
    elif problem == 'extra_data':
        data['unexpected'] = {'o_df': pd.DataFrame({'frame_id': [1]})}
    elif problem == 'bad_week':
        validation.loc[validation.index[0], 'week'] = 19
    else:
        previous = training.iloc[0].game_play_id
        excluded = next(iter(final.ref.EXCLUSIONS))
        training.loc[training.index[0], 'game_play_id'] = excluded
        data[excluded] = data.pop(previous)
    with pytest.raises(ValueError):
        final.combine_all_training(training, validation, data)


def test_dataset_manifest_requires_all_current_season_pairs_and_selection_hashes():
    manifest = [{'path': f'data/raw/train/{kind}_2023_w{week:02d}.csv', 'sha256': 'a' * 64}
                for kind in ('input', 'output') for week in range(1, 19)]
    selection = {'result': {'conditions': {'dataset_files': deepcopy(manifest)}}}
    final.verify_dataset_files(manifest, selection)
    with pytest.raises(ValueError, match='36 paired'):
        final.verify_dataset_files(manifest[:-1], selection)
    changed = deepcopy(manifest)
    changed[0]['sha256'] = 'b' * 64
    with pytest.raises(ValueError, match='hashes differ'):
        final.verify_dataset_files(changed, selection)


def test_cli_defaults_preserve_selected_budget():
    args = final.parser().parse_args(['--selection-run', 'reference', '--output', 'final'])
    assert args.epochs is None
    assert args.seed == 0
    assert args.device == 'cuda:0'
    assert args.workers == 2
    assert args.limit_train_plays is None
