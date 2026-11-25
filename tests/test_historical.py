"""Synthetic event-chain, geometry, role, leakage and local-builder checks."""

import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from nfl_historical import (COORDINATE_SYSTEM, SOURCE_EDITION, build_historical_directory,
                            build_historical_tables, canonical_play_arrays, WORKSPACE)
from build_historical import validation_games_from_split


GAME = 2018090600
RESERVED = {2023122800}


@pytest.fixture
def source():
    players = pd.DataFrame({'nflId': [10, 20, 30, 40], 'position': ['QB', 'WR', 'TE', 'CB']})
    games = pd.DataFrame({'gameId': [GAME], 'week': [1],
                          'homeTeamAbbr': ['PHI'], 'visitorTeamAbbr': ['ATL']})
    plays = pd.DataFrame({'gameId': [GAME], 'playId': [7], 'possessionTeam': ['PHI']})
    records = []
    for frame in range(1, 9):
        event = {2: 'ball_snap', 4: 'pass_forward', 7: 'pass_arrived'}.get(frame, '')
        for identity, team, x, y in ((10, 'home', 30., 25.), (20, 'home', 44., 20.),
                                     (30, 'home', 42., 25.), (40, 'away', 45., 22.)):
            records.append(dict(gameId=GAME, playId=7, nflId=float(identity), frameId=frame,
                                event=event, team=team, playDirection='right', x=x + frame,
                                y=y, s=2., a=.5, dis=.2, dir=60., o=30.,
                                displayName=f'player {identity}'))
        records.append(dict(gameId=GAME, playId=7, nflId=np.nan, frameId=frame,
                            event=event, team='football', playDirection='right',
                            x=51., y=20., s=np.nan, a=np.nan, dis=np.nan,
                            dir=np.nan, o=np.nan, displayName='Football'))
    return dict(tracking=pd.DataFrame(records), players=players, plays=plays, games=games)


def build(source, **options):
    config = dict(target_policy='receiver_and_defenders', validation_game_ids=RESERVED)
    config.update(options)
    return build_historical_tables(**source, **config)


def assert_rejection(source, reason, **options):
    result = build(source, **options)
    assert result.inputs.empty and result.outputs.empty and result.plays.empty
    assert result.exclusions.reason.tolist() == [reason]
    return result


def test_event_boundary_future_keys_roles_and_source_shaped_arrays(source):
    result = build(source)
    assert result.exclusions.empty
    assert result.inputs.frame_id.unique().tolist() == [2, 3, 4]
    assert result.outputs.frame_id.unique().tolist() == [1, 2, 3]
    assert result.outputs.source_frame_id.unique().tolist() == [5, 6, 7]
    assert result.inputs.groupby('nfl_id').player_role.first().to_dict() == {
        10: 'Passer', 20: 'Targeted Receiver', 30: 'Other Route Runner', 40: 'Defensive Coverage'}
    assert result.inputs.groupby('nfl_id').player_to_predict.first().to_dict() == {
        10: False, 20: True, 30: False, 40: True}
    assert set(result.outputs.nfl_id) == {20, 40}
    assert result.inputs.coordinate_system.eq(COORDINATE_SYSTEM).all()
    assert result.inputs.ball_land_x.eq(51.).all() and result.inputs.ball_land_y.eq(20.).all()
    assert result.inputs.dir.eq(30.).all() and result.inputs.o.eq(60.).all()
    assert result.plays.iloc[0].receiver_id == 20
    arrays = canonical_play_arrays(result.inputs, result.outputs)
    assert arrays['i_data'].shape == (4, 3, 6)
    assert arrays['o_data'].shape == (2, 3, 2)
    assert arrays['i_nfl_ids'].tolist() == [20, 40, 10, 30]
    assert arrays['o_nfl_ids'].tolist() == [20, 40]
    np.testing.assert_array_equal(arrays['passer_xy'][-1], [34., 25.])
    np.testing.assert_array_equal(arrays['receiver_xy'][-1], [48., 20.])
    np.testing.assert_array_equal(arrays['i_data'][0, -1], [48., 20., 2., .5, 30., 60.])
    np.testing.assert_array_equal(arrays['o_data'][0], [[49., 20.], [50., 20.], [51., 20.]])


def test_all_player_policy_and_source_rows_never_mutated(source):
    before = {name: frame.copy(deep=True) for name, frame in source.items()}
    result = build(source, target_policy='all_tracked_players')
    assert result.inputs.player_to_predict.all()
    assert set(result.outputs.nfl_id) == {10, 20, 30, 40}
    assert len(result.outputs) == 12
    for name in source:
        pd.testing.assert_frame_equal(source[name], before[name])


def test_left_direction_raw_nfl_to_math_angles_converted_once(source):
    right = build(source)
    source['tracking']['playDirection'] = 'left'
    left = build(source)
    np.testing.assert_allclose(left.inputs[['x', 'y']], np.array([120., 53.3]) - right.inputs[['x', 'y']])
    np.testing.assert_allclose(left.outputs[['x', 'y']], np.array([120., 53.3]) - right.outputs[['x', 'y']])
    assert left.inputs.dir.eq(210.).all() and left.inputs.o.eq(240.).all()
    assert left.inputs.ball_land_x.eq(69.).all()
    np.testing.assert_allclose(left.inputs.ball_land_y, 33.3)
    arrays = canonical_play_arrays(left.inputs, left.outputs)
    assert arrays['i_data'][0, 0, 4] == 210.  # Array adapter performs NO second conversion.
    velocity = np.array([np.sin(np.deg2rad(60)), np.cos(np.deg2rad(60))]) * 2
    converted = np.array([np.cos(np.deg2rad(210)), np.sin(np.deg2rad(210))]) * 2
    np.testing.assert_allclose(converted, -velocity)


def test_receiver_tie_breaks_by_id_and_offense_can_be_visitor(source):
    tracking = source['tracking']
    tracking.loc[(tracking.nflId == 30) & (tracking.frameId == 7), ['x', 'y']] = [51., 20.]
    result = build(source)
    assert result.plays.receiver_id.tolist() == [20]
    source['plays']['possessionTeam'] = 'ATL'
    tracking.loc[tracking.team == 'home', 'team'] = 'swap'
    tracking.loc[tracking.team == 'away', 'team'] = 'home'
    tracking.loc[tracking.team == 'swap', 'team'] = 'away'
    visitor = build(source)
    assert visitor.plays.passer_id.tolist() == [10]
    assert visitor.inputs.loc[visitor.inputs.nfl_id == 10, 'player_side'].eq('Offense').all()


@pytest.mark.parametrize('event', ['ball_snap', 'pass_forward', 'pass_arrived'])
def test_missing_events_are_excluded(source, event):
    source['tracking'].loc[source['tracking'].event == event, 'event'] = ''
    assert_rejection(source, 'invalid_event_chain')


def test_event_repetition_on_all_players_is_one_event_but_two_frames_are_invalid(source):
    assert not build(source).plays.empty  # Same event on five rows is expected.
    source['tracking'].loc[source['tracking'].frameId == 5, 'event'] = 'pass_forward'
    assert_rejection(source, 'invalid_event_chain')


def test_invalid_event_order(source):
    source['tracking'].loc[source['tracking'].event == 'pass_forward', 'event'] = ''
    source['tracking'].loc[source['tracking'].frameId == 8, 'event'] = 'pass_forward'
    assert_rejection(source, 'invalid_event_order')


@pytest.mark.parametrize('frame', [2, 4, 5, 7])
def test_missing_player_frames_in_history_or_targets_are_not_interpolated(source, frame):
    source['tracking'] = source['tracking'][~((source['tracking'].nflId == 30) &
                                              (source['tracking'].frameId == frame))]
    # Even a non-target player must have aligned complete context.
    assert_rejection(source, 'missing_player_frames')


def test_duplicate_player_frame_and_duplicate_ball_frame(source):
    duplicate = source['tracking'].iloc[[0]]
    original = source['tracking']
    source['tracking'] = pd.concat((original, duplicate), ignore_index=True)
    assert_rejection(source, 'duplicate_player_frame')
    source['tracking'] = pd.concat((original, original[original.team == 'football'].iloc[[0]]), ignore_index=True)
    assert_rejection(source, 'duplicate_ball_frame')


def test_missing_or_ambiguous_offense_qb(source):
    source['players'].loc[source['players'].nflId == 10, 'position'] = 'WR'
    assert_rejection(source, 'ambiguous_or_missing_qb')
    source['players'].loc[source['players'].nflId.isin([10, 30]), 'position'] = 'QB'
    assert_rejection(source, 'ambiguous_or_missing_qb')


def test_missing_landing_and_nonfinite_player_motion_are_explicit(source):
    original = source['tracking'].copy()
    source['tracking'] = original[~((original.team == 'football') & (original.frameId == 7))]
    assert_rejection(source, 'missing_ball_landing')
    source['tracking'] = original
    source['tracking'].loc[(source['tracking'].nflId == 20) & (source['tracking'].frameId == 5), 'a'] = np.nan
    assert_rejection(source, 'nonfinite_motion')


def test_out_of_field_and_unknown_possession_not_silently_repaired(source):
    source['tracking'].loc[(source['tracking'].team == 'football') & (source['tracking'].frameId == 7), 'x'] = 121
    assert_rejection(source, 'invalid_ball_landing')
    source['tracking'].loc[source['tracking'].team == 'football', 'x'] = 51
    source['plays']['possessionTeam'] = 'UNRESOLVED_ALIAS'
    assert_rejection(source, 'invalid_possession')


def test_horizon_and_short_history_exclude_whole_play_without_truncation(source):
    assert_rejection(source, 'excessive_horizon', max_horizon=2)
    assert_rejection(source, 'short_history', min_history_frames=4)


def test_validation_game_excluded_before_role_inference(source):
    source['players']['position'] = 'unknown'
    result = assert_rejection(source, 'reserved_validation_game', validation_game_ids={GAME})
    assert result.exclusions.game_id.tolist() == [GAME]


def test_non2018_tracking_and_unsupported2023_edition_fail(source):
    source['tracking']['gameId'] = 2023090700
    with pytest.raises(ValueError, match='only season-2018'):
        build(source)
    with pytest.raises(ValueError, match='imputation is unresolved'):
        build(source, source_edition='nfl-big-data-bowl-2023')


def test_metadata_and_schema_errors_fail_before_guessing(source):
    bad = copy.deepcopy(source)
    bad['players'] = pd.concat((bad['players'], bad['players'].iloc[[0]]))
    with pytest.raises(ValueError, match='Duplicate players'):
        build(bad)
    bad = copy.deepcopy(source)
    del bad['tracking']['dir']
    with pytest.raises(ValueError, match='required columns'):
        build(bad)
    with pytest.raises(ValueError, match='nonempty validation'):
        build(source, validation_game_ids=set())


def test_canonical_adapter_checks_coverage_and_convention(source):
    result = build(source)
    with pytest.raises(ValueError, match='output frame coverage'):
        canonical_play_arrays(result.inputs, result.outputs.iloc[:-1])
    bad = result.inputs.copy()
    bad['coordinate_system'] = 'raw_nfl'
    with pytest.raises(ValueError, match='coordinate/angle'):
        canonical_play_arrays(bad, result.outputs)
    bad = result.outputs.copy()
    bad['game_id'] = GAME + 1
    with pytest.raises(ValueError, match='play mismatch'):
        canonical_play_arrays(result.inputs, bad)


def write_fixture(path, source):
    path.mkdir()
    for key, name in (('players', 'players.csv'), ('plays', 'plays.csv'),
                      ('games', 'games.csv'), ('tracking', 'week1.csv')):
        source[key].to_csv(path / name, index=False)


def test_local_csv_builder_manifest_and_parquet(source, tmp_path):
    raw = tmp_path / 'raw'
    write_fixture(raw, source)
    output = tmp_path / 'canonical'
    manifest = build_historical_directory(raw, output, weeks=[1], target_policy='receiver_and_defenders',
                                          validation_game_ids=RESERVED)
    assert manifest['status'] == 'complete' and not manifest['downloads']
    assert manifest['partition'] == 'training_only'
    assert manifest['historical_season'] == 2018
    assert manifest['totals'] == {'inputs': 12, 'outputs': 6, 'plays': 1, 'exclusions': 0}
    for record in manifest['artifacts']:
        path = output / record['path']
        assert record['sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert record['rows'] == len(pd.read_parquet(path))
    actual = pd.read_parquet(output / 'week01/inputs.parquet')
    pd.testing.assert_frame_equal(actual, build(source).inputs)
    assert json.loads((output / 'manifest.json').read_text()) == manifest
    assert set(manifest['files'][-1]['columns']) == set(source['tracking'].columns)
    with pytest.raises(FileExistsError):
        build_historical_directory(raw, output, weeks=[1], target_policy='receiver_and_defenders',
                                    validation_game_ids=RESERVED)


def test_builder_no_download_and_unsupported_edition_rejected_before_files(tmp_path):
    with pytest.raises(FileNotFoundError, match='no download'):
        build_historical_directory(tmp_path, tmp_path / 'absent', weeks=[1],
                                    target_policy='receiver_and_defenders', validation_game_ids=RESERVED)
    with pytest.raises(ValueError, match='imputation unresolved'):
        build_historical_directory(tmp_path, tmp_path / 'absent', weeks=[1],
                                    target_policy='receiver_and_defenders', validation_game_ids=RESERVED,
                                    source_edition='nfl-big-data-bowl-2023')


@pytest.mark.parametrize('rows', [[[2023122800, 138]], [{'game_id': '2023122800', 'play_id': '138'}]])
def test_parent_saved_split_formats(rows, tmp_path):
    path = tmp_path / 'split.json'
    path.write_text(json.dumps({'validation': rows}))
    assert validation_games_from_split(path) == RESERVED


def test_cli_build_with_workspace_fixture_only(source, tmp_path):
    raw = tmp_path / 'raw'
    write_fixture(raw, source)
    split = tmp_path / 'split.json'
    split.write_text(json.dumps({'validation': [[2023122800, 138]]}))
    output = tmp_path / 'cli_output'
    root = Path(__file__).resolve().parents[1]
    command = [sys.executable, '-B', str(root / 'scripts/build_historical.py'),
               '--raw-dir', str(raw), '--output', str(output), '--validation-split', str(split),
               '--target-policy', 'all_tracked_players', '--weeks', '1']
    result = subprocess.run(command, text=True, capture_output=True, timeout=30, cwd=root)
    assert result.returncode == 0, result.stderr
    manifest = json.loads((output / 'manifest.json').read_text())
    assert manifest['totals']['outputs'] == 12
    assert manifest['validation_split_sha256'] == hashlib.sha256(split.read_bytes()).hexdigest()
    assert 'historical_week_complete' in result.stdout


def test_shuffled_source_rows_produce_identical_outputs(source):
    expected = build(source)
    source['tracking'] = source['tracking'].sample(frac=1, random_state=73).reset_index(drop=True)
    actual = build(source)
    for name in ('inputs', 'outputs', 'plays', 'exclusions'):
        pd.testing.assert_frame_equal(getattr(actual, name), getattr(expected, name))


@pytest.mark.parametrize('identity', [True, np.bool_(False), GAME + .5, '2018090600.00000001',
                                    np.nan, np.inf, 0, -1, 2**63])
def test_reserved_ids_are_never_silently_coerced(source, identity, tmp_path):
    with pytest.raises(ValueError, match='positive integer'):
        build(source, validation_game_ids=[identity])
    destination = tmp_path / 'invalid'
    with pytest.raises(ValueError, match='positive integer'):
        build_historical_directory(tmp_path, destination, weeks=[1],
                                    target_policy='all_tracked_players', validation_game_ids=[identity])
    assert not destination.exists()


@pytest.mark.parametrize('identity', [True, GAME + .5])
def test_split_parser_uses_the_same_strict_id_policy(identity, tmp_path):
    path = tmp_path / 'split.json'
    path.write_text(json.dumps({'validation': [[identity, 7]]}))
    with pytest.raises(ValueError, match='positive integer'):
        validation_games_from_split(path)


def test_directory_materializes_validation_generator_once_across_weeks(source, tmp_path):
    second_game = 2018091300
    raw = tmp_path / 'raw'
    write_fixture(raw, source)
    second_tracking = source['tracking'].copy()
    second_tracking.gameId = second_game
    second_tracking.to_csv(raw / 'week2.csv', index=False)
    games = pd.concat([source['games'], source['games'].assign(gameId=second_game, week=2)], ignore_index=True)
    games.to_csv(raw / 'games.csv', index=False)
    plays = pd.concat([source['plays'], source['plays'].assign(gameId=second_game)], ignore_index=True)
    plays.to_csv(raw / 'plays.csv', index=False)
    output = tmp_path / 'canonical'
    ids = (value for value in [second_game, 2023122800, second_game])
    manifest = build_historical_directory(raw, output, weeks=[2, 1],
                                          target_policy='receiver_and_defenders', validation_game_ids=ids)
    assert manifest['validation_games_excluded'] == [second_game, 2023122800]
    assert manifest['totals']['plays'] == 1
    exclusions = pd.read_parquet(output / 'week02/exclusions.parquet')
    assert exclusions.game_id.tolist() == [second_game]
    assert exclusions.reason.tolist() == ['reserved_validation_game']


def test_low_level_directory_rejects_workspace_escape_and_symlink(source, tmp_path):
    # Do not create anything outside the workspace, including test fixtures.
    outside = WORKSPACE.parent / 'cpu_historical_forbidden_output'
    assert not outside.exists()
    for destination in (outside, tmp_path / 'escape' / 'output'):
        if destination != outside:
            (tmp_path / 'escape').symlink_to(WORKSPACE.parent, target_is_directory=True)
        with pytest.raises(ValueError, match='inside the project workspace'):
            build_historical_directory(tmp_path, destination, weeks=[1],
                                        target_policy='all_tracked_players', validation_game_ids=RESERVED)
    assert not outside.exists()


def test_equal_snap_and_release_are_invalid_order(source):
    tracking = source['tracking']
    tracking.loc[tracking.event == 'pass_forward', 'event'] = ''
    tracking.loc[(tracking.frameId == 2) & (tracking.team == 'football'), 'event'] = 'pass_forward'
    assert_rejection(source, 'invalid_event_order')


def test_events_only_on_ball_rows_and_missing_ball_nonarrival_frames(source):
    tracking = source['tracking']
    tracking.loc[tracking.team != 'football', 'event'] = ''
    source['tracking'] = tracking[~((tracking.team == 'football') & (tracking.frameId == 3))]
    result = build(source)
    assert result.plays[['snap_frame', 'release_frame', 'arrival_frame']].values.tolist() == [[2, 4, 7]]


def test_ball_player_identity_and_metadata_week_are_validated(source):
    source['tracking'].loc[source['tracking'].team == 'football', 'nflId'] = 10
    assert_rejection(source, 'invalid_ball_identity')
    source['tracking'].loc[source['tracking'].team == 'football', 'nflId'] = np.nan
    source['games']['week'] = 18
    with pytest.raises(ValueError, match='1..17'):
        build(source)


def test_receiver_uses_arrival_not_release_and_qb_is_ineligible(source):
    tracking = source['tracking']
    tracking.loc[(tracking.nflId == 30) & (tracking.frameId == 4), ['x', 'y']] = [51., 20.]
    tracking.loc[(tracking.nflId == 10) & (tracking.frameId == 7), ['x', 'y']] = [51., 20.]
    tracking.loc[(tracking.nflId == 20) & (tracking.frameId == 7), ['x', 'y']] = [50., 20.]
    result = build(source)
    assert result.plays.receiver_id.tolist() == [20]
    assert result.plays.passer_id.tolist() == [10]


@pytest.mark.parametrize('left', [False, True])
def test_cardinal_headings_are_math_angles_once(source, left):
    tracking = source['tracking']
    for identity, angle in zip([10, 20, 30, 40], [0., 90., 180., 270.]):
        tracking.loc[tracking.nflId == identity, ['dir', 'o']] = angle
    tracking['playDirection'] = 'left' if left else 'right'
    result = build(source)
    actual = result.inputs.groupby('nfl_id').dir.first().tolist()
    expected = [270., 180., 90., 0.] if left else [90., 0., 270., 180.]
    assert actual == expected
    arrays = canonical_play_arrays(result.inputs, result.outputs)
    assert arrays['i_data'][:, 0, 4].tolist() == [expected[[10, 20, 30, 40].index(identity)]
                                               for identity in arrays['i_nfl_ids']]


@pytest.mark.parametrize('field,value', [('frame_id', 1.5), ('source_frame_id', 9), ('nfl_id', True)])
def test_canonical_output_clocks_and_ids_cannot_be_reinterpreted(source, field, value):
    result = build(source)
    bad = result.outputs.copy()
    bad[field] = bad[field].astype(object)
    bad.loc[bad.index[0], field] = value
    with pytest.raises(ValueError, match='positive integer|source future clock'):
        canonical_play_arrays(result.inputs, bad)


@pytest.mark.parametrize('field,value', [('player_side', 'Defense'), ('player_position', 'WR'),
                                       ('week', 2), ('source_play_direction', 'left'),
                                       ('player_to_predict', 'False'), ('num_frames_output', 3.5)])
def test_canonical_metadata_and_target_flags_cannot_change(source, field, value):
    result = build(source)
    bad = result.inputs.copy()
    bad[field] = bad[field].astype(object)
    bad.loc[bad.index[0], field] = value
    with pytest.raises(ValueError, match='metadata|booleans|positive integer'):
        canonical_play_arrays(bad, result.outputs)


def test_canonical_array_order_matches_returned_output_rows(source):
    result = build(source)
    shuffled = result.outputs.sample(frac=1, random_state=91).reset_index(drop=True)
    arrays = canonical_play_arrays(result.inputs.sample(frac=1, random_state=12), shuffled)
    np.testing.assert_array_equal(arrays['o_df'].nfl_id, np.repeat(arrays['o_nfl_ids'], 3))
    np.testing.assert_allclose(arrays['o_df'][['x', 'y']], arrays['o_data'].reshape(-1, 2))


def test_float64_labels_survive_parquet_and_float32_conversion_is_explicit(source, tmp_path):
    precise = 50.1234567890123
    source['tracking'].loc[(source['tracking'].nflId == 20) & (source['tracking'].frameId == 5), 'x'] = precise
    raw = tmp_path / 'raw'
    write_fixture(raw, source)
    output = tmp_path / 'canonical'
    manifest = build_historical_directory(raw, output, weeks=[1], target_policy='receiver_and_defenders',
                                          validation_game_ids=RESERVED)
    outputs = pd.read_parquet(output / 'week01/outputs.parquet')
    inputs = pd.read_parquet(output / 'week01/inputs.parquet')
    value = outputs.loc[(outputs.nfl_id == 20) & (outputs.frame_id == 1), 'x'].iloc[0]
    assert abs(value - precise) < 1e-12 and value != float(np.float32(precise))
    assert outputs.x.dtype == np.dtype('float64')
    assert canonical_play_arrays(inputs, outputs)['o_data'].dtype == np.dtype('float32')
    assert manifest['real_historical_source_verified'] is False
    assert 'authenticity unverified' in manifest['source_schema_status']


def test_changed_source_prevents_completion_manifest(source, tmp_path, monkeypatch):
    import nfl_historical
    raw = tmp_path / 'raw'
    write_fixture(raw, source)
    original = nfl_historical.build_historical_tables
    def changed(*args, **kwargs):
        result = original(*args, **kwargs)
        with (raw / 'players.csv').open('a') as stream:
            stream.write('\n')
        return result
    monkeypatch.setattr(nfl_historical, 'build_historical_tables', changed)
    output = tmp_path / 'canonical'
    with pytest.raises(ValueError, match='source changed'):
        build_historical_directory(raw, output, weeks=[1], target_policy='receiver_and_defenders',
                                    validation_game_ids=RESERVED)
    assert (output / 'week01/exclusions.parquet').exists()
    assert not (output / 'manifest.json').exists()


@pytest.mark.parametrize('mutation', ['split_changed', 'split_disagrees'])
def test_split_provenance_cannot_disagree_with_guard(source, tmp_path, monkeypatch, mutation):
    import nfl_historical
    raw = tmp_path / 'raw'
    write_fixture(raw, source)
    split = tmp_path / 'split.json'
    split.write_text(json.dumps({'validation': [[2023122800, 138]]}))
    original = nfl_historical.build_historical_tables
    if mutation == 'split_changed':
        def changed(*args, **kwargs):
            result = original(*args, **kwargs)
            split.write_text(json.dumps({'validation': [[GAME, 7]]}))
            return result
        monkeypatch.setattr(nfl_historical, 'build_historical_tables', changed)
    else:
        split.write_text(json.dumps({'validation': [[GAME, 7]]}))
    output = tmp_path / 'canonical'
    with pytest.raises(ValueError, match='Validation split'):
        build_historical_directory(raw, output, weeks=[1], target_policy='receiver_and_defenders',
                                    validation_game_ids=RESERVED, validation_split_path=split)
    assert not (output / 'manifest.json').exists()


def test_metadata_changed_while_parsing_is_detected(source, tmp_path, monkeypatch):
    import nfl_historical
    raw = tmp_path / 'raw'
    write_fixture(raw, source)
    original = pd.read_csv
    def changed(path, *args, **kwargs):
        result = original(path, *args, **kwargs)
        if Path(path).name == 'players.csv':
            with Path(path).open('a') as stream:
                stream.write('\n')
        return result
    monkeypatch.setattr(nfl_historical.pd, 'read_csv', changed)
    output = tmp_path / 'canonical'
    with pytest.raises(ValueError, match='source changed'):
        build_historical_directory(raw, output, weeks=[1], target_policy='receiver_and_defenders',
                                    validation_game_ids=RESERVED)
    assert not (output / 'manifest.json').exists()


def test_duplicate_csv_header_is_rejected_before_pandas_mangles_it(source, tmp_path):
    raw = tmp_path / 'raw'
    write_fixture(raw, source)
    path = raw / 'players.csv'
    path.write_text('nflId,position,position\n10,QB,QB\n')
    output = tmp_path / 'canonical'
    with pytest.raises(ValueError, match='duplicate column'):
        build_historical_directory(raw, output, weeks=[1], target_policy='all_tracked_players',
                                    validation_game_ids=RESERVED)
    assert not output.exists()


def test_already_canonical_source_is_rejected_in_memory_and_directory(source, tmp_path):
    source['tracking']['coordinate_system'] = COORDINATE_SYSTEM
    with pytest.raises(ValueError, match='angle conversion again'):
        build(source)
    raw = tmp_path / 'raw'
    write_fixture(raw, source)
    with pytest.raises(ValueError, match='canonical coordinate_system'):
        build_historical_directory(raw, tmp_path / 'canonical', weeks=[1],
                                    target_policy='all_tracked_players', validation_game_ids=RESERVED)


@pytest.mark.parametrize('issue,reason', [('unknown_team', 'invalid_team'),
                                        ('changing_team', 'changing_player_team'),
                                        ('missing_player', 'invalid_roster'),
                                        ('missing_game', 'missing_play_or_game_metadata'),
                                        ('missing_play', 'missing_play_or_game_metadata'),
                                        ('same_teams', 'invalid_possession')])
def test_roster_and_game_metadata_counterexamples(source, issue, reason):
    if issue == 'unknown_team':
        source['tracking'].loc[source['tracking'].nflId == 40, 'team'] = 'unresolved'
    elif issue == 'changing_team':
        source['tracking'].loc[(source['tracking'].nflId == 40) & (source['tracking'].frameId == 5), 'team'] = 'home'
    elif issue == 'missing_player':
        source['players'] = source['players'][source['players'].nflId != 40]
    elif issue == 'missing_game':
        source['games'] = source['games'].iloc[:0]
    elif issue == 'missing_play':
        source['plays'] = source['plays'].iloc[:0]
    else:
        source['games']['visitorTeamAbbr'] = 'PHI'
    assert_rejection(source, reason)


@pytest.mark.parametrize('direction', [None, 'unresolved', 'left'])
def test_missing_or_inconsistent_direction_is_not_inferred(source, direction):
    source['tracking'].loc[source['tracking'].index[0], 'playDirection'] = direction
    assert_rejection(source, 'invalid_play_direction')


@pytest.mark.parametrize('issue', ['wrong_week', 'duplicate_play'])
def test_weekly_metadata_and_duplicate_keys_prevent_manifest(source, tmp_path, issue):
    raw = tmp_path / 'raw'
    write_fixture(raw, source)
    if issue == 'wrong_week':
        source['games'].assign(week=2).to_csv(raw / 'games.csv', index=False)
        weeks = [1]
    else:
        source['tracking'].to_csv(raw / 'week2.csv', index=False)
        weeks = [1, 2]
    output = tmp_path / 'canonical'
    with pytest.raises(ValueError, match='week disagrees|duplicated across weekly'):
        build_historical_directory(raw, output, weeks=weeks, target_policy='all_tracked_players',
                                    validation_game_ids=RESERVED)
    assert not (output / 'manifest.json').exists()
