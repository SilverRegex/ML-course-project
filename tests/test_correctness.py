"""Regression checks for the data, features, category encoding and serving bugs."""

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

import ablation_xgb
import error_analysis
import nfl_data as nd
import nfl_feats as nf
import nfl_predict as npd
import nfl_xgb as nx


@pytest.fixture
def history():
    rows = []
    players = [
        (1001, 'Offense', 'Targeted Receiver', 'WR', True, 0.0),
        (1002, 'Offense', 'Passer', 'QB', False, 3.0),
        (1003, 'Defense', 'Defensive Coverage', 'CB', True, 6.0),
        (1004, 'Defense', 'Defensive Coverage', 'SS', False, 9.0),
    ]
    for player, side, role, position, predicted, offset in players:
        for frame in range(1, 26):
            rows.append(dict(
                game_id=2023122400, play_id=1, nfl_id=player, frame_id=frame,
                x=20.0 + 0.2 * frame + offset, y=15.0 + offset, s=2.0,
                a=0.0, dir=90.0, o=90.0, player_to_predict=predicted,
                player_side=side, player_role=role, player_position=position,
                play_direction='right', absolute_yardline_number=20,
                ball_land_x=30.0, ball_land_y=15.0, num_frames_output=3,
                height_in=72.0, weight_lb=200.0, age_days=9000.0, week=16,
            ))
    return pd.DataFrame(rows)


@pytest.fixture
def features(history):
    return nd.build_split(history)


@pytest.fixture
def targets(features):
    future = nd.future_keys(features)
    release = features[nd.PLAYER_KEY + ['x', 'y']]
    result = future.merge(release, on=nd.PLAYER_KEY, validate='many_to_one')
    result['x'] += 0.2 * result.frame_id
    return result


@pytest.fixture
def training_rows(features, targets):
    return nd.build_targets(features, targets)


@pytest.mark.parametrize('window', [5, 10, 20])
def test_history_has_exact_window_and_within_window_path(features, window):
    row = features.iloc[0]
    assert row[f'n_{window}'] == window
    assert row[f'path_{window}'] == pytest.approx(0.2 * (window - 1))
    assert row[f'dx_net_{window}'] == pytest.approx(row[f'path_{window}'])
    assert row[f'straight_{window}'] == pytest.approx(1.0)


def test_history_direction_uses_circular_dispersion(history):
    history['dir'] = np.where(history.frame_id % 2, 359.0, 1.0)
    row = nf.build_play_frame(history).iloc[0]
    assert 0.9 < row.dir_std_5 < 1.1
    history['dir'] = np.where(history.frame_id % 2, 0.0, 180.0)
    row = nf.build_play_frame(history).iloc[0]
    assert np.isfinite(row.dir_std_10)
    assert row.dir_std_10 > 100


def test_single_observation_has_zero_path_and_direction_dispersion(history):
    row = nf.build_play_frame(history[history.frame_id == 25]).iloc[0]
    assert row.n_5 == 1
    assert row.path_5 == 0
    assert row.dir_std_5 == pytest.approx(0)
    assert np.isnan(row.straight_5)


@pytest.mark.parametrize('problem', ['duplicate', 'null_key', 'different_release',
                                    'changing_horizon', 'nonfinite', 'fractional_frame'])
def test_invalid_history_is_rejected(history, problem):
    if problem == 'duplicate':
        history = pd.concat([history, history.iloc[:1]], ignore_index=True)
    elif problem == 'null_key':
        history.loc[0, 'nfl_id'] = np.nan
    elif problem == 'different_release':
        history = history[~((history.nfl_id == 1001) & (history.frame_id == 25))]
    elif problem == 'changing_horizon':
        history.loc[0, 'num_frames_output'] = 4
    elif problem == 'nonfinite':
        history.loc[0, 'x'] = np.inf
    else:
        history['frame_id'] = history.frame_id.astype(float)
        history.loc[0, 'frame_id'] = 1.5
    with pytest.raises(ValueError):
        nf.build_play_frame(history)


def test_category_mapping_is_reused_for_subset_batches(training_rows):
    matrix, cats = nx.design_matrix(training_rows)
    receiver = training_rows[training_rows.player_role == 'Targeted Receiver']
    batch, _ = nx.design_matrix(receiver, cats=cats)
    pd.testing.assert_frame_equal(batch, matrix.loc[receiver.index])
    assert batch.player_side.eq(1).all()
    unseen, _ = nx.design_matrix(receiver.assign(player_position='unseen'), cats=cats)
    assert unseen.player_position.eq(-1).all()
    with pytest.raises(ValueError, match='raw labels'):
        nx.align_cats(matrix.copy(), cats)


def test_category_codes_do_not_overflow_int8(training_rows):
    cats = {c: ['unused'] for c in nx.CATS}
    cats['player_position'] = [f'position_{i}' for i in range(130)] + ['WR', 'CB']
    matrix, _ = nx.design_matrix(training_rows, cats=cats)
    assert set(matrix.player_position) == {130, 131}


def test_stale_feature_cache_is_rejected(training_rows):
    with pytest.raises(ValueError, match='rebuild'):
        nx.design_matrix(training_rows.drop(columns='feature_version'))


def test_targets_use_forecast_clock_and_full_coverage(features, targets):
    result = nd.build_targets(features, targets)
    assert set(result.frame_release) == {25}
    assert set(result.frame_id) == {1, 2, 3}
    assert nd.validate_target_coverage(features, targets) == dict(
        pred_frames_total=6, pred_frames_unmatched=0,
        out_rows_unrequested=0, out_rows_beyond_nfo=0,
    )
    np.testing.assert_allclose(result.cv_x, result.x)
    np.testing.assert_allclose(result.cv_y, result.y)


@pytest.mark.parametrize('problem', ['missing', 'duplicate', 'beyond_horizon',
                                    'orphan_player', 'other_play', 'null_key',
                                    'nonfinite', 'zero_frame', 'fractional_frame'])
def test_invalid_targets_fail_before_join(features, targets, problem):
    if problem == 'missing':
        targets = targets.iloc[:-1]
    elif problem == 'duplicate':
        targets = pd.concat([targets, targets.iloc[:1]], ignore_index=True)
    elif problem == 'beyond_horizon':
        targets.loc[targets.index[-1], 'frame_id'] = 4
    elif problem == 'orphan_player':
        targets = pd.concat([targets, targets.iloc[:1].assign(nfl_id=9999)], ignore_index=True)
    elif problem == 'other_play':
        targets = pd.concat([targets, targets.iloc[:1].assign(play_id=2)], ignore_index=True)
    elif problem == 'null_key':
        targets.loc[0, 'nfl_id'] = np.nan
    elif problem == 'nonfinite':
        targets.loc[0, 'x'] = np.nan
    elif problem == 'zero_frame':
        targets.loc[0, 'frame_id'] = 0
    else:
        targets['frame_id'] = targets.frame_id.astype(float)
        targets.loc[0, 'frame_id'] = 1.5
    with pytest.raises(ValueError):
        nd.build_targets(features, targets)


def test_coverage_reports_missing_and_unexpected_keys(features, targets):
    changed = targets.iloc[:-1].copy()
    changed = pd.concat([changed, targets.iloc[:1].assign(nfl_id=9999)], ignore_index=True)
    counts = nd.target_coverage(features, changed)
    assert counts['pred_frames_unmatched'] == 1
    assert counts['out_rows_unrequested'] == 1


@pytest.mark.parametrize('horizon', [0, -1, 1.5, np.nan, np.inf])
def test_invalid_prediction_horizon_is_rejected(features, horizon):
    features['num_frames_output'] = features.num_frames_output.astype(float)
    features.loc[0, 'num_frames_output'] = horizon
    with pytest.raises(ValueError, match='horizons'):
        nd.future_keys(features)


def test_requests_preserve_order_and_support_optional_id(features, targets):
    request = targets[nd.FRAME_KEY].assign(id=np.arange(len(targets)))
    request = request.sample(frac=1, random_state=7)
    result = npd.predict_cv(features, request)
    assert result.id.tolist() == request.id.tolist()
    expected = request.merge(targets, on=nd.FRAME_KEY, sort=False)
    np.testing.assert_allclose(result[['x', 'y']], expected[['x', 'y']])
    coordinates = npd.predict_cv(features, request.drop(columns='id'))
    assert list(coordinates) == ['x', 'y']
    pd.testing.assert_frame_equal(coordinates, result.drop(columns='id'))
    assert list(npd.predict_cv(features, request.iloc[:0])) == ['id', 'x', 'y']


@pytest.mark.parametrize('problem', ['missing_player', 'not_predicted', 'beyond_horizon',
                                    'duplicate_key', 'duplicate_id', 'zero_frame'])
def test_invalid_requests_are_rejected(features, targets, problem):
    request = targets[nd.FRAME_KEY].assign(id=np.arange(len(targets)))
    if problem == 'missing_player':
        request.loc[0, 'nfl_id'] = 9999
    elif problem == 'not_predicted':
        request.loc[0, 'nfl_id'] = 1002
    elif problem == 'beyond_horizon':
        request.loc[0, 'frame_id'] = 4
    elif problem == 'duplicate_key':
        request = pd.concat([request, request.iloc[:1].assign(id=999)], ignore_index=True)
    elif problem == 'duplicate_id':
        request.loc[1, 'id'] = request.loc[0, 'id']
    else:
        request.loc[0, 'frame_id'] = 0
    with pytest.raises(ValueError):
        npd.predict_cv(features, request)


def test_ablation_groups_match_their_labels(training_rows):
    matrix, _ = nx.design_matrix(training_rows)
    columns = list(matrix)
    variants = ablation_xgb.VARIANTS
    no_history = ablation_xgb.columns_for(variants['no_history'], columns)
    short_history = ablation_xgb.columns_for(variants['history_last_frame'], columns)
    no_land = ablation_xgb.columns_for(variants['no_landing_geometry'], columns)
    assert len(columns) == 127
    assert len(no_history) == 94
    assert not set(nx.HIST).intersection(no_history)
    assert len(short_history) == 105
    assert set(nx.HIST).intersection(short_history) == {c for c in nx.HIST if c.endswith('_5')}
    assert len(no_land) == 115
    assert 'reach_at_H' in no_land
    assert not set(nx.LAND).intersection(no_land)


def test_elapsed_seconds_and_bucket_coverage():
    seconds = error_analysis.elapsed_seconds(pd.Series([1, 5, 10, 94]))
    np.testing.assert_allclose(seconds, [0.1, 0.5, 1.0, 9.4])
    buckets = pd.cut(seconds, [0, 0.5, 1, 1.5, 2, 3, 4, np.inf], include_lowest=True)
    assert buckets.notna().all()
    assert buckets.iloc[1] == buckets.iloc[0]


def test_saved_models_keep_categories_and_selected_trees(training_rows, features, targets, tmp_path):
    matrix, cats = nx.design_matrix(training_rows)
    models = {}
    for axis in ('x', 'y'):
        labels = np.arange(len(matrix), dtype=np.float32) + (axis == 'y')
        model = xgb.train(dict(max_depth=2, eta=0.4, nthread=2, tree_method='hist'),
                          xgb.DMatrix(matrix, label=labels), num_boost_round=5)
        model.set_attr(best_iteration='1')
        nx.attach_model_metadata(model, cats)
        path = tmp_path / f'{axis}.json'
        model.save_model(path)
        loaded = xgb.Booster(params={'nthread': 2})
        loaded.load_model(path)
        models[axis] = loaded
        expected = model.predict(xgb.DMatrix(matrix), iteration_range=(0, 2))
        np.testing.assert_array_equal(nx.predict_residual(loaded, matrix), expected)
        assert not np.array_equal(expected, model.predict(xgb.DMatrix(matrix)))
    assert nx.categories_from_models(models) == cats
    request = targets[nd.FRAME_KEY].assign(id=np.arange(len(targets)))
    full = npd.predict_xgb(features, request, models)
    receiver_request = request[request.nfl_id == 1001]
    batch = npd.predict_xgb(features, receiver_request, models)
    pd.testing.assert_frame_equal(batch, full[full.id.isin(receiver_request.id)].reset_index(drop=True))
    models['y'].set_attr(nfl_categories=None)
    with pytest.raises(ValueError, match='retrain'):
        npd.predict_xgb(features, request, models)


def test_coordinate_models_with_different_metadata_are_rejected():
    models = {axis: xgb.Booster() for axis in ('x', 'y')}
    cats = {c: ['first'] for c in nx.CATS}
    nx.attach_model_metadata(models['x'], cats)
    nx.attach_model_metadata(models['y'], dict(cats, player_role=['second']))
    with pytest.raises(ValueError, match='different'):
        nx.categories_from_models(models)


def test_pipeline_entry_points_build_train_save_and_predict(history, tmp_path, monkeypatch):
    import baseline_xgb
    import build_cache
    import predict_test

    monkeypatch.chdir(tmp_path)
    clean = tmp_path / 'data' / 'clean'
    clean.mkdir(parents=True)
    source = tmp_path / 'scripts'
    source.mkdir()
    from pathlib import Path
    (source / 'baseline_xgb.py').write_bytes(Path(baseline_xgb.__file__).read_bytes())
    train = history.copy()
    validation = history.assign(game_id=2023123100, week=17)
    inputs = pd.concat([train, validation], ignore_index=True)
    features = nd.build_split(inputs)
    targets = nd.future_keys(features).merge(
        features[nd.PLAYER_KEY + ['x', 'y']], on=nd.PLAYER_KEY, validate='many_to_one')
    targets['x'] += 0.2 * targets.frame_id + 0.1 * targets.frame_id ** 2
    inputs.to_parquet(clean / 'input.parquet', index=False)
    targets.to_parquet(clean / 'output.parquet', index=False)
    import subprocess
    subprocess.run(['git', 'init', '-q'], check=True)
    subprocess.run(['git', '-c', 'user.name=Test', '-c', 'user.email=test@example.com',
                    'commit', '--allow-empty', '-qm', 'Fixture'], check=True)
    build_cache.main()
    cached_train = pd.read_parquet('data/cache/targets_train.parquet')
    cached_val = pd.read_parquet('data/cache/targets_val.parquet')
    assert len(cached_train) == len(cached_val) == 6
    assert set(cached_train.game_id) == {2023122400}
    assert set(cached_val.game_id) == {2023123100}
    monkeypatch.setattr(baseline_xgb, 'PARAMS', dict(baseline_xgb.PARAMS, nthread=2,
                                                 min_child_weight=1))
    monkeypatch.setattr(baseline_xgb, 'NROUND', 8)
    baseline_xgb.main()
    models = {}
    for axis in ('x', 'y'):
        model = xgb.Booster(params={'nthread': 2})
        model.load_model(f'out/xgb_{axis}.json')
        models[axis] = model
    validation_features = pd.read_parquet('data/cache/feats_val.parquet')
    requests = cached_val[nd.FRAME_KEY]
    served = npd.predict_xgb(validation_features, requests, models)
    saved = pd.read_parquet('out/xgb_val_preds.parquet')
    np.testing.assert_allclose(served[['x', 'y']], saved[['xgb_x', 'xgb_y']])
    raw = tmp_path / 'data' / 'raw'
    raw.mkdir()
    mock_input = history.assign(game_id=2024010100, player_height='6-0',
                                player_weight=200, player_birth_date='2000-01-01')
    mock_input.to_csv(raw / 'test_input.csv', index=False)
    request = nd.future_keys(nd.build_split(mock_input)).sample(frac=1, random_state=7)
    request.insert(0, 'id', np.arange(len(request)))
    request.to_csv(raw / 'test.csv', index=False)
    predict_test.main()
    for name in ('cv', 'xgb'):
        submission = pd.read_csv(f'out/submission_{name}.csv')
        assert list(submission) == ['x', 'y']
        assert len(submission) == len(request)
        assert np.isfinite(submission.to_numpy()).all()
