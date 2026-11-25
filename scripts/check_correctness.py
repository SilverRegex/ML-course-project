"""Validate corrected caches and serving on real data.

Run from the repository root after scripts/build_cache.py. The default trains
a small seeded model. With --full, validate the saved full baseline on every
validation row and every mock-test request.
Artifacts and the verification log stay in out/correctness/ and logs/correctness/.
"""

import argparse
import hashlib
import importlib.metadata
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import numpy as np
import pandas as pd
import xgboost as xgb

import nfl_data as nd
import nfl_eval as ne
import nfl_feats as nf
import nfl_predict as npd
import nfl_xgb as nx


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full', action='store_true', help='Verify the saved full-data baseline')
    args = parser.parse_args()
    destination = Path('out/correctness/full' if args.full else 'out/correctness')
    destination.mkdir(parents=True, exist_ok=True)
    train = pd.read_parquet('data/cache/targets_train.parquet')
    validation = pd.read_parquet('data/cache/targets_val.parquet')
    train_features = pd.read_parquet('data/cache/feats_train.parquet')
    val_features = pd.read_parquet('data/cache/feats_val.parquet')
    output = pd.read_parquet('data/clean/output.parquet')
    coverage = nd.validate_target_coverage(
        pd.concat([train_features, val_features], ignore_index=True), output)
    print('Full-season future coverage', coverage, flush=True)

    matrix, cats = nx.design_matrix(train)
    val_matrix, _ = nx.design_matrix(validation, cats=cats)
    for category in nx.CATS:
        expected = pd.Categorical(validation[category], categories=cats[category]).codes
        require(np.array_equal(val_matrix[category].to_numpy(), expected),
                f'Validation category mapping mismatch for {category}')
    print('Training vocabulary reused for all validation categories', flush=True)

    models = {}
    if args.full:
        training_record = json.loads(Path('out/baseline_xgb.json').read_text())['training']
        train_plays = train[nd.PLAYER_KEY[:2]].drop_duplicates()
        val_plays = validation[nd.PLAYER_KEY[:2]].drop_duplicates()
        sampled_train, sampled_val = train, validation
        sample_matrix = val_matrix
        params = training_record['parameters']
        model_directory = Path('out')
        for axis in ('x', 'y'):
            models[axis] = xgb.Booster(params={'nthread': 4})
            models[axis].load_model(model_directory / f'xgb_{axis}.json')
        require(nx.categories_from_models(models) == cats,
                'Saved full models disagree with the training category vocabulary')
        print('Full-data coordinate models reloaded', flush=True)
    else:
        # Select complete plays so each sample retains its forecast coverage.
        train_plays = train[nd.PLAYER_KEY[:2]].drop_duplicates().sample(n=64, random_state=0)
        val_plays = validation[nd.PLAYER_KEY[:2]].drop_duplicates().sample(n=16, random_state=0)
        sampled_train = train.merge(train_plays, on=nd.PLAYER_KEY[:2], validate='many_to_one')
        sampled_val = validation.merge(val_plays, on=nd.PLAYER_KEY[:2], validate='many_to_one')
        train_matrix, _ = nx.design_matrix(sampled_train, cats=cats)
        sample_matrix, _ = nx.design_matrix(sampled_val, cats=cats)
        params = dict(max_depth=4, eta=0.1, tree_method='hist', objective='reg:squarederror',
                      nthread=4, seed=0, min_child_weight=4)
        model_directory = destination
        for axis in ('x', 'y'):
            dtrain = xgb.DMatrix(train_matrix, label=(sampled_train[axis] - sampled_train['cv_' + axis]))
            dval = xgb.DMatrix(sample_matrix, label=(sampled_val[axis] - sampled_val['cv_' + axis]))
            model = xgb.train(params, dtrain, num_boost_round=24, evals=[(dval, 'val')],
                              early_stopping_rounds=4, verbose_eval=False)
            nx.attach_model_metadata(model, cats)
            path = model_directory / f'xgb_{axis}.json'
            model.save_model(path)
            loaded = xgb.Booster(params={'nthread': 4})
            loaded.load_model(path)
            require(np.array_equal(nx.predict_residual(model, sample_matrix),
                                   nx.predict_residual(loaded, sample_matrix)),
                    f'Model serialization changed {axis} predictions')
            models[axis] = loaded
        print('Seeded CPU verification models trained and reloaded', flush=True)

    requests = sampled_val[nd.FRAME_KEY].copy()
    requests.insert(0, 'id', np.arange(len(requests)))
    served = npd.predict_xgb(val_features, requests, models)
    for axis in ('x', 'y'):
        expected = sampled_val['cv_' + axis].to_numpy(np.float32) + nx.predict_residual(models[axis], sample_matrix)
        require(np.array_equal(served[axis].to_numpy(), expected),
                f'Training and inference disagree for {axis}')
    if args.full:
        saved = pd.read_parquet('out/xgb_val_preds.parquet')
        nd.validate_frame_keys(saved)
        aligned = sampled_val[nd.FRAME_KEY].merge(saved, on=nd.FRAME_KEY, how='outer',
                                                 sort=False, indicator=True, validate='one_to_one')
        require(aligned['_merge'].eq('both').all(), 'Saved full predictions have different forecast keys')
        for column in ('x', 'y', 'cv_x', 'cv_y'):
            require(np.array_equal(aligned[column].to_numpy(), sampled_val[column].to_numpy()),
                    f'Saved full predictions have different {column} targets')
        for axis in ('x', 'y'):
            require(np.array_equal(served[axis].to_numpy(), aligned['xgb_' + axis].to_numpy()),
                    f'Full serving disagrees with saved {axis} validation predictions')
        print('All saved validation predictions match reloaded-model serving exactly', flush=True)
    sample_rmse_cv = ne.rmse(sampled_val.cv_x, sampled_val.cv_y, sampled_val.x, sampled_val.y)
    sample_rmse_xgb = ne.rmse(served.x, served.y, sampled_val.x, sampled_val.y)
    sample_metrics = {
        'rmse_cv_yards': sample_rmse_cv,
        'rmse_xgb_yards': sample_rmse_xgb,
        'relative_rmse_reduction': 1 - sample_rmse_xgb / sample_rmse_cv,
        'best_iteration': {axis: int(models[axis].best_iteration) for axis in ('x', 'y')},
    }
    print('Sample validation metrics', sample_metrics, flush=True)

    test = pd.read_csv('data/raw/test_input.csv')
    test['week'] = -1
    for column in ['x', 'y', 's', 'a', 'dir', 'o', 'ball_land_x', 'ball_land_y']:
        test[column] = test[column].astype(np.float32)
    height = test.player_height.str.split('-', n=1, expand=True).astype(float)
    test['height_in'] = (height[0] * 12 + height[1]).astype(np.float32)
    test['weight_lb'] = test.player_weight.astype(np.float32)
    test['age_days'] = (pd.to_datetime(test.game_id.astype(str).str[:8], format='%Y%m%d')
                        - pd.to_datetime(test.player_birth_date)).dt.days.astype(np.float32)
    test_features = nd.build_split(test)
    test_requests = pd.read_csv('data/raw/test.csv')
    whole = npd.predict_xgb(test_features, test_requests, models)
    parts = []
    for (game, play), request in test_requests.groupby(['game_id', 'play_id'], sort=False):
        features = test_features[(test_features.game_id == game) & (test_features.play_id == play)]
        parts.append(npd.predict_xgb(features, request, models))
    batched = pd.concat(parts, ignore_index=True).set_index('id').loc[whole.id].reset_index()
    pd.testing.assert_frame_equal(whole, batched)
    cv = npd.predict_cv(test_features, test_requests)
    require(len(cv) == len(whole) == len(test_requests), 'Mock submissions lost requests')
    for name, frame in [('cv', cv), ('xgb', whole)]:
        submission = frame.drop(columns='id')
        require(list(submission) == ['x', 'y'], 'Unexpected mock submission columns')
        require(np.isfinite(submission.to_numpy()).all(), 'Non-finite mock submission')
        submission.to_csv(destination / f'submission_{name}.csv', index=False)
    print('All mock-test rows agree between whole-set and per-play inference', flush=True)

    errors = json.loads(Path('out/error_analysis.json').read_text())
    time_rows = sum(bucket['n'] for bucket in errors['elapsed_s'].values())
    require(time_rows == len(validation), 'Elapsed-time analysis omits validation rows')
    conditions = dict(train_weeks=list(range(1, 17)), validation_weeks=[17, 18],
                      seed=0, sampled_train_plays=len(train_plays), sampled_val_plays=len(val_plays),
                      sampled_train_rows=len(sampled_train), sampled_val_rows=len(sampled_val),
                      category_vocabulary='All training rows from weeks 1 through 16',
                      max_rounds=24, early_stopping_rounds=4, parameters=params)
    if args.full:
        conditions = training_record
    source_files = sorted(list(Path('src').glob('*.py')) + list(Path('scripts').glob('*.py')))
    result = dict(
        git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        source_sha256={str(path): file_hash(path) for path in source_files},
        input_parquet_sha256=file_hash('data/clean/input.parquet'),
        output_parquet_sha256=file_hash('data/clean/output.parquet'),
        source_manifest_sha256=file_hash('data/source_manifest.json'),
        python=sys.version,
        dependencies={name: importlib.metadata.version(name)
                      for name in ('numpy', 'pandas', 'pyarrow', 'xgboost-cpu')},
        feature_version=nf.FEATURE_VERSION,
        coverage=coverage,
        train_rows=len(train), validation_rows=len(validation),
        conditions=conditions,
        sample_metrics=sample_metrics,
        model_sha256={axis: file_hash(model_directory / f'xgb_{axis}.json') for axis in models},
        training_serving_predictions_identical=True,
        serialization_predictions_identical=True,
        mock_test=dict(rows=len(test_requests), plays=len(parts), finite=True,
                       whole_set_equals_per_play=True),
        elapsed_time_rows=time_rows,
    )
    if args.full:
        result['full_validation_metrics'] = result.pop('sample_metrics')
        result['validation_prediction_sha256'] = file_hash('out/xgb_val_preds.parquet')
        result['conditions']['train_plays'] = len(train_plays)
        result['conditions']['validation_plays'] = len(val_plays)
    else:
        result['sampled_train_play_keys'] = train_plays.to_dict('records')
        result['sampled_validation_play_keys'] = val_plays.to_dict('records')
    (destination / 'verification.json').write_text(json.dumps(result, indent=2) + '\n')
    metrics_key = 'full_validation_metrics' if args.full else 'sample_metrics'
    print(json.dumps({k: result[k] for k in ('coverage', 'conditions', metrics_key, 'mock_test', 'elapsed_time_rows')},
                     indent=2), flush=True)


if __name__ == '__main__':
    main()
