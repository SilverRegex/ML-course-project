"""Score completed models against identical raw labels and bootstrap whole games."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from summarize_neural import bootstrap_comparisons

ROOT = Path(__file__).resolve().parents[1]
KEYS = ['game_id', 'play_id', 'nfl_id', 'frame_id']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def align(truth, frame, label, prediction_columns=('pred_x', 'pred_y')):
    if frame.duplicated(KEYS).any() or frame[KEYS].isna().any().any():
        raise ValueError(f'{label}: duplicate or null forecast keys')
    for key in KEYS:
        frame[key] = pd.to_numeric(frame[key], errors='raise').astype(np.int64)
    aligned = truth.merge(frame, on=KEYS, how='outer', validate='one_to_one',
                          indicator=True, suffixes=('_raw', ''))
    if aligned['_merge'].ne('both').any():
        raise ValueError(f'{label}: forecast keys differ from complete raw validation')
    target_delta = np.abs(aligned[['x', 'y']].to_numpy(np.float64)
                          - aligned[['x_raw', 'y_raw']].to_numpy(np.float64))
    if not np.isfinite(target_delta).all() or target_delta.max() > 1e-5:
        raise ValueError(f'{label}: target values differ beyond storage roundoff')
    prediction = aligned[list(prediction_columns)].to_numpy(np.float64)
    if not np.isfinite(prediction).all():
        raise ValueError(f'{label}: nonfinite predictions')
    aligned = aligned.sort_values(KEYS).reset_index(drop=True)
    error = aligned[list(prediction_columns)].to_numpy(np.float64) - aligned[['x_raw', 'y_raw']].to_numpy(np.float64)
    return np.square(error).sum(axis=1), float(target_delta.max())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--controlled-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('research/neural_results/reference_comparison.json'))
    args = parser.parse_args()
    reference_result = json.loads((args.reference / 'result.json').read_text())
    weeks = reference_result['conditions']['arguments']['validation_weeks']
    paths = [ROOT / f'data/raw/train/output_2023_w{week:02d}.csv' for week in weeks]
    truth = pd.concat([pd.read_csv(p, usecols=KEYS + ['x', 'y']) for p in paths], ignore_index=True).sort_values(KEYS).reset_index(drop=True)
    if truth.duplicated(KEYS).any():
        raise ValueError('Repeated raw validation keys')
    errors, runs = {}, {}
    files = [('reference', args.reference / 'validation_predictions.csv', reference_result)]
    for p in sorted(args.controlled_root.glob('*/result.json')):
        files.append((p.parent.name, p.parent / 'validation_predictions.parquet', json.loads(p.read_text())))
    for name, path, result in files:
        before = digest(path)
        frame = pd.read_csv(path, float_precision='round_trip') if path.suffix == '.csv' else pd.read_parquet(path)
        errors[name], maxdelta = align(truth, frame, name)
        if before != digest(path):
            raise ValueError(f'Prediction artifact changed during reading: {path}')
        score = float(np.sqrt(errors[name].sum() / (2 * len(truth))))
        if abs(score - result['best_rmse_yards']) > 1e-5:
            raise ValueError(f'{name}: recorded and rescored RMSE differ')
        runs[name] = {'rmse_yards': score, 'recorded_rmse_yards': result['best_rmse_yards'],
                      'best_pass': result.get('best_pass', result.get('best_epoch')),
                      'actual_passes': result.get('actual_passes', result.get('epochs')),
                      'source_conditions': result['conditions'], 'prediction_sha256': before,
                      'maximum_target_storage_difference_yards': maxdelta}
    path = ROOT / 'out/xgb_val_preds.parquet'
    errors['corrected_xgb'], maxdelta = align(truth, pd.read_parquet(path), 'corrected_xgb', ('xgb_x', 'xgb_y'))
    runs['corrected_xgb'] = {'rmse_yards': float(np.sqrt(errors['corrected_xgb'].sum() / (2 * len(truth)))),
                            'source_conditions': json.loads((ROOT / 'out/baseline_xgb.json').read_text()),
                            'prediction_sha256': digest(path),
                            'maximum_target_storage_difference_yards': maxdelta}
    comparisons = bootstrap_comparisons(errors, truth.game_id.to_numpy(), 'reference')
    for name, values in comparisons.items():
        runs[name]['improvement_relative_to_reference'] = values
    result = {'created_at_utc': datetime.now(timezone.utc).isoformat(), 'source_sha256': digest(Path(__file__)),
              'metric': 'Pooled coordinate RMSE in yards against identical raw float64 labels',
              'validation_rows': len(truth), 'validation_games': int(truth.game_id.nunique()),
              'validation_plays': len(truth[['game_id', 'play_id']].drop_duplicates()),
              'raw_target_sha256': {str(p.relative_to(ROOT)): digest(p) for p in paths},
              'bootstrap': {'cluster': 'game_id', 'seed': 0, 'resamples': 2000,
                            'method': 'paired percentile 95% interval'},
              'limitations': ['Validation selected checkpoints; intervals are not independent test results.',
                             'Reference and controlled pipelines differ in scaling, precision, loss weights and EMA timing.',
                             'Single training seed; game bootstrap does not quantify seed variability.'],
              'runs': runs}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    for name, run in runs.items():
        print(name, f"{run['rmse_yards']:.9f}", run['improvement_relative_to_reference'])


if __name__ == '__main__':
    main()
