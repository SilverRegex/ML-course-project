"""Measure where fixed-pass errors occur; never fit or select a model on these rows."""
import argparse
import json
import math
from pathlib import Path

import pandas as pd

from analyze_leading import PROJECT, align_predictions, digest, load_truth, pooled_rmse, squared_errors


def measure(predictions):
    snapshot = PROJECT / 'research/discovery_remote_20261127/fixed_pass_20261127T140856Z.json'
    snapshot_bytes = snapshot.read_bytes()
    verified = json.loads(snapshot_bytes)
    truth, provenance = load_truth(PROJECT / 'data/cache/leading_reference/data.pkl')
    if (len(truth) != 62758 or truth.game_id.nunique() != 32 or set(truth.week) != {17, 18}
            or set(truth.player_role) != {'Defensive Coverage', 'Targeted Receiver'}):
        raise ValueError('Unexpected development universe')
    models = {}
    for model in ('champion_temporal_huber', 'champion_gaussian', 'early_interaction'):
        path = predictions / model / 'evaluation/final_predictions.parquet'
        expected = verified['jobs'][model]
        checksum = digest(path.read_bytes())
        if checksum != expected['prediction_sha256']:
            raise ValueError(f'{model}: not the independently replayed fixed-pass predictions')
        _, residuals, _ = align_predictions(truth, pd.read_parquet(path), model)
        errors = squared_errors(residuals)
        baseline = pooled_rmse(errors)
        if abs(baseline - expected['fixed_pass_rmse_yards']) > 1e-12:
            raise ValueError(f'{model}: raw score differs from replay')
        rows = []
        for (role, late), indices in truth.groupby(['player_role', truth.frame_id.gt(10)]).indices.items():
            sub = errors[indices]
            rows.append({'role': role, 'after_one_second': bool(late), 'rows': len(sub),
                         'row_share': len(sub) / len(truth), 'rmse_yards': pooled_rmse(sub),
                         'squared_error_sum': float(sub.sum()), 'total_squared_error_share': float(sub.sum()/errors.sum())})
        covered = sum(row['rows'] for row in rows)
        covered_error = sum(row['squared_error_sum'] for row in rows)
        if covered != len(truth) or not math.isclose(covered_error, errors.sum(), rel_tol=1e-13):
            raise ValueError('Slices must exactly partition the scored rows and their pooled squared error')
        models[model] = {'rmse_yards': baseline, 'prediction_sha256': checksum, 'slices': rows}
    champion = models['champion_temporal_huber']
    late = next(x for x in champion['slices'] if x['after_one_second'] and x['role'] == 'Defensive Coverage')
    screen = verified['fixed_pass_comparison']['practical_gain_yards']
    score = champion['rmse_yards']
    fraction = (1 - ((score - screen) / score)**2) / late['total_squared_error_share']
    return {'conditions': verified['conditions'], 'plan_id': verified['plan_id'], 'score_snapshot_sha256': digest(snapshot_bytes),
            'raw_target_files': provenance['raw_target_files'], 'role_cache_sha256': provenance['cache_sha256'],
            'models': models, 'gain_target_yards': screen,
            'required_fractional_sse_reduction_in_late_defenders_if_all_other_errors_unchanged': fraction,
            'interpretation': 'Descriptive error concentration and arithmetic budget; no estimate of reducible error.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('predictions', type=Path, help='Local copy of the final replay tree (model/evaluation/final_predictions.parquet)')
    print(json.dumps(measure(parser.parse_args().predictions), indent=2, allow_nan=False))
