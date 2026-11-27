"""Screen fixed-budget discovery single models against both replayed champion references."""
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_leading import KEYS, normalize_keys, paired_game_bootstrap, pooled_rmse, squared_errors

BASELINES = ('champion_temporal_huber', 'champion_gaussian')
PRACTICAL_GAIN = .005


def errors(frame, truth, label):
    frame = normalize_keys(frame, label)
    if not frame[KEYS].equals(truth[KEYS]):
        raise ValueError('Final prediction keys differ: ' + label)
    y = frame[['x', 'y']].to_numpy(np.float64)
    if not np.array_equal(y, truth[['x', 'y']].to_numpy(np.float64)):
        raise ValueError('Final prediction labels differ: ' + label)
    return squared_errors(frame[['pred_x', 'pred_y']].to_numpy(np.float64) - y)


def compare(frames, candidates, *, require_full=True):
    if not all(n in frames for n in BASELINES):
        raise ValueError('Both fixed-budget champion references are required')
    if len(set(candidates)) != len(candidates) or set(candidates) & set(BASELINES):
        raise ValueError('Duplicate candidate or overlapping baseline names')
    truth = normalize_keys(frames[BASELINES[0]], BASELINES[0])[KEYS + ['x', 'y']]
    if require_full and (len(truth) != 62758 or truth.game_id.nunique() != 32
                         or len(truth[KEYS[:2]].drop_duplicates()) != 1559):
        raise ValueError('Unexpected full development universe')
    references = {n: errors(frames[n], truth, n) for n in BASELINES}
    ref_rmse = {n: pooled_rmse(v) for n, v in references.items()}
    best_reference = min(BASELINES, key=ref_rmse.get)
    out = []
    for n in candidates:
        candidate = errors(frames[n], truth, n)
        pairs = {key: paired_game_bootstrap(candidate, v, truth.game_id, resamples=2000, seed=0)
                 for key, v in references.items()}
        score = pooled_rmse(candidate)
        late = truth.frame_id.to_numpy() > 10
        out.append({'candidate': n, 'rmse_yards': score, 'after_one_second_rmse': pooled_rmse(candidate[late]) if late.any() else None,
                    'comparisons': pairs, 'meets_practical_screen': ref_rmse[best_reference] - score >= PRACTICAL_GAIN})
    # Promote at most two after all candidates have been scored. Interim ordering is descriptive.
    out.sort(key=lambda x: (x['rmse_yards'], x['candidate']))
    return {'reference_rmse': ref_rmse, 'stronger_reference': best_reference, 'practical_gain_yards': PRACTICAL_GAIN,
            'criterion': 'Fixed pass 120, full pooled coordinate RMSE. Positive paired difference favors candidate. '
                         'Intervals condition on a single seed and are not adjusted for the 16-way search.', 'candidates': out}


def read_verified_comparison(root, verified, all_jobs):
    if not set(BASELINES) <= set(verified):
        return {'waiting_for_both_champion_replays': True, 'shortlist': []}
    frames = {n: pd.read_parquet(Path(root) / n / 'evaluation/final_predictions.parquet') for n in sorted(verified)}
    result = compare(frames, [n for n in all_jobs if n in verified and n not in BASELINES])
    complete = set(verified) == set(all_jobs)
    result.update(all_replays_verified=complete, shortlist=[r['candidate'] for r in result['candidates']
                                                          if r['meets_practical_screen']][:2] if complete else [])
    return result
