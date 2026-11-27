"""Test a fixed half-second velocity correction on archived champion predictions, CPU only."""
import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_leading import (KEYS, align_predictions, load_truth, normalize_keys, paired_game_bootstrap,
                             pooled_rmse, squared_errors)

ROOT = Path(__file__).resolve().parents[1]
PLAYER = KEYS[:3]
CACHE = ROOT / 'data/cache/leading_reference/data.pkl'
REFERENCES = {'temporal_huber': ('top_places_round_20261125', 'champion_physical_huber_seed0'),
              'gaussian_with_motion_auxiliaries': ('leading_round_20261125', 'champion_common_seed0')}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def correct(predictions, inputs):
    """All positions in the original field coordinates. Use no future ground truth."""
    source = normalize_keys(predictions[KEYS + ['pred_x', 'pred_y']], 'predicted future')
    last = normalize_keys(inputs[PLAYER + ['x', 'y', 's', 'dir', 'num_frames_output']], 'last input', PLAYER)
    if not source[PLAYER].drop_duplicates().reset_index(drop=True).equals(last[PLAYER]):
        raise ValueError('Prediction/input player sets differ')
    rows = source.merge(last, on=PLAYER, validate='many_to_one', sort=False)
    group = rows.groupby(PLAYER, sort=False)
    if (not np.array_equal(rows.frame_id, group.cumcount() + 1)
            or not np.array_equal(rows.num_frames_output, group.frame_id.transform('size'))):
        raise ValueError('Request horizon or frame order mismatch')
    xy = rows[['pred_x', 'pred_y']].to_numpy(np.float64)
    anchor = rows[['x', 'y']].to_numpy(np.float64)
    first = group[['pred_x', 'pred_y']].transform('first').to_numpy(np.float64)
    direction = np.deg2rad(rows.dir.to_numpy(np.float64))  # Raw NFL degrees, clockwise from +y.
    velocity = rows.s.to_numpy(np.float64)[:, None] * np.column_stack((np.sin(direction), np.cos(direction)))
    if not all(np.isfinite(x).all() for x in (xy, anchor, velocity)) or (rows.s < 0).any():
        raise ValueError('Invalid forecast or boundary motion')
    dt, duration = .1, .5
    time = rows.frame_id.to_numpy(np.float64) * dt
    weight = time * np.maximum(1. - time / duration, 0.)**2
    # This compact cubic has derivative 1 at zero; value and derivative 0 at duration.
    corrected = xy + weight[:, None] * (velocity - (first - anchor) / dt)
    return source.assign(pred_x=corrected[:, 0], pred_y=corrected[:, 1])


def run():
    truth, provenance = load_truth(CACHE)
    if len(truth) != 62758 or truth.game_id.nunique() != 32:
        raise ValueError('Unexpected development universe')
    manifest = json.loads(CACHE.with_name('manifest.json').read_text())
    hashes = {r['path']: r['sha256'] for r in manifest['dataset_files']}
    raw, input_hashes = [], {}
    for week in (17, 18):
        name = f'data/raw/train/input_2023_w{week:02}.csv'
        payload = (ROOT / name).read_bytes()
        if sha(payload) != hashes[name]:
            raise ValueError('Changed raw tracking source: ' + name)
        input_hashes[name] = sha(payload)
        data = pd.read_csv(io.BytesIO(payload), usecols=KEYS + ['player_to_predict', 'x', 'y', 's', 'dir', 'num_frames_output'])
        data = data.loc[data.player_to_predict].copy()
        if data.duplicated(KEYS).any():
            raise ValueError('Duplicate historical tracking keys')
        raw.append(data.loc[data.groupby(PLAYER).frame_id.idxmax()])
    inputs = pd.concat(raw, ignore_index=True)
    reports = {}
    for name, (family, job) in REFERENCES.items():
        d = ROOT / 'out/neural' / family / 'runs' / job
        payload = (d / 'validation_predictions.parquet').read_bytes()
        result = json.loads((d / 'result.json').read_text())
        if sha(payload) != result['prediction_sha256']:
            raise ValueError('Forecast artifact changed')
        frame = pd.read_parquet(io.BytesIO(payload))
        _, residual, _ = align_predictions(truth, frame, name)
        adjusted = correct(frame[KEYS + ['pred_x', 'pred_y']], inputs)
        if not adjusted[KEYS].equals(truth[KEYS]):
            raise ValueError('Corrected forecast lost or reordered a key')
        e0 = squared_errors(residual)
        e1 = squared_errors(adjusted[['pred_x', 'pred_y']].to_numpy() - truth[['x','y']].to_numpy())
        if abs(pooled_rmse(e0) - result['best_rmse_yards']) > 1e-12:
            raise ValueError('Baseline RMSE not reproduced')
        early = truth.frame_id < 5
        if not np.array_equal(e0[~early], e1[~early]):
            raise ValueError('Correction changed a later frame')
        reports[name] = {'source_prediction_sha256': sha(payload), 'selected_pass': result['best_pass'],
                         'baseline_rmse': pooled_rmse(e0), 'corrected_rmse': pooled_rmse(e1),
                         'early_baseline_rmse': pooled_rmse(e0[early]), 'early_corrected_rmse': pooled_rmse(e1[early]),
                         'early_rows': int(early.sum()), **paired_game_bootstrap(e1, e0, truth.game_id, resamples=2000, seed=0)}
    return {'protocol': 'Observed velocity minus first predicted secant, multiplied by t * max(1-t/0.5,0)^2. No fitted parameters.',
            'conditions': 'Saved seed-0 champion runs; weeks 1-16 train / 17-18 development, batch 64, 120 passes. Best development checkpoints, old normalization.',
            'validation_rows': len(truth), 'validation_players_across_plays': len(inputs), 'input_sha256': input_hashes,
            'raw_truth': provenance['raw_target_files'], 'cache_sha256': provenance['cache_sha256'], 'results': reports}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True, type=Path)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    evidence = run()
    with args.output.open('x') as f:
        json.dump(evidence, f, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps(evidence['results'], indent=2))
