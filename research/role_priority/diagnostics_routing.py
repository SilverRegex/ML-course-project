"""Score two fixed role switches against raw weeks 17–18, without model fitting."""
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'scripts'))
from analyze_leading import KEYS, align_predictions, normalize_keys, paired_game_bootstrap, pooled_rmse, squared_errors

HUBER, GAUSSIAN = 'champion_temporal_huber', 'champion_gaussian'
ROUTE, REVERSE = 'huber_defenders_gaussian_receivers', 'gaussian_defenders_huber_receivers'
SNAPSHOT = 'research/discovery_remote_20261127/fixed_pass_20261127T140856Z.json'
SNAPSHOT_HASH = 'a8d8d99337332a181937c5beef864449ad45a3eda87f05c39029266831feba09'


def checked_bytes(relative, expected):
    data = (ROOT / relative).read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise ValueError(f'Checksum mismatch: {relative}')
    return data


def read_truth(snapshot):
    manifest = json.loads((ROOT / 'data/cache/leading_reference/manifest.json').read_bytes())
    hashes = {row['path']: row['sha256'] for row in manifest['dataset_files']}
    used = {}
    frames = []
    for week in (17, 18):
        history = f'data/raw/train/input_2023_w{week}.csv'
        output = f'data/raw/train/output_2023_w{week}.csv'
        if hashes[output] != snapshot['raw_csv_sha256'][Path(output).name]:
            raise ValueError('Raw output hash differs between manifests')
        metadata = pd.read_csv(io.BytesIO(checked_bytes(history, hashes[history])),
                               usecols=KEYS[:3] + ['player_to_predict', 'player_role', 'play_direction'])
        # Only input fields available before forecasting determine routing.
        metadata = normalize_keys(metadata.drop_duplicates(), history, KEYS[:3])
        labels = pd.read_csv(io.BytesIO(checked_bytes(output, hashes[output])), float_precision='round_trip')
        joined = labels.merge(metadata, on=KEYS[:3], how='left', validate='many_to_one', indicator=True)
        if not joined['_merge'].eq('both').all() or not joined['player_to_predict'].eq(True).all():
            raise ValueError('Unmatched or unrequested raw target')
        if set(joined.player_role) != {'Targeted Receiver', 'Defensive Coverage'}:
            raise ValueError('Unexpected target role')
        frames.append(joined.assign(week=week))
        used.update({history: hashes[history], output: hashes[output]})
    truth = normalize_keys(pd.concat(frames), 'all raw development labels')
    if (len(truth), truth.game_id.nunique(), len(truth[KEYS[:2]].drop_duplicates())) != (62758, 32, 1559):
        raise ValueError('Unexpected full development key universe')
    return truth, used


def score():
    snapshot = json.loads(checked_bytes(SNAPSHOT, SNAPSHOT_HASH))
    truth, raw_hashes = read_truth(snapshot)
    predictions, scores, hashes = {}, {}, {}
    for model in (HUBER, GAUSSIAN):
        relative = f'runtime/discovery_slices/{model}/evaluation/final_predictions.parquet'
        receipt = snapshot['jobs'][model]
        if receipt['state'] != 'complete' or receipt['pass_number'] != 120:
            raise ValueError(f'Incomplete fixed-pass receipt: {model}')
        stored = pd.read_parquet(io.BytesIO(checked_bytes(relative, receipt['prediction_sha256'])))
        predictions[model], residual, _ = align_predictions(truth, stored, model)
        scores[model] = squared_errors(residual)
        np.testing.assert_allclose(pooled_rmse(scores[model]), receipt['fixed_pass_rmse_yards'], rtol=0, atol=1e-12)
        hashes[relative] = receipt['prediction_sha256']
    defender = truth.player_role.eq('Defensive Coverage').to_numpy()[:, None]
    actual = truth[['x', 'y']].to_numpy(np.float64)
    for name, defense, receiving in ((ROUTE, HUBER, GAUSSIAN), (REVERSE, GAUSSIAN, HUBER)):
        routed = np.where(defender, predictions[defense], predictions[receiving])
        scores[name] = squared_errors(routed - actual)
        np.testing.assert_array_equal(scores[name], np.where(defender[:, 0], scores[defense], scores[receiving]))
    rmse = {model: pooled_rmse(error) for model, error in scores.items()}
    per_game = pd.DataFrame({'game_id': truth.game_id, 'rows': 1, **scores}).groupby('game_id').sum()
    per_game.rename(columns={name: name + '_sse' for name in scores}).to_csv(HERE / 'diagnostics_games.csv', float_format='%.17g')

    comparisons = {}
    pairs = [(candidate, reference) for candidate in (ROUTE, REVERSE) for reference in (HUBER, GAUSSIAN)]
    pairs += [(ROUTE, REVERSE), (HUBER, GAUSSIAN)]
    for candidate, reference in pairs:
        pair = f'{candidate}_vs_{reference}'
        gains = per_game[reference] - per_game[candidate]
        boot = paired_game_bootstrap(scores[candidate], scores[reference], truth.game_id.to_numpy(), resamples=2000, seed=0)
        comparisons[pair] = dict(boot, wins=int(gains.gt(0).sum()), ties=int(gains.eq(0).sum()), losses=int(gains.lt(0).sum()))

    slices = []
    late = truth.frame_id.gt(10).map({True: '11–48', False: '1–10'})
    for (role, horizon), indices in truth.groupby(['player_role', late]).indices.items():
        ss = {model: float(values[indices].sum()) for model, values in scores.items()}
        attribution = {}
        for candidate, reference in pairs:
            # Difference of square roots, allocated additively to disjoint row slices.
            attribution[f'{candidate}_vs_{reference}'] = (ss[reference] - ss[candidate]) / (
                2 * len(truth) * (rmse[reference] + rmse[candidate]))
        slices.append(dict(role=role, future_frames=horizon, rows=len(indices), sse=ss,
                           within_slice_rmse={k: float(np.sqrt(v/(2*len(indices)))) for k,v in ss.items()},
                           pooled_gain_contribution_yards=attribution))
    for name, pair in comparisons.items():
        np.testing.assert_allclose(sum(row['pooled_gain_contribution_yards'][name] for row in slices),
                                   pair['improvement_yards'], rtol=0, atol=1e-14)
    screen = snapshot['fixed_pass_comparison']['practical_gain_yards']
    best = min((HUBER, GAUSSIAN), key=rmse.get)
    gain = rmse[best] - rmse[ROUTE]
    return dict(conditions=snapshot['conditions'], plan_id=snapshot['plan_id'], snapshot_sha256=SNAPSHOT_HASH,
                raw_input_and_label_sha256=raw_hashes, prediction_sha256=hashes,
                keyed_rows=len(truth), games=len(per_game), plays=len(truth[KEYS[:2]].drop_duplicates()),
                known_role='raw input player_role, constant within game/play/player', pooled_coordinate_rmse_yards=rmse,
                paired_whole_game_bootstrap=comparisons, slices=slices, stronger_reference=best,
                practical_gain_target_yards=screen, pooled_rmse_target_yards=rmse[best]-screen,
                gain_over_stronger_reference_yards=gain, fraction_of_target=gain/screen, remaining_gain_yards=screen-gain,
                code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                shared_scoring_sha256=hashlib.sha256((ROOT/'scripts/analyze_leading.py').read_bytes()).hexdigest())


if __name__ == '__main__':
    result = score()
    (HERE/'diagnostics_routing.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: result[key] for key in ('pooled_coordinate_rmse_yards', 'paired_whole_game_bootstrap', 'fraction_of_target')}))
