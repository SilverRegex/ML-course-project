"""Rescore the fixed-pass auxiliary-supervision experiments against weekly raw labels."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from analyze_leading import align_predictions, load_truth, paired_game_bootstrap, pooled_rmse, squared_errors

COMMIT = '17c0eaa3db84a92bf6b9b0141403f9212e9c45fc'
ACCEPTANCE = '2cce31c1e45862b89c04aacd3cef58f228179127076da80577b4ce86b946c4f0'
REFERENCES = {
    'champion_temporal_huber': '77b1aaec7ef4a8a741517faaf5acd4093fa3b0b7b38f5a4de244953bf6941bae',
    'champion_gaussian': '8702a217465b87b11c6af2e21cf60dd883b328b5e1b31cb30a2a016a1b61ce61',
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compare(inputs, references):
    plan_file = HERE / 'training_plan.json'
    handoff = json.loads((HERE / 'remote_handoff.json').read_bytes())['receipt']
    require(handoff['commit'] == COMMIT and sha(plan_file) == handoff['plan_sha256'], 'Wrong training release/plan')
    jobs = {j['name']: j for j in json.loads(plan_file.read_bytes())['jobs']}
    acceptance = inputs / 'full_acceptance.json'
    require(sha(acceptance) == ACCEPTANCE, 'Wrong full-run acceptance receipt')
    records = json.loads(acceptance.read_bytes())
    accepted = {r['name']: r for r in records}
    require(len(records) == len(accepted) == 3 and set(accepted) == set(jobs), 'Unexpected or missing jobs')

    truth, raw = load_truth(ROOT / 'data/cache/leading_reference/data.pkl')
    raw_hashes = {Path(f['path']).name: f['sha256'] for f in raw['raw_target_files']}
    norm = json.loads((ROOT / 'research/discovery_20261127_normalization.json').read_bytes())
    split = norm['split']
    require(split['training_weeks'] == list(range(1, 17)) and split['validation_weeks'] == [17, 18]
            and (split['training_games'], split['training_plays'], norm['target_count']['dx']) == (240, 12544, 498849)
            and norm['parent_cache_sha256'] == raw['cache_sha256'], 'Unexpected normalization population')
    require((len(truth), truth.game_id.nunique(), len(truth[['game_id', 'play_id']].drop_duplicates()))
            == (62758, 32, 1559) and set(truth.week) == {17, 18}, 'Incomplete raw development set')
    defender = truth.player_role.eq('Defensive Coverage')
    masks = {'all': truth.frame_id.gt(0), 'week17': truth.week.eq(17), 'week18': truth.week.eq(18),
             'defender': defender, 'receiver': truth.player_role.eq('Targeted Receiver'),
             'defender_after_1s': defender & truth.frame_id.gt(10)}
    scores, receipts, errors, predictions = {}, {}, {}, {}
    for name in [*jobs, *REFERENCES]:
        folder = inputs / 'replay/full' / name / 'evaluation' if name in jobs else references / name
        evaluation = folder / 'final_evaluation.json'
        report = json.loads(evaluation.read_bytes())
        pred = folder / 'final_predictions.parquet'
        require((report['epoch'], report['seed'], report['batch_size'], report['model_kind'], report['selection'],
                 report['preflight'], report['training_backend'], report['evaluation_backend']) ==
                (120, 0, 64, 'ema', 'fixed_final_pass', False, 'cuda', 'cpu'), f'{name}: wrong evaluation')
        require(report['raw_target_sha256'] == raw_hashes and report['raw_target_rows'] == len(truth)
                and report['validation_plays'] == 1559 and report['cache_sha256'] == raw['cache_sha256']
                and report['normalization_contract_sha256'] == norm['contract_sha256']
                and report['run_split_sha256'] == 'd15003dd4e0f0648ae03092247cff70a6dd62e38a3004abcfb47663e3fe488bd',
                f'{name}: inconsistent data, hash or split')
        require(sha(pred) == report['prediction_sha256'], f'{name}: wrong final forecast')
        if name in jobs:
            row = accepted[name]
            require(sha(evaluation) == row['final_report_sha256'] and report['training_commit'] == COMMIT
                    and report['model'] == jobs[name]['model'] and report['controls'] == jobs[name]['controls']
                    and row['budget_verified'] == 120 and row['fixed_pass_score'] == report['replay_rmse_yards']
                    and row['passes_with_proxy_labels'] == (0 if name == 'proxy_none' else 120),
                    f'{name}: wrong run or missing proxy exposure')
        else:
            require(report['prediction_sha256'] == REFERENCES[name], f'{name}: wrong archived forecast')
        xy, resid, _ = align_predictions(truth, pd.read_parquet(pred), name)
        predictions[name] = xy
        errors[name] = squared_errors(resid)
        scores[name] = {s: pooled_rmse(errors[name][mask]) for s, mask in masks.items()}
        require(abs(scores[name]['all'] - report['replay_rmse_yards']) <= 1e-12, f'{name}: raw score mismatch')
        receipts[name] = {'evaluation_sha256': sha(evaluation), 'prediction_sha256': report['prediction_sha256'],
                          'final_checkpoint_sha256': report['checkpoint_sha256']}

    by_game = truth[['game_id', 'week']].copy().assign(rows=1, **errors).groupby(['game_id', 'week']).sum()
    paired = {}
    for candidate in ('proxy_brake', 'proxy_ball_gap'):
        for ref in ('proxy_none', 'champion_gaussian'):
            delta = by_game[ref] - by_game[candidate]
            paired[f'{candidate}_vs_{ref}'] = {
                **paired_game_bootstrap(errors[candidate], errors[ref], truth.game_id, 2000, 0),
                'games_won': int((delta > 0).sum()), 'games_tied': int((delta == 0).sum())}
    control = predictions['proxy_none']; archived = predictions['champion_temporal_huber']
    parity = {'coordinates_bitwise_equal': bool(np.array_equal(control.view(np.uint64), archived.view(np.uint64))),
              'max_absolute_difference_yards': float(np.abs(control - archived).max()), 'coordinates': int(control.size)}
    return {'training_commit': COMMIT, 'training_plan_sha256': sha(plan_file), 'acceptance_sha256': ACCEPTANCE,
            'normalization_contract_sha256': norm['contract_sha256'], 'split': split,
            'raw_targets': raw['raw_target_files'], 'conditions': {'pass': 120, 'seed': 0, 'batch': 64,
            'estimator': 'fixed final EMA', 'bootstrap': 'paired whole games, percentile interval'},
            'rows': {s: int(m.sum()) for s, m in masks.items()}, 'scores': scores, 'paired': paired,
            'no_proxy_vs_archived_huber': parity, 'replays': receipts,
            'proxy_label_passes': {k: v['passes_with_proxy_labels'] for k, v in accepted.items()}}, by_game


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', type=Path)
    parser.add_argument('output', type=Path, help='New directory for the deterministic result and per-game SSE')
    parser.add_argument('--references', type=Path, default=ROOT / 'runtime/blend_capacity/replays')
    args = parser.parse_args()
    result, games = compare(args.inputs, args.references)
    args.output.mkdir(parents=True, exist_ok=False)
    games.to_csv(args.output / 'games.csv', float_format='%.17g')
    result['games_sha256'] = sha(args.output / 'games.csv')
    (args.output / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'scores': result['scores'], 'paired': result['paired'], 'parity': result['no_proxy_vs_archived_huber']}, indent=2))
