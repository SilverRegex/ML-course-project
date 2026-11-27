"""Compare the fixed 120th-pass receiver-response forecasts with each other and the champion."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from analyze_leading import align_predictions, load_truth, paired_game_bootstrap, pooled_rmse, squared_errors


def compare(forecasts):
    truth, sources = load_truth(ROOT / 'data/cache/leading_reference/data.pkl')
    if len(truth) != 62758 or truth.game_id.nunique() != 32 or set(truth.week) != {17, 18}:
        raise ValueError('Expected the entire two-week development set')
    paths = {mode: (forecasts / f'receiver_response_{mode}.parquet',
                    HERE / f'receiver_response_{mode}_fixed120.json') for mode in ('alternatives', 'mean_only')}
    base = ROOT / 'runtime/blend_capacity/replays/champion_temporal_huber'
    paths['champion'] = (base / 'final_predictions.parquet', base / 'final_evaluation.json')
    errors, scores, hashes = {}, {}, {}
    defender = truth.player_role.eq('Defensive Coverage')
    subsets = {'all': truth.frame_id.gt(0), 'late_defender': defender & truth.frame_id.gt(10),
               'receiver': truth.player_role.eq('Targeted Receiver'), 'week17': truth.week.eq(17), 'week18': truth.week.eq(18)}
    for mode, (pred, receipt) in paths.items():
        rec = json.loads(receipt.read_bytes())
        if (rec['selection'] != 'fixed_final_pass' or (rec['epoch'], rec['seed'], rec['model_kind']) != (120,0,'ema')
                or rec['normalization_contract_sha256'] != 'cc08c0d2e8b077ce40793cb8ff8ad2ca22f1ce0c32e56142cb6e6ed7edf90aaf'
                or (mode != 'champion' and rec['controls']['response_mode'] != mode)):
            raise ValueError(f'Unexpected checkpoint selection/identity for {mode}')
        hashes[mode] = hashlib.sha256(pred.read_bytes()).hexdigest()
        if hashes[mode] != rec['prediction_sha256']: raise ValueError('Forecast digest changed')
        _, residual, _ = align_predictions(truth, pd.read_parquet(pred), mode)
        errors[mode] = squared_errors(residual)
        scores[mode] = {n: pooled_rmse(errors[mode][m]) for n,m in subsets.items()}
        if abs(scores[mode]['all'] - rec['replay_rmse_yards']) > 1e-12: raise ValueError('Disagrees with raw replay')
    comparisons = {}
    for a,b in [('alternatives','mean_only'),('alternatives','champion'),('mean_only','champion')]:
        gain = pd.Series(errors[b]-errors[a]).groupby(truth.game_id).sum()
        comparisons[a+'_vs_'+b] = {**paired_game_bootstrap(errors[a],errors[b],truth.game_id,2000,0),
                                     'games_improved':int((gain>0).sum())}
    return dict(scores=scores,comparisons=comparisons,raw_targets=sources['raw_target_files'],forecast_sha256=hashes)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('forecasts', type=Path);parser.add_argument('output', type=Path)
    args=parser.parse_args(); report=compare(args.forecasts)
    with args.output.open('x') as f:json.dump(report, f, indent=2, allow_nan=False);f.write('\n')
    print(json.dumps(report['comparisons'], indent=2))
