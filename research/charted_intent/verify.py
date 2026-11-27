"""Audit the saved oracle forecasts by independent input/output CSV and chart joins."""
import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNTIME = ROOT / 'runtime/charted_intent'
PLAYER = ['game_id', 'play_id', 'nfl_id']
KEY = PLAYER + ['endpoint']


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def verified(path, checksum):
    payload = path.read_bytes()
    require(hashlib.sha256(payload).hexdigest() == checksum, f'Wrong file identity {path}')
    return payload


def verify(directory):
    result = json.loads((directory / 'result.json').read_bytes())
    frame = pd.read_parquet(io.BytesIO(verified(directory / 'oof_predictions.parquet', result['predictions_sha256'])))
    receipt = json.loads(verified(HERE.parent / 'older_history/table_receipt.json',
                                  result['older_input_sha256']['table_receipt.json']))['verified_files']
    split = 'data/cache/leading_reference/split.json'
    folds = 'research/proxy_targets/training_game_screen.json'
    train = pd.DataFrame(json.loads(verified(ROOT / split, receipt[split]))['training']).astype({'game_id':int,'play_id':int})
    groups = json.loads(verified(ROOT / folds, receipt[folds]))['folds']
    for fold, games in enumerate(groups):
        require(set(frame.loc[frame.fold.eq(fold), 'game_id']) == set(games), 'Fold-game membership mismatch')
    rows = []
    require(set(train.week) == set(range(1, 17)) and len(train) == 12544, 'Unexpected training roster')
    for week, plays in train.groupby('week'):
        def read(prefix, cols):
            path = f'data/raw/train/{prefix}_2023_w{week:02d}.csv'
            return pd.read_csv(io.BytesIO(verified(ROOT / path, receipt[path])), usecols=PLAYER + ['frame_id'] + cols,
                               float_precision='round_trip').merge(plays[PLAYER[:2]], on=PLAYER[:2], validate='many_to_one')
        history = read('input', ['player_to_predict', 'player_role', 'num_frames_output'])
        receiver = history.loc[history.player_role.eq('Targeted Receiver'), PLAYER].drop_duplicates()
        require(not receiver.duplicated(PLAYER[:2]).any(), 'Ambiguous targeted receiver in raw inputs')
        defenders = history[history.player_to_predict & history.player_role.eq('Defensive Coverage')]
        wanted = defenders.groupby(PLAYER + ['num_frames_output']).frame_id.size().reset_index(name='observations')
        wanted = wanted[wanted.observations.ge(4)].merge(receiver[PLAYER[:2]], on=PLAYER[:2], validate='many_to_one')
        truth = read('output', ['x','y']).rename(columns={'frame_id':'endpoint', 'x':'truth_x', 'y':'truth_y'})
        for end in (15,20):
            cohort = wanted.loc[wanted.num_frames_output.ge(end), PLAYER].assign(endpoint=end)
            rows.append(cohort.merge(truth, on=KEY, how='left', validate='one_to_one').assign(week=week))
    raw = pd.concat(rows).set_index(KEY).sort_index()
    actual = frame.set_index(KEY).sort_index()
    pd.testing.assert_index_equal(raw.index, actual.index)
    for col in ['week','truth_x','truth_y']:
        np.testing.assert_array_equal(raw[col], actual[col])

    source = RUNTIME / 'participation_2023.parquet'
    require(hashlib.sha256(source.read_bytes()).hexdigest() == result['source_sha256'], 'Unexpected participation source')
    cols = ['route', 'defense_coverage_type', 'defense_man_zone_type']
    chart = pd.read_parquet(source, columns=['old_game_id', 'play_id'] + cols,
                            filters=[('old_game_id', 'in', train.game_id.astype(str).unique().tolist())])
    chart = chart.rename(columns={'old_game_id':'game_id'}).astype({'game_id':'int64', 'play_id':'int64'}).set_index(PLAYER[:2])
    kept = chart.loc[train.set_index(PLAYER[:2]).index]
    require(len(kept) == len(train) and kept.index.is_unique, 'Retained chart keys differ')
    full = kept[cols].fillna('').ne('').all(axis=1)
    require(int(full.sum()) == result['retained_roster']['all_fields'], 'Complete chart count differs')
    np.testing.assert_array_equal(full.loc[actual.index.droplevel(['nfl_id','endpoint'])], actual.complete)

    max_delta = 0.
    for key, chosen in [('all',frame), ('complete_charts',frame[frame.complete]),
                        ('1.5s',frame[frame.endpoint.eq(15)]), ('2.0s',frame[frame.endpoint.eq(20)])]:
        data = result['outcomes'][key]
        def score(part, name):
            pred = part[[name+'_x',name+'_y']].to_numpy()
            target = part[['truth_x','truth_y']].to_numpy()
            return float(np.sqrt(np.square(pred-target).mean()))
        for arm, value in data['rmse_yards'].items():
            max_delta = max(max_delta, abs(score(chosen, arm)-value))
        for label, diff in data['comparisons'].items():
            arm, control = label.split('_vs_')
            def gain(g):
                return score(g, control)-score(g, arm)
            fold_gain = np.array([gain(f) for _, f in chosen.groupby('fold')])
            # Compare summed squared errors by game without reusing the experiment's scoring function.
            err = sum((chosen[control+'_'+a]-chosen['truth_'+a])**2 - (chosen[arm+'_'+a]-chosen['truth_'+a])**2 for a in 'xy')
            require(int(err.groupby(chosen.game_id).sum().gt(0).sum()) == diff['game_wins'], 'Game wins differ')
            max_delta = max(max_delta, abs(gain(chosen)-diff['gain_yards']), np.abs(fold_gain-diff['fold_gains_yards']).max())
    require(max_delta <= 1e-12, f'Scores differ by {max_delta}')
    return dict(raw_endpoint_rows=len(raw), raw_labels_exact=True, folds_checked=len(groups), games=frame.game_id.nunique(),
                checked_weeks=sorted(map(int, train.week.unique())), retained_chart_keys=len(kept),
                row_completeness_exact=True, max_rmse_or_gain_difference_yards=float(max_delta), game_wins_exact=True,
                predictions_sha256=result['predictions_sha256'], result_sha256=hashlib.sha256((directory / 'result.json').read_bytes()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=RUNTIME / 'screen')
    print(json.dumps(verify(parser.parse_args().directory), indent=2, allow_nan=False))
