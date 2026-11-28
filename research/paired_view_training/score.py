"""Score sealed points and independently verify the clustered comparisons on original labels."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from replay import ARCHIVE, GPU, HERE, KEY, NAMES, PROTOCOL, REFERENCE, ROOT, check, dump, fits, local_dir, read, sha
from research.energy_seed_mean import evaluate as metrics
from research.trajectory_verification import verify as independent


def sources(directory):
    receipts = fits(directory)
    seal = read(directory/'replay/seal.json')
    path = directory/'replay/points.parquet'
    check(seal['protocol'] == PROTOCOL and seal['points_sha256'] == sha(path) and
          all(sha(ROOT/name) == value for name, value in seal['code'].items()) and
          all(sha(directory/name/'fit.json') == seal['fits'][name] and
              receipts[name]['ema_sha256'] == seal['trained'][name] for name in GPU), 'Changed fitted model or replay')
    check(sha(ARCHIVE) == REFERENCE, 'Wrong original reference')
    frame, archived = pd.read_parquet(path), pd.read_parquet(ARCHIVE).sort_values(KEY, ignore_index=True)
    check(frame[KEY+['week']].equals(archived[KEY+['week']]), 'Archived roster differs')
    parity = {name: float(np.abs(metrics.xy(frame, name)-metrics.xy(archived, baseline)).max())
              for name, baseline in [('original', 'gaussian'), ('integrated', 'integrated')]}
    check(max(parity.values()) <= .0002, 'Native baseline does not reproduce archived forecasts')
    for name in ('original', *GPU):
        frame[['pair_'+name+'_x', 'pair_'+name+'_y']] = (metrics.xy(frame, name)+metrics.xy(frame, 'integrated'))*.5
    return frame, parity


def score(directory):
    out = directory/'scored'
    frame, parity = sources(directory)
    truth, raw = metrics.read_truth(json.loads(metrics.checked_bytes(metrics.SNAPSHOT, metrics.SNAPSHOT_HASH)))
    truth = truth.sort_values(KEY, ignore_index=True)
    check(truth[KEY+['week']].equals(frame[KEY+['week']]), 'Scored and forecast rows differ')
    labels = truth[['x', 'y']].to_numpy()
    names = (*NAMES, 'pair_original', 'pair_supervised', 'pair_consistent')
    errors = {name: np.square(metrics.xy(frame, name)-labels).sum(1) for name in names}
    subsets = dict(all=np.ones(len(frame), bool), week17=frame.week.eq(17), week18=frame.week.eq(18),
                   late_defenders=truth.player_role.eq('Defensive Coverage') & frame.frame_id.gt(10))
    scores, tables = {}, []
    for scope, mask in subsets.items():
        groups = frame.game_id[mask].to_numpy()
        game_table = pd.DataFrame(dict(game_id=groups, rows=1, **{name: error[mask] for name, error in errors.items()}))
        totals = game_table.groupby('game_id').sum()
        tables.append(totals.reset_index().assign(scope=scope))
        pairs = {}
        for prefix in ('', 'pair_'):
            for candidate, reference in [('consistent', 'supervised'), ('consistent', 'original'), ('supervised', 'original')]:
                first, second = prefix+candidate, prefix+reference
                pairs[first+'_vs_'+second] = dict(**metrics.paired_game_bootstrap(errors[first][mask], errors[second][mask],
                                                                                   groups, 2000, 0),
                                                   wins=int((totals[first] < totals[second]).sum()))
        scores[scope] = dict(rows=int(mask.sum()), rmse={name: metrics.pooled_rmse(err[mask]) for name, err in errors.items()},
                             pairs=pairs)
    pooled = scores['all']
    check(abs(pooled['rmse']['pair_original']-.4706903013433474) <= .000002, 'Failed untouched two-model baseline parity')
    out.mkdir(exist_ok=False)
    pd.concat(tables).to_csv(out/'games.csv', index=False, float_format='%.17g')
    gain = pooled['pairs']['pair_consistent_vs_pair_original']['improvement_yards']
    lower = pooled['pairs']['pair_consistent_vs_pair_supervised']['ci95_low_yards']
    result = dict(protocol=PROTOCOL, score_code_sha256=sha(Path(__file__)), fits=fits(directory), scores=scores,
                  baseline_coordinate_max_delta_yards=parity, raw_inputs_and_outputs=raw, baseline_archive=REFERENCE,
                  replay_seal=sha(directory/'replay/seal.json'), game_totals=sha(out/'games.csv'),
                  promotion=bool(gain >= .005 and lower > 0), target_met=bool(pooled['rmse']['pair_consistent'] <= .45))
    dump(out/'result.json', result)
    print(json.dumps(pooled, indent=2))


def verify(directory):
    out = directory/'scored'
    result = read(out/'result.json')
    def inputs(_):
        frame, parity = sources(directory)
        check(sha(out/'games.csv') == result['game_totals'] and parity == result['baseline_coordinate_max_delta_yards']
              and result['replay_seal'] == sha(directory/'replay/seal.json'), 'Invalid score evidence')
        return frame, result['scores'], pd.read_csv(out/'games.csv'), sha(out/'result.json')
    with patch.object(independent, 'predictions', inputs):
        audit = independent.verify('paired_view_training')
    check(audit['paired_intervals'] == 24, 'Missing independently verified intervals')
    dump(out/'verification.json', audit)
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['score', 'verify'])
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    {'score': score, 'verify': verify}[args.stage](local_dir(args.directory))
