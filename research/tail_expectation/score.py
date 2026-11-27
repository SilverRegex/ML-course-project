"""Open raw development labels only after both release forecasts have been sealed."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from study import ARMS, HERE, INPUTS, KEYS, PROTOCOL, ROOT, check, dump, sha

sys.path[:0] = [str(ROOT/'research/role_priority'), str(ROOT/'scripts')]
from diagnostics_routing import SNAPSHOT, SNAPSHOT_HASH, checked_bytes, read_truth
from analyze_leading import paired_game_bootstrap, pooled_rmse, squared_errors


def score(run, output):
    sealed = json.loads((run/'sealed.json').read_bytes()); fits = json.loads((run/'fit.json').read_bytes())
    check(sealed['fit_sha256'] == sha(run/'fit.json') and fits['training_sha256'] == INPUTS['training']
          and fits['study_sha256'] == sha(HERE/'study.py') and fits['protocol_sha256'] == PROTOCOL == sha(HERE/'protocol.md')
          and sealed['validation_sha256'] == INPUTS['validation'] and sealed['rows'] == 62758, 'Changed fit or forecast identity')
    check(sealed['forecasts_sha256'] == sha(run/'forecasts.parquet')
          and all(sha(run/(name+'.pt')) == fits['fits'][name]['checkpoint_sha256'] for name in ARMS), 'Changed artifacts')
    f = pd.read_parquet(run/'forecasts.parquet'); truth, inputs = read_truth(json.loads(checked_bytes(SNAPSHOT, SNAPSHOT_HASH)))
    archive = ROOT/'research/role_corridor_energy/means.parquet'
    check(sha(archive) == '30f8507cfcdc3ac2294c6a6881787efab5704d298e99d43146237f9f7adfe41b', 'Wrong integrated parent')
    old = pd.read_parquet(archive, columns=KEYS+['player_energy_x', 'player_energy_y'])
    check(f[KEYS].equals(truth[KEYS]) and f[KEYS].equals(old[KEYS]) and not f.duplicated(KEYS).any(), 'Wrong raw keys')
    parent = f[['parent_x','parent_y']].to_numpy(); prior = old[['player_energy_x','player_energy_y']].to_numpy()
    check(np.array_equal(parent.view(np.uint64), prior.view(np.uint64)), 'Parent forecasts differ from original')
    defender = truth.player_role.eq('Defensive Coverage')
    check(np.array_equal(defender.to_numpy(), f.defender.to_numpy()), 'Mismatched roles')
    y = truth[['x','y']].to_numpy()
    errors = {n: squared_errors(f[[n+'_x',n+'_y']].to_numpy()-y) for n in ('parent', *ARMS)}
    masks = {'all': np.ones(len(f), dtype=bool), 'week17': truth.week.eq(17), 'week18': truth.week.eq(18),
             'defenders': defender, 'receivers': ~defender, 'late_defenders': defender & f.frame_id.gt(10)}
    tables, results = [], {}
    for which, mask in masks.items():
        gid = f.game_id.to_numpy()[mask]; cur = {n:e[mask] for n,e in errors.items()}
        games = pd.DataFrame(dict(game_id=gid, rows=1, **cur)).groupby('game_id').sum()
        pairs = {}
        for name, ref in [('conditional_tail', 'point_mse'), ('conditional_tail', 'parent'), ('point_mse', 'parent')]:
            delta = games[ref] - games[name]
            pairs[f'{name}_vs_{ref}'] = dict(**paired_game_bootstrap(cur[name], cur[ref], gid, 2000, 0),
                                             games_won=int((delta>0).sum()), games_tied=int((delta==0).sum()))
        results[which] = dict(rows=len(gid), rmse={n:pooled_rmse(e) for n,e in cur.items()}, paired=pairs)
        tables.append(games.reset_index().assign(subset=which))
    primary = results['all']; p = primary['paired']; promotion = (p['conditional_tail_vs_parent']['improvement_yards'] >= .005
                                                                 and p['conditional_tail_vs_point_mse']['ci95_low_yards'] > 0)
    output.mkdir(parents=True, exist_ok=False); pd.concat(tables).to_csv(output/'games.csv', index=False, float_format='%.17g')
    dump(output/'result.json', dict(scores=results, promoted=promotion, target_reached=primary['rmse']['conditional_tail'] <= .45,
         measure='pooled RMSE over x and y, in yards', baseline_coordinates_bitwise_equal=parent.size,
         training_games=240, training_plays=12544, train_rows_per_pass=498849, validation_plays=1559, validation_games=32,
         conditions='Frozen seed-0/pass-120 role backbone and corridor/energy parent. Head seed 37, eight passes, 64 plays per update.',
         fit=fits, release=sealed, raw_hashes=inputs, game_totals_sha256=sha(output/'games.csv'), score_sha256=sha(Path(__file__))))
    print(json.dumps(primary, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('run', type=Path); p.add_argument('output', type=Path)
    args = p.parse_args(); score(args.run, args.output)
