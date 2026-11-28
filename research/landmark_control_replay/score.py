"""Check export parity and score the sealed callback against two fixed prior forecasts."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from replay import HERE, ROOT, FINAL, KEY, ACCEPT, binding, read, check, sha, write
from research.energy_seed_mean import evaluate as metrics
from research.trajectory_verification import verify as independent

PRIOR = ROOT/'runtime/persistent_motion_modes/from_raw'
PRIOR_SHA = '6004c324ecea5d1f254406e10f46e2b587b276e2e789dc43e8167bf35a0f74a3'
EXPORT = 'f80c5c867007d9ad262c76859de927d053e7f92a8b3b26ed2820019f8213fee0'
NAMES = ('candidate','original','persistent','gaussian_pair','seed0','seed1','integrated')


def checked_table(path, checksum):
    check(sha(path) == checksum, 'Changed table: '+str(path))
    table = pd.read_parquet(path).sort_values(KEY, ignore_index=True)
    check(len(table) == 62758 and not table.duplicated(KEY).any(), 'Wrong key universe')
    return table


def sealed_points(out):
    receipt = read(out/'seal.json')
    check(receipt['binding'] == binding() and receipt['rows'] == 62758 and receipt['native_forwards_per_member'] == 1559
          and receipt['shards'] == [sha(out/f'w{week}_{part}/seal.json') for week in (17,18) for part in range(4)], 'Changed seal')
    frame = checked_table(out/'points.parquet', receipt['points'])
    check(sha(PRIOR/'verification.json') == PRIOR_SHA, 'Wrong previous point best verification')
    parts = []
    for record in read(PRIOR/'verification.json')['shards']:
        folder = PRIOR/f'w{record["week"]}_{record["part"]}'
        check(read(folder/'seal.json') == record and sha(folder/'points.parquet') == record['points'], 'Invalid previous best')
        parts.append(pd.read_parquet(folder/'points.parquet', columns=KEY+['week','pair_persistent_x','pair_persistent_y']))
    previous = pd.concat(parts).sort_values(KEY, ignore_index=True)
    check(previous[KEY+['week']].equals(frame[KEY+['week']]), 'Previous best keys differ')
    frame[['persistent_x','persistent_y']] = metrics.xy(previous, 'pair_persistent')
    return frame


def export_check(frame, truth):
    seal = read(FINAL/'comparison/seal.json')
    check(seal['acceptance'] == ACCEPT == sha(FINAL/'full_acceptance.json') and seal['forecasts'] == EXPORT
          and sha(FINAL/'comparison/seal.json') == 'dd9cddb0629c38ce9beefdae57106cec68bf3b610d7234bc0e26e5cff030fe93',
          'Invalid campaign seal')
    exported = checked_table(FINAL/'comparison/forecasts.parquet', EXPORT)
    single = checked_table(ROOT/'research/role_corridor_energy/means.parquet', seal['integrated'])
    original = checked_table(ROOT/'runtime/discovery_final_bound/replays/champion_gaussian/final_predictions.parquet', seal['gaussian'])
    for other in (exported, single, original):
        check(frame[KEY+['week']].equals(other[KEY+['week']]), 'Export roster differs')
    refs = dict(seed0=metrics.xy(exported,'landmark_continuous_seed0'), seed1=metrics.xy(exported,'landmark_continuous_seed1'),
                integrated=metrics.xy(single,'player_energy'), gaussian_pair=metrics.xy(exported,'continuous_pair'),
                original=metrics.xy(exported,'incumbent'), candidate=metrics.xy(exported,'continuous_with_integrated'))
    check(np.array_equal(refs['seed0'], metrics.xy(original,'pred')), 'Campaign seed zero differs from original export')
    for pts in (refs, {name:metrics.xy(frame,name) for name in refs}):
        check(np.array_equal(pts['gaussian_pair'],(pts['seed0']+pts['seed1'])/2) and
              np.array_equal(pts['candidate'],(pts['gaussian_pair']+pts['integrated'])/2) and
              np.array_equal(pts['original'],(pts['seed0']+pts['integrated'])/2), 'Incorrect point arithmetic')
    details = {}
    for name, ref in refs.items():
        pred = metrics.xy(frame, name)
        delta = np.abs(pred-ref); score = float(np.sqrt(((pred-truth)**2).mean())); other = float(np.sqrt(((ref-truth)**2).mean()))
        check(delta.max() <= .0002 and abs(score-other) <= .000002, 'Export parity failed: '+name)
        details[name] = dict(max_coordinate_delta=float(delta.max()), export_rmse=other, replay_rmse=score, pooled_rmse_delta=abs(score-other))
    return details


def score(out, dest):
    frame = sealed_points(out)
    truth, sources = metrics.read_truth(json.loads(metrics.checked_bytes(metrics.SNAPSHOT, metrics.SNAPSHOT_HASH)))
    truth = truth.sort_values(KEY, ignore_index=True)
    check(frame[KEY+['week']].equals(truth[KEY+['week']]), 'Raw labels do not align')
    target = truth[['x','y']].to_numpy(); parity = export_check(frame, target)
    errors = {name:np.square(metrics.xy(frame,name)-target).sum(1) for name in NAMES}
    scores, tables = {}, []
    masks = dict(all=np.ones(len(frame),bool), week17=frame.week.eq(17), week18=frame.week.eq(18),
                 late_defenders=truth.player_role.eq('Defensive Coverage') & frame.frame_id.gt(10))
    for scope, mask in masks.items():
        ids = frame.game_id[mask].to_numpy(); table = pd.DataFrame(dict(game_id=ids, rows=1, **{n:v[mask] for n,v in errors.items()})).groupby('game_id').sum()
        tables.append(table.reset_index().assign(scope=scope)); pairs = {}
        for reference in ('original','persistent'):
            pairs['candidate_vs_'+reference] = dict(**metrics.paired_game_bootstrap(errors['candidate'][mask],errors[reference][mask],ids,2000,0),
                                                   wins=int((table['candidate'] < table[reference]).sum()))
        scores[scope] = dict(rows=int(mask.sum()),rmse={n:metrics.pooled_rmse(v[mask]) for n,v in errors.items()},pairs=pairs)
    check(abs(scores['all']['rmse']['original']-.470690) < .000002 and abs(scores['all']['rmse']['persistent']-.470318) < .000002
          and abs(scores['all']['rmse']['candidate']-.4693532648673) < .000002, 'Baseline or candidate score not reproduced')
    dest.mkdir(exist_ok=False); pd.concat(tables).to_csv(dest/'games.csv',index=False,float_format='%.17g')
    write(dest/'result.json',dict(scores=scores, parity=parity, raw_labels_and_inputs=sources, seal=sha(out/'seal.json'),
                                  prior_raw_verification=PRIOR_SHA, comparison_export=EXPORT, scores_code=sha(Path(__file__)), games=sha(dest/'games.csv')))
    print(json.dumps(dict(scores=scores['all'], parity=parity),indent=2))


def verify(out,dest):
    report = read(dest/'result.json')
    check(sha(dest/'games.csv') == report['games'] and sha(out/'seal.json') == report['seal'], 'Invalid score receipt')
    def inputs(_): return sealed_points(out),report['scores'],pd.read_csv(dest/'games.csv'),sha(dest/'result.json')
    with patch.object(independent,'predictions',inputs): audit = independent.verify('landmark_control_replay')
    check(audit['paired_intervals'] == 8, 'Missing independently verified subset or contrast')
    write(dest/'acceptance.json',dict(accepted=True, scope='independent native release replay on reused development games', **audit))
    print(json.dumps(audit,indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('stage',choices=['score','verify']); parser.add_argument('raw',type=Path); parser.add_argument('dest',type=Path); args=parser.parse_args()
    check(all(path.resolve().is_relative_to(HERE) and path.resolve()!=HERE for path in (args.raw,args.dest)), 'Stay in assigned study')
    {'score':score,'verify':verify}[args.stage](args.raw,args.dest)
