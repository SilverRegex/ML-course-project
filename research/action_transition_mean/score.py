"""Score sealed forecasts by original weekly keys and evaluate observed action likelihood."""
import argparse
import io
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from study import (ARMS, HERE, INPUTS, KEYS, PROTO, REFERENCE, ROOT, Population, check,
                   classify, dump, measured_actions, read, receipt, reopen, setup, sha)
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'research/role_priority')]
from analyze_leading import paired_game_bootstrap, pooled_rmse, squared_errors
from diagnostics_routing import SNAPSHOT, SNAPSHOT_HASH, checked_bytes, read_truth


def training_action_audit(bank):
    data = Population('training')
    w = data.world
    manifest = 'data/cache/leading_reference/manifest.json'
    manifest_sha = 'cd12c663f1a9205544bf151e216eb9c0fd4829ac033c6c1fcf2d9ddb7e4c1d45'
    split = 'data/cache/leading_reference/split.json'
    split_sha = 'c0c979e0572556c80ade0f72bff93551b122d3b1900e326a132ab0989d6ea48a'
    source = {r['path']: r['sha256'] for r in json.loads(checked_bytes(manifest, manifest_sha))['dataset_files']}
    roster = pd.DataFrame(json.loads(checked_bytes(split, split_sha))['training'])[KEYS[:2]].astype('int64')
    tracks = pd.DataFrame(w.keys, columns=KEYS[:3])[KEYS[:2]].drop_duplicates()
    check(pd.MultiIndex.from_frame(roster).sort_values().equals(pd.MultiIndex.from_frame(tracks).sort_values()), 'Wrong training plays')
    truth = []
    used = {}
    for week in range(1, 17):
        name = f'data/raw/train/output_2023_w{week:02d}.csv'
        used[name] = source[name]
        truth.append(pd.read_csv(io.BytesIO(checked_bytes(name, used[name])), float_precision='round_trip'))
    raw_weekly = pd.concat(truth).merge(roster, on=KEYS[:2], how='left', validate='many_to_one', indicator=True)
    outside = raw_weekly.loc[raw_weekly._merge == 'left_only', KEYS[:2]]
    all_raw = raw_weekly.loc[raw_weekly._merge == 'both'].set_index(KEYS, verify_integrity=True)
    indexed = pd.MultiIndex.from_frame(data.frame_keys())
    raw = all_raw.loc[indexed, ['x','y']].to_numpy()
    check(len(indexed) == len(all_raw) == 498849 and indexed.is_unique, 'Training key mismatch')
    from_raw = data.local_path(raw)
    reconstruction = data.native + np.einsum('ni,nij->nj', w.target.numpy(), data.rotation[w.track])
    diff = float(np.abs(from_raw-reconstruction).max())
    check(diff < 2e-6, 'Training label/parent reconstruction mismatch')
    a, _ = measured_actions(from_raw, data.v, w.h)
    b, _ = measured_actions(reconstruction, data.v, w.h)
    raw_cls = classify(data, bank, a)
    recovered = classify(data, bank, b)
    return dict(rows=len(indexed), raw_sha256=used, retained_split_sha256=split_sha,
                raw_weekly_rows=len(raw_weekly), excluded_rows=len(outside), excluded_plays=outside.drop_duplicates().to_dict('records'),
                max_local_coordinate_difference_yards=diff,
                changed_nearest_centers=int((raw_cls != recovered).sum()))


@torch.inference_mode()
def likelihood(run, truth, forecasts):
    data = Population('validation')
    bank = read(run/'prototypes.json')
    data.set_bank(bank)
    w = data.world
    idx = pd.MultiIndex.from_frame(data.frame_keys())
    xy = truth.set_index(KEYS, verify_integrity=True).loc[idx, ['x','y']].to_numpy()
    action, _ = measured_actions(data.local_path(xy), data.v, w.h)
    labels = classify(data, bank, action)
    expected = forecasts.set_index(KEYS, verify_integrity=True).loc[idx]
    n_blocks = int(np.count_nonzero(data.length))
    scores = {}
    replay = {}
    for arm in ARMS:
        head = reopen(arm, run)
        observed_log_prob = np.zeros(len(w.h))
        max_difference = 0.
        for low in range(0, w.n, 64):
            ix, rows, tr = w.batch(range(low, min(w.n, low+64)))
            correction, initial, transition = head(*data.inputs(ix))
            # Independently propagate each transition, using the usual p @ A form.
            prior = data.logprior[ix, :transition.shape[1]+1].softmax(-1).double()
            p = initial.double().softmax(-1)
            probs = [p]
            trans = transition.double().softmax(-1)
            for b in range(trans.shape[1]):
                p = torch.bmm(p[:, None], trans[:, b]).squeeze(1)
                probs.append(p)
            acc = torch.bmm(torch.stack(probs, 1)-prior, data.centers[ix].double())
            acc = acc.repeat_interleave(3, 1).numpy()
            path = np.cumsum(np.cumsum(acc*.1, axis=1)*.1, axis=1)
            # Finite-precision prior and row-softmax operations can differ in the last few bits.
            local = path[tr, w.t[rows]-1]
            field = data.parent[rows] + w.sign[w.track[rows], None]*np.einsum('ni,nji->nj', local, data.rotation[w.track[rows]])
            stored = expected.iloc[rows][[arm+'_x', arm+'_y']].to_numpy()
            max_difference = max(max_difference, float(np.max(np.abs(field-stored))))
            # Score the observed class sequence after all release predictions are fixed.
            c = labels[ix]
            ii = torch.arange(len(ix))
            lp = initial.double().log_softmax(-1)[ii, c[:, 0]].numpy().copy()
            lt = transition.double().log_softmax(-1)
            for b in range(lt.shape[1]):
                valid = np.flatnonzero(w.h[ix] > 3*(b+1))
                lp[valid] += lt[valid, b, c[valid, b], c[valid, b+1]].numpy()
            observed_log_prob[ix] = lp
        check(max_difference < 2e-5, 'Independent analytical trajectory replay mismatch')
        replay[arm] = max_difference
        scores[arm] = -float(observed_log_prob.sum())/n_blocks
    return dict(blocks=n_blocks, tracks=len(w.keys), nats_per_block=scores, independent_max_coordinate_error_yards=replay)


def score(run, out):
    rec = receipt(run)
    seal = read(run/'seal.json')
    check(seal['fit_sha256'] == sha(run/'fit.json') and seal['forecast_sha256'] == sha(run/'forecasts.parquet') and
          seal['feature_sha256'] == INPUTS['validation'] and seal['rows'] == 62758, 'Changed forecast seal')
    f = pd.read_parquet(run/'forecasts.parquet')
    ref_path = ROOT/'research/role_corridor_energy/means.parquet'
    check(sha(ref_path) == REFERENCE, 'Wrong reference archive')
    ref = pd.read_parquet(ref_path, columns=KEYS+['player_energy_x','player_energy_y'])
    check(ref[KEYS].equals(f[KEYS]) and not f.duplicated(KEYS).any(), 'Reference mismatch')
    np.testing.assert_array_equal(f[['parent_x','parent_y']].to_numpy().view('uint64'),
                                  ref[['player_energy_x','player_energy_y']].to_numpy().view('uint64'))
    truth, raw_hashes = read_truth(json.loads(checked_bytes(SNAPSHOT, SNAPSHOT_HASH)))
    check(truth[KEYS].equals(f[KEYS]) and not set(truth.game_id).intersection(rec['game_ids']), 'Original prediction key mismatch')
    defender = truth.player_role.eq('Defensive Coverage')
    np.testing.assert_array_equal(defender, f.defender)
    y = truth[['x','y']].to_numpy()
    errors = {}
    for suffix in ('', '_pair'):
        for name in ('parent', *ARMS):
            n = name+suffix
            errors[n] = squared_errors(f[[n+'_x', n+'_y']].to_numpy()-y)
    scores = {}
    games = []
    for scope, mask in {'all': np.ones(len(f), bool), 'week17': truth.week.eq(17), 'week18': truth.week.eq(18),
                        'receivers': ~defender, 'defenders': defender, 'defenders_after_frame_10': defender & f.frame_id.gt(10)}.items():
        by_game = pd.DataFrame(dict(game_id=f.game_id[mask], rows=1, **{n:v[mask] for n,v in errors.items()})).groupby('game_id').sum()
        games.append(by_game.reset_index().assign(scope=scope))
        pairs = {}
        for suffix in ('', '_pair'):
            for a, b in [('state_dependent','parent'), ('state_dependent','rank_one'), ('rank_one','parent')]:
                model, base = a+suffix, b+suffix
                pairs[model+'_vs_'+base] = dict(**paired_game_bootstrap(errors[model][mask], errors[base][mask], f.game_id[mask], 2000, 0),
                                                games_won=int((by_game[model] < by_game[base]).sum()))
        scores[scope] = dict(rows=int(mask.sum()), yards={n:pooled_rmse(v[mask]) for n,v in errors.items()}, paired=pairs)
    check(out.resolve().is_relative_to(HERE), 'Study outputs required')
    density = likelihood(run, truth, f)
    training = training_action_audit(read(run/'prototypes.json'))
    out.mkdir(exist_ok=False, parents=True)
    pd.concat(games).to_csv(out/'games.csv', index=False, float_format='%.17g')
    p = scores['all']['paired']
    decision = p['state_dependent_vs_parent']['improvement_yards'] >= .005 and min(
        p['state_dependent_vs_parent']['ci95_low_yards'], p['state_dependent_vs_rank_one']['ci95_low_yards']) > 0
    dump(out/'result.json', dict(protocol_sha256=PROTO, scores=scores, development_action_likelihood=density, training_action_audit=training,
         fit_sha256=seal['fit_sha256'], seal_sha256=sha(run/'seal.json'), raw_development_sha256=raw_hashes, games=32, plays=1559,
         parent_bitwise_equal_coordinates=125516, promotion=decision, target_reached=scores['all']['yards']['state_dependent'] <= .45,
         games_sha256=sha(out/'games.csv'), scoring_source_sha256={str(p.relative_to(ROOT)):sha(p) for p in
         (Path(__file__), ROOT/'scripts/analyze_leading.py', ROOT/'research/role_priority/diagnostics_routing.py')}))
    print(json.dumps(dict(pooled=scores['all'], likelihood=density, promotion=decision), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    setup()
    score(args.run, args.out)
