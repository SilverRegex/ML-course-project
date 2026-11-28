"""Evaluate sealed point and marginal forecasts on original weekly outcomes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import FREEZE, GAUSSIAN, HERE, ROOT, check, configure, dump, read, release, sha
from evaluate_law import integrate
from research.role_corridor_energy.score_transfer import marginal_energy
from research.role_priority.diagnostics_routing import SNAPSHOT, SNAPSHOT_HASH, checked_bytes, read_truth
from analyze_leading import paired_game_bootstrap, pooled_rmse, squared_errors

KEYS = release.KEYS
ARMS = ('native','mean_only','continuous','mean_mse','player_energy')


def coordinates(frame, arm):
    return frame[[arm+'_x',arm+'_y']].to_numpy(dtype=np.float64)


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def game_interval(table, candidate, other, point):
    scale = 2. if point else 1.
    transform = np.sqrt if point else np.asarray
    rows = table.rows.to_numpy()*scale
    first, second = table[candidate].to_numpy(), table[other].to_numpy()
    selected = np.random.default_rng(0).integers(0,len(rows),size=(2000,len(rows)))
    gain = lambda left,right,denom: transform(right/denom)-transform(left/denom)
    samples = gain(first[selected].sum(1),second[selected].sum(1),rows[selected].sum(1))
    lower, upper = np.quantile(samples,[.025,.975])
    return dict(gain=float(gain(first.sum(),second.sum(),rows.sum())),low=float(lower),high=float(upper),
                wins=int((first<second).sum()),ties=int((first==second).sum()),games=len(rows),resamples=2000,bootstrap_seed=0)


def run(seed):
    prior, dest = configure(seed)
    frozen = read(FREEZE)
    sealed = read(dest/'sealed.json')
    check(sealed['freeze'] == sha(FREEZE) and sealed['seed'] == seed and sealed['fit'] == sha(dest/'fit.json') and
          sealed['source'] == sha(HERE/'predict.py') and all(sha(dest/name)==value for name,value in sealed['artifacts'].items()), 'Broken release seal')
    controls = read(prior/'release/sealed.json')
    check(all(sha(prior/'release'/name)==value for name,value in controls['hashes'].items()), 'Changed four-path release')
    check(sha(GAUSSIAN) == frozen['gaussian'], 'Gaussian changed')
    frame = pd.read_parquet(dest/'means.parquet')
    loading = np.load(dest/'loadings.npy',allow_pickle=False)
    reference = pd.read_parquet(prior/'release/means.parquet')
    original_pair = pd.read_parquet(GAUSSIAN)
    meta = KEYS+['week','horizon','player_role','play_direction']
    check(frame[meta].equals(reference[meta]) and frame[KEYS].equals(original_pair[KEYS]) and frame[KEYS].equals(frame[KEYS].sort_values(KEYS,ignore_index=True)) and
          len(frame)==62758 and not frame.duplicated(KEYS).any(),'Release keys, ordering or request descriptors')
    member = {arm:coordinates(frame,arm) for arm in ARMS}
    gaussian = coordinates(original_pair,'gaussian')
    points = {**member, 'gaussian':gaussian, **{'pair_'+arm:(forecast+gaussian)/2 for arm,forecast in member.items()}}
    parity = {arm:float(np.max(abs(member[arm]-coordinates(reference,arm)))) for arm in ('native',*release.ARMS)}
    if seed == 0:
        parity['original_pair'] = float(np.max(abs(points['pair_player_energy']-coordinates(original_pair,'direct_mean'))))
    check(max(parity.values()) <= 2e-4, 'Replayed parent/four-path coordinates exceed tolerance')
    by_point = {name:digest(values.astype('<f8')) for name,values in points.items()}
    dump(dest/'point_seal.json',dict(forecast_tables=[sha(dest/'means.parquet'),frozen['gaussian']],seed=seed,freeze=sha(FREEZE),
                                    raw_keys=digest(frame[KEYS].to_numpy(dtype='<i8')),ordered_coordinates=by_point,weights=[.5,.5]))
    truth, hashes = read_truth(json.loads(checked_bytes(SNAPSHOT,SNAPSHOT_HASH)))
    descriptors = KEYS+['week','player_role','play_direction']
    check(truth[descriptors].equals(frame[descriptors]) and truth.game_id.nunique()==32 and
          all(hashes[name]==value for name,value in sealed['inputs'].items()), 'Raw-label universe mismatch')
    target = truth[['x','y']].to_numpy()
    errors = {name:squared_errors(values-target) for name,values in points.items()}
    rmse_parity = {arm:abs(pooled_rmse(errors[arm])-pooled_rmse(squared_errors(coordinates(reference,arm)-target))) for arm in ('native',*release.ARMS)}
    if seed == 0:
        rmse_parity['original_pair'] = abs(pooled_rmse(errors['pair_player_energy'])-.4706903013433474)
    check(max(rmse_parity.values())<=2e-6, 'Baseline RMSE parity')
    groups, scores = [], {}
    defender = frame.player_role.eq('Defensive Coverage').to_numpy()
    masks = dict(all=np.ones(len(frame),bool),week17=frame.week.eq(17),week18=frame.week.eq(18),
                 receivers=~defender,defenders=defender,late_defenders=defender & frame.frame_id.gt(10))
    for subset, mask in masks.items():
        game_ids = frame.game_id[mask]
        totals = pd.DataFrame(dict(game_id=game_ids,rows=1,**{name:value[mask] for name,value in errors.items()})).groupby('game_id').sum()
        stats = {}
        for prefix in ('','pair_'):
            candidate = prefix+'continuous'
            for comparator in ('player_energy','mean_only','native','mean_mse'):
                other = prefix+comparator
                interval = game_interval(totals,candidate,other,True)
                reference_ci = paired_game_bootstrap(errors[candidate][mask],errors[other][mask],game_ids,2000,0)
                np.testing.assert_allclose([interval[name] for name in ('gain','low','high')],
                                           [reference_ci[name] for name in ('improvement_yards','ci95_low_yards','ci95_high_yards')],rtol=0,atol=1e-13)
                stats[candidate+'_vs_'+other] = interval
        scores[subset] = dict(rows=int(mask.sum()),rmse={name:pooled_rmse(value[mask]) for name,value in errors.items()},paired=stats)
        groups.append(totals.reset_index().assign(subset=subset))
    print(f'Seed {seed}: all raw keys align; integrating continuous marginal energy',flush=True)
    energy, diagnostics = integrate(frame,target,member['continuous'],loading,member['mean_only'])
    probability = pd.read_parquet(prior/'release/probabilities.parquet').set_index(KEYS[:2],verify_integrity=True)
    with np.load(prior/'release/offsets.npz') as arrays:
        offsets = {arm:arrays[arm].astype(float) for arm in release.ARMS}
    exact, _, delta = marginal_energy(reference,target,coordinates(reference,'native'),offsets,probability)
    archived = pd.read_csv(prior/'evaluation/energy_games.csv',float_precision='round_trip').set_index('game_id')
    check(energy.index.equals(exact.index) and energy.rows.equals(exact.rows) and exact.index.equals(archived.index),'Energy game alignment')
    np.testing.assert_allclose(exact.to_numpy(),archived[exact.columns].to_numpy(),rtol=0,atol=2e-10)
    energy = energy.join(exact.drop(columns='rows'))
    marginal = dict(yards={name:float(energy[name].sum()/energy.rows.sum()) for name in energy.columns if name!='rows'},
                    paired={name:game_interval(energy,'continuous',name,False) for name in ('player_energy','native','mean_only_mass','mean_mse')},
                    four_path_reconstruction_max_yards=delta,continuous_numerics=diagnostics)
    pd.concat(groups,ignore_index=True).to_csv(dest/'point_games.csv',index=False,float_format='%.17g')
    energy.to_csv(dest/'energy_games.csv',float_format='%.17g')
    both = all(scores['all']['paired']['pair_continuous_vs_pair_'+arm]['gain']>0 for arm in ('player_energy','mean_only'))
    dump(dest/'result.json',dict(seed=seed,freeze=sha(FREEZE),raw=hashes,rows=len(frame),games=32,plays=1559,
                                scores=scores,marginal=marginal,beats_both_pair_controls=both,goal_yards=.45,
                                pair_meets_goal=scores['all']['rmse']['pair_continuous']<=.45,parity_max_yards=parity,parity_rmse_yards=rmse_parity,
                                references=read(FREEZE)['members'][str(seed)],
                                sources={str(path.relative_to(ROOT)):sha(path) for path in (Path(__file__),HERE/'evaluate_law.py',ROOT/'research/role_corridor_energy/score_transfer.py',ROOT/'research/role_priority/diagnostics_routing.py',ROOT/'scripts/analyze_leading.py')},
                                artifacts={name:sha(dest/name) for name in ('point_seal.json','sealed.json','fit.json','point_games.csv','energy_games.csv')}))
    print(json.dumps(dict(seed=seed,point=scores['all']['rmse'],energy=marginal['yards'])),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('seed',type=int,choices=range(3))
    run(parser.parse_args().seed)
