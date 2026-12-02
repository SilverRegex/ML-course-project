"""Score fixed complementary-game forecasts after validating every outcome-free seal."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT/'research/crossfit_champion')]
import experiment
import folds
import crossfit

ARMS = experiment.ARMS
KEYS = folds.KEYS


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_run(directory, fold):
    identity = experiment.read(directory/'identity.json')
    fit = experiment.read(directory/'fit.json')
    seal = experiment.read(directory/'seal.json')
    manifest, group, fitting, held = experiment.cohort(fold, False)
    require(identity['smoke'] is False and seal['smoke'] is False,
            'Smoke forecasts cannot enter the production comparison')
    require(identity['fold'] == seal['fold'] == fold and identity['epochs'] == 120
            and identity['assignment'] == crossfit.ASSIGNMENT
            and identity['norm'] == crossfit.NORMALIZATIONS[fold], 'Wrong production fold or recipe')
    require(identity['fitting'] == folds.hash_json(folds.play_keys(fitting))
            and identity['held'] == folds.hash_json(folds.play_keys(held))
            and identity['training_games'] == 160 and identity['held_games'] == 80,
            'Complementary game membership differs')
    require(fit['identity'] == folds.file_hash(directory/'identity.json')
            and seal['fit'] == folds.file_hash(directory/'fit.json')
            and seal['points'] == folds.file_hash(directory/'predictions.parquet')
            and identity['protocol'] == folds.file_hash(HERE/'protocol.md'), 'Changed receipt or forecasts')
    contract = experiment.read(directory/'normalization.json')
    require(contract == experiment.read(crossfit.HERE/'normalization'/f'fold_{fold}.json'),
            'Changed fitting-only normalization')
    experiment.validate_sources(identity['source_sha256'])
    steps = len(fitting)//64
    require(identity['steps_per_pass'] == steps and fit['updates'] == 120*steps
            and fit['ema_updates'] == 90*steps, 'Wrong optimizer or EMA budget')
    for arm in ARMS:
        require(folds.file_hash(directory/arm/'final.pt') == fit['finals'][arm], 'Changed final EMA')
        state = experiment.verify_final_state(directory, arm, identity)
        exported = experiment.torch.load(directory/arm/'final.pt', map_location='cpu', weights_only=True)
        require(exported.keys() == state['ema']['state'].keys()
                and all(experiment.torch.equal(value, state['ema']['state'][name])
                        for name, value in exported.items()), 'Export differs from verified final EMA')
    frame = pd.read_parquet(directory/'predictions.parquet').sort_values(KEYS, ignore_index=True)
    require(not frame.duplicated(KEYS).any() and len(frame) == seal['rows'] == group['held_out_rows']
            and seal['keys'] == folds.key_hash(frame) == group['held_out_keys_sha256'],
            'Unexpected original forecast keys')
    require(set(frame.fold) == {fold} and set(map(int, frame.game_id)) == set(group['held_out_games'])
            and len(frame[KEYS[:2]].drop_duplicates()) == seal['plays'] == len(held),
            'Forecast game or play ownership differs')
    require(all(pd.api.types.is_integer_dtype(frame[key]) for key in KEYS)
            and np.isfinite(frame[[arm+'_'+axis for arm in ARMS for axis in 'xy']]).all().all(),
            'Invalid key types or coordinates')
    require(set(frame.role) <= {'Defensive Coverage', 'Targeted Receiver'}, 'Unexpected requested role')
    return frame, manifest, held


def paired_summary(frame, resamples=2000):
    require(len(frame) > 0 and not frame.duplicated(KEYS).any(), 'Empty or duplicate score population')
    errors = {arm: ((frame[[arm+'_x', arm+'_y']].to_numpy()-frame[['x','y']].to_numpy())**2).mean(1)
              for arm in ARMS}
    table = pd.DataFrame(dict(game_id=frame.game_id.to_numpy(), fold=frame.fold.to_numpy(),
                              rows=np.ones(len(frame), dtype=np.int64), **errors))
    require(table.groupby('game_id').fold.nunique().eq(1).all(), 'A game crosses held folds')
    grouped = table.groupby(['fold','game_id'], sort=True)[['rows', *ARMS]].sum().reset_index()
    native = float(np.sqrt(errors['native'].mean()))
    long = float(np.sqrt(errors['long'].mean()))
    generator = np.random.default_rng(0)
    bootstrap = np.zeros((resamples, 3))
    for _, games in grouped.groupby('fold', sort=True):
        values = games[['rows', *ARMS]].to_numpy()
        indices = generator.integers(len(values), size=(resamples, len(values)))
        bootstrap += values[indices].sum(1)
    gains = np.sqrt(bootstrap[:,1]/bootstrap[:,0])-np.sqrt(bootstrap[:,2]/bootstrap[:,0])
    lower, upper = np.quantile(gains, [.025, .975])
    return dict(rows=len(frame), plays=len(frame[KEYS[:2]].drop_duplicates()), games=len(grouped),
                rmse_yards=dict(native=native, long=long), improvement_yards=native-long,
                ci95_low_yards=float(lower), ci95_high_yards=float(upper),
                games_won=int((grouped.long < grouped.native).sum()), resamples=resamples,
                seed=0, bootstrap='Whole games sampled independently within each held fold'), grouped


def score(runs, output):
    require(len(runs) == 3 and len({path.resolve() for path in runs}) == 3,
            'Exactly three distinct complementary runs required')
    frames = []
    held_rosters = []
    for fold, directory in enumerate(runs, 1):
        frame, manifest, held = validate_run(directory, fold)
        frames.append(frame)
        held_rosters.append(held)
    frame = pd.concat(frames, ignore_index=True).sort_values(KEYS, ignore_index=True)
    require(len(frame) == 498849 and frame.game_id.nunique() == 240 and not frame.duplicated(KEYS).any(),
            'Incomplete or duplicate pooled held population')
    require(folds.key_hash(frame) == crossfit.frozen()['cohort_forecast_keys_sha256'],
            'Pooled raw key identity differs')
    roster = pd.concat(held_rosters, ignore_index=True)
    truth = folds.raw_rows(roster, manifest, folds.RAW, coordinates=True)
    require(frame[KEYS+['week']].equals(truth[KEYS+['week']]), 'Raw labels do not match sealed request keys')
    frame[['x','y']] = truth[['x','y']].to_numpy()
    scopes = {'all': np.ones(len(frame), dtype=bool),
              'receivers': frame.role.eq('Targeted Receiver'),
              'defenders': frame.role.eq('Defensive Coverage'),
              'late_defenders': frame.role.eq('Defensive Coverage') & frame.frame_id.gt(10)}
    scopes.update({f'fold_{fold}': frame.fold.eq(fold) for fold in (1,2,3)})
    scopes.update({f'week_{week}': frame.week.eq(week) for week in range(1,17)})
    summaries = {}
    game_tables = []
    for name, mask in scopes.items():
        summaries[name], games = paired_summary(frame.loc[mask])
        game_tables.append(games.assign(scope=name))
    main = summaries['all']
    gates = dict(practical_gain=main['improvement_yards'] >= .003,
                 positive_lower=main['ci95_low_yards'] > 0,
                 positive_two_folds=sum(summaries[f'fold_{fold}']['improvement_yards'] > 0
                                        for fold in (1,2,3)) >= 2)
    output.mkdir(parents=True, exist_ok=False)
    pd.concat(game_tables, ignore_index=True).to_csv(output/'games.csv', index=False, float_format='%.17g')
    result = dict(scores=summaries, gates=gates, advance=all(gates.values()),
                  absolute_goal_yards=.45, absolute_goal_met=main['rmse_yards']['long'] <= .45,
                  protocol_sha256=folds.file_hash(HERE/'protocol.md'),
                  score_sha256=folds.file_hash(Path(__file__)),
                  seals={str(path): folds.file_hash(path/'seal.json') for path in runs},
                  game_sums_sha256=folds.file_hash(output/'games.csv'))
    crossfit.put(output/'result.json', result)
    print(json.dumps(dict(primary=main, gates=gates), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', nargs=3, type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    arguments = parser.parse_args()
    score(arguments.runs, arguments.output)
