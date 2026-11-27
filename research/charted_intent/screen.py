"""Offline oracle for FTN Data via nflverse, CC BY-SA 4.0. CPU, training games only."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
from importlib.metadata import version
from itertools import product
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNTIME = ROOT / 'runtime/charted_intent'
OLDER = HERE.parent / 'older_history'
DATA_URL = 'https://github.com/nflverse/nflverse-data/releases/download/pbp_participation/pbp_participation_2023.parquet'
ASSET_SHA = 'b157736972248e6f71e0c5ad6c1010b71375a500a63944dc4956c65de263e5a6'
PROTOCOL_SHA = '74357046a04851cd7d2739c196cc6abee53a3013c8af0a69c6979bdc92c812d1'
OLDER_RESULT_SHA = '153525b73d8f4dd739294b6d761ed00685fbac666289cfe3808884c2a026b9ca'
GAME_KEY = ['game_id', 'play_id']
TRACK = GAME_KEY + ['nfl_id']
ENDPOINT = TRACK + ['endpoint']
FIELDS = ['route', 'defense_coverage_type', 'defense_man_zone_type']
CATEGORIES = {
    'route': ['CORNER', 'DEEP OUT', 'GO', 'HITCH/CURL', 'IN/DIG', 'POST', 'QUICK OUT', 'SCREEN',
              'SHALLOW CROSS/DRAG', 'SLANT', 'SWING', 'TEXAS/ANGLE', 'WHEEL'],
    'defense_coverage_type': ['COVER_0', 'COVER_1', 'COVER_2', '2_MAN', 'COVER_3', 'COVER_4',
                              'COVER_6', 'COVER_9', 'COMBO', 'BLOWN'],
    'defense_man_zone_type': ['MAN_COVERAGE', 'ZONE_COVERAGE'],
}
ARMS = ['geometry', 'route', 'coverage', 'joint', 'shuffled']


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def require(value, explanation):
    if not value:
        raise ValueError(explanation)


def older_inputs():
    require(sha(OLDER / 'result.json') == OLDER_RESULT_SHA, 'Older-history result hash differs')
    receipt = json.loads((OLDER / 'result.json').read_bytes())
    for name in ['build_table.py', 'screen.py', 'protocol.md', 'table_receipt.json', 'oof_predictions.parquet']:
        require(sha(OLDER / name) == receipt['hashes'][name], f'Older-history dependency differs: {name}')
    # Use the pinned estimator and endpoint regression verbatim, including bootstrap-independent model seeds.
    import importlib.util
    sys.path.insert(0, str(OLDER))
    spec = importlib.util.spec_from_file_location('older_history_screen', OLDER / 'screen.py')
    older = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = older
    spec.loader.exec_module(older)
    paths = [OLDER / n for n in ('endpoints.parquet', 'recent_features.parquet')]
    if all(p.is_file() for p in paths):
        for p in paths:
            require(sha(p) == receipt['hashes'][p.name], f'Geometry table hash differs: {p.name}')
        meta, geometry = map(pd.read_parquet, paths)
    else:
        # Fresh checkout: the upstream constructor verifies raw source hashes. Do not write its directory.
        meta, geometry, _, _, _ = older.tables()
        for p, frame in zip(paths, (meta, geometry), strict=True):
            dest = RUNTIME / p.name
            frame.to_parquet(dest, index=False)
            require(sha(dest) == receipt['hashes'][p.name], f'Rebuilt geometry table differs: {p.name}')
    verify = json.loads((OLDER / 'table_receipt.json').read_bytes())['verified_files']
    split_path = 'data/cache/leading_reference/split.json'
    fold_path = 'research/proxy_targets/training_game_screen.json'
    for p in (split_path, fold_path):
        require(sha(ROOT / p) == verify[p], f'Roster/fold file differs: {p}')
    roster = pd.DataFrame(json.loads((ROOT / split_path).read_bytes())['training']).astype({'game_id':'int64', 'play_id':'int64'})
    folds = json.loads((ROOT / fold_path).read_bytes())['folds']
    game_fold = {g:i for i, group in enumerate(folds) for g in group}
    require(len(roster) == 12544 and set(roster.week) == set(range(1, 17)) and not roster.duplicated(GAME_KEY).any()
            and len(folds) == 5 and all(len(group) == 48 for group in folds)
            and len(game_fold) == 240 and set(game_fold) == set(roster.game_id), 'Unexpected training universe')
    require(np.array_equal(meta.fold, meta.game_id.map(game_fold)) and not meta.duplicated(TRACK).any()
            and list(geometry) == receipt['recent_features'] and len(geometry.columns) == 195
            and np.array_equal(meta.observations, geometry.observations), 'Geometry or fold alignment differs')
    return older, roster, meta, geometry, {**receipt['hashes'], split_path:verify[split_path], fold_path:verify[fold_path]}


def chart_plays(path, roster):
    require(sha(path) == ASSET_SHA, 'Download the pinned 2023 FTN participation parquet')
    # Select just identifiers for the retained-game membership check, then select
    # only the three oracle columns. No event/outcome, target distance or player identities.
    cols = ['old_game_id', 'play_id', 'nflverse_game_id'] + FIELDS
    ids = roster.game_id.unique().astype(str).tolist()
    chart = pd.read_parquet(path, columns=cols, filters=[('old_game_id', 'in', ids)])
    require(chart.play_id.notna().all() and chart.play_id.mod(1).eq(0).all(), 'Noninteger chart play ID')
    chart = chart.rename(columns={'old_game_id':'game_id'}).astype({'game_id':'int64', 'play_id':'int64'})
    chart = chart.merge(roster[GAME_KEY], on=GAME_KEY, validate='many_to_one', sort=False)
    require(not chart.duplicated(GAME_KEY).any(), 'Ambiguous retained game/play chart key')
    joined = roster[GAME_KEY + ['week']].merge(chart, on=GAME_KEY, validate='one_to_one', how='left', indicator=True)
    joined['matched'] = joined.pop('_merge').eq('both')
    present = joined[joined.matched]
    game = present.nflverse_game_id.str.extract(r'^2023_(\d\d)_[A-Z0-9]+_[A-Z0-9]+$')[0]
    require(game.notna().all() and np.array_equal(game.astype(int), present.week) and
            present.groupby('game_id').nflverse_game_id.nunique().eq(1).all() and
            present.groupby('nflverse_game_id').game_id.nunique().eq(1).all(), 'Chart season, week or game map mismatch')
    for field in FIELDS:
        joined[field] = joined[field].fillna('').str.strip()
        require(set(joined[field]) <= set(CATEGORIES[field]) | {''}, f'Undocumented chart class for {field}')
    return joined


def play_counts(plays):
    return dict(plays=len(plays), games=int(plays.game_id.nunique()), matched=int(plays.matched.sum()),
                all_fields=int(plays[FIELDS].ne('').all(axis=1).sum()),
                missing={k:int(plays[k].eq('').sum()) for k in FIELDS},
                categories={k:{str(c):int(n) for c,n in plays[k].value_counts().items()} for k in FIELDS})


def matrices(meta, geometry, chart):
    ids = meta[GAME_KEY].drop_duplicates().sort_values(GAME_KEY).reset_index(drop=True)
    cohort = ids.merge(chart, on=GAME_KEY, how='left', validate='one_to_one')
    require(cohort.week.notna().all() and not cohort[FIELDS].isna().any().any(), 'Endpoint play outside roster')
    shuffled = cohort.copy()
    for game, group in cohort.groupby('game_id'):
        order = np.random.default_rng(np.random.SeedSequence([20261127, int(game)])).permutation(len(group))
        shuffled.loc[group.index, FIELDS] = group[FIELDS].to_numpy()[order]
    def encode(plays):
        aligned = meta[GAME_KEY + ['week']].merge(plays[GAME_KEY + ['week'] + FIELDS], on=GAME_KEY + ['week'],
                                                 how='left', validate='many_to_one', sort=False)
        require(not aligned[FIELDS].isna().any().any(), 'Chart/geometry alignment failed')
        return {k:np.column_stack([aligned[k].eq(c) for c in choices]) for k,choices in CATEGORIES.items()}
    actual, permuted = encode(cohort), encode(shuffled)
    base = geometry.to_numpy(np.float64)
    def stack(enc, names):
        return np.column_stack([base] + [enc[k] for k in names])
    return cohort, dict(geometry=base, route=stack(actual, ['route']), coverage=stack(actual, FIELDS[1:]),
                        joint=stack(actual, FIELDS), shuffled=stack(permuted, FIELDS))


def forecast(older, meta, features, workers):
    older.INPUT = meta, features
    tasks = list(product([15, 20], range(5), 'xy', ARMS))
    pred = {(end, arm, axis):np.full(len(meta), np.nan) for end, _, axis, arm in tasks}
    costs = []
    with ProcessPoolExecutor(workers, mp_context=mp.get_context('fork')) as executor:
        running = [executor.submit(older.fit, task) for task in tasks]
        for i, f in enumerate(as_completed(running), 1):
            (end, fold, axis, arm), indices, xy, cost = f.result()
            require(np.isnan(pred[end, arm, axis][indices]).all() and meta.iloc[indices].fold.eq(fold).all(),
                    'Overlapping or wrong held-out game coordinates')
            pred[end, arm, axis][indices] = xy
            costs.append(cost)
            if i % 10 == 0:
                print(f'{i}/{len(tasks)} CPU regressions finished', flush=True)
    parts = []
    for end in (15, 20):
        selected = meta.num_frames_output.ge(end).to_numpy()
        frame = meta.loc[selected, TRACK + ['week','fold']].copy().assign(endpoint=end)
        for axis in 'xy':
            frame['truth_' + axis] = meta.loc[selected, f'truth_{end}_{axis}']
            for arm in ARMS:
                values = pred[end, arm, axis]
                require(np.array_equal(np.isfinite(values), selected), 'Endpoint prediction coverage differs')
                frame[f'{arm}_{axis}'] = values[selected]
        parts.append(frame)
    table = pd.concat(parts, ignore_index=True).sort_values(ENDPOINT).reset_index(drop=True)
    original = pd.read_parquet(OLDER / 'oof_predictions.parquet').sort_values(ENDPOINT).reset_index(drop=True)
    for col in ENDPOINT + ['week', 'fold', 'truth_x', 'truth_y']:
        np.testing.assert_array_equal(table[col], original[col])
    delta = float(np.max(np.abs(table[['geometry_x','geometry_y']].to_numpy() - original[['recent_x','recent_y']].to_numpy())))
    require(delta <= 1e-12, f'Geometry control did not reproduce its archived predictions: {delta}')
    return table, costs, delta


def scores(frame):
    y = frame[['truth_x','truth_y']].to_numpy()
    errors = {arm:np.square(frame[[arm+'_x',arm+'_y']].to_numpy() - y).sum(axis=1) for arm in ARMS}
    games = pd.DataFrame(dict(game=frame.game_id, fold=frame.fold, n=1, **errors)).groupby(['game','fold']).sum()
    indices = np.random.default_rng(427).integers(0, len(games), (3000, len(games)))
    def rmse(group, arm):
        return float(np.sqrt(group[arm].sum() / (2 * group.n.sum())))
    denom = 2 * games.n.to_numpy()[indices].sum(axis=1)
    boot = {arm:np.sqrt(games[arm].to_numpy()[indices].sum(axis=1) / denom) for arm in ARMS}
    gains = {}
    for added, control in [(a, 'geometry') for a in ARMS[1:]] + [('joint', 'shuffled')]:
        diff = games[control] - games[added]
        gains[f'{added}_vs_{control}'] = dict(gain_yards=rmse(games, control) - rmse(games, added),
            ci95_yards=np.quantile(boot[control] - boot[added], [.025, .975]).tolist(),
            fold_gains_yards=[rmse(g, control) - rmse(g, added) for _, g in games.groupby('fold')],
            game_wins=int((diff > 0).sum()), game_ties=int((diff == 0).sum()), game_losses=int((diff < 0).sum()))
    return dict(rows=len(frame), games=len(games), plays=len(frame[GAME_KEY].drop_duplicates()),
                tracks=len(frame[TRACK].drop_duplicates()), rmse_yards={a:rmse(games,a) for a in ARMS}, comparisons=gains)


def run(args):
    require(args.workers > 0 and os.environ.get('CUDA_VISIBLE_DEVICES') == '' and
            all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')),
            'Set CUDA_VISIBLE_DEVICES empty and OMP, MKL, OPENBLAS thread counts to one')
    output = args.output.resolve()
    require(output.is_relative_to(RUNTIME) and not output.exists(), 'Use a fresh output directory under runtime/charted_intent')
    require(sha(HERE / 'protocol.md') == PROTOCOL_SHA, 'Frozen charting protocol differs')
    started = time.monotonic()
    older, roster, meta, geometry, hashes = older_inputs()
    chart = chart_plays(args.parquet, roster)
    cohort, features = matrices(meta, geometry, chart)
    table, costs, delta = forecast(older, meta, features, args.workers)
    complete = cohort[GAME_KEY].assign(complete=cohort[FIELDS].ne('').all(axis=1))
    table = table.merge(complete, on=GAME_KEY, how='left', validate='many_to_one', sort=False)
    require(table.complete.notna().all() and not table.duplicated(ENDPOINT).any(), 'Invalid endpoint key or completeness')
    subsets = {k:scores(f) for k,f in [('all',table), ('complete_charts',table[table.complete]),
                                        ('1.5s',table[table.endpoint.eq(15)]), ('2.0s',table[table.endpoint.eq(20)])]}
    primary = subsets['all']['comparisons']['joint_vs_geometry']
    passed = primary['ci95_yards'][0] > 0 and sum(x > 0 for x in primary['fold_gains_yards']) >= 4 and all(
        subsets[e]['comparisons']['joint_vs_geometry']['gain_yards'] > 0 for e in ('1.5s','2.0s')) and (
        subsets['all']['comparisons']['joint_vs_shuffled']['gain_yards'] > 0)
    output.mkdir(parents=True, exist_ok=False)
    dest = output / 'oof_predictions.parquet'
    table.to_parquet(dest, index=False)
    result = dict(passed=bool(passed), outcomes=subsets, retained_roster=play_counts(chart),
                  endpoint_cohort=play_counts(cohort), per_week={int(k):play_counts(g) for k,g in chart.groupby('week')},
                  estimator=older.CONFIG, model_input_dimensions={a:m.shape[1] for a,m in features.items()},
                  dependencies={p:version(p) for p in ('numpy','pandas','pyarrow','scikit-learn','scipy')},
                  cost=dict(wall_seconds=time.monotonic()-started, fits=len(costs), workers=args.workers, threads_per_worker=1,
                            fit_cpu_seconds=sum(c['cpu_seconds'] for c in costs), peak_worker_mib=max(c['worker_max_rss_mib'] for c in costs)),
                  baseline_max_absolute_coordinate_diff_yards=delta, predictions_sha256=sha(dest),
                  attribution='FTN Data via nflverse', source_url=DATA_URL, source_sha256=ASSET_SHA,
                  source_license='https://creativecommons.org/licenses/by-sa/4.0/', older_input_sha256=hashes,
                  older_result_sha256=OLDER_RESULT_SHA, script_sha256=sha(__file__), protocol_sha256=PROTOCOL_SHA)
    (output / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(primary=primary, gate_passed=bool(passed), cost=result['cost'])), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parquet', type=Path, default=RUNTIME / 'participation_2023.parquet')
    parser.add_argument('--output', type=Path, default=RUNTIME / 'screen')
    parser.add_argument('--workers', type=int, default=16)
    run(parser.parse_args())
