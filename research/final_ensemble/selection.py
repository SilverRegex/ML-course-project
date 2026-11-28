"""Frozen, whole-game nested selection for the corrected all-week ensemble.

Only prepare_from_manifest opens raw outcomes, after validating every forecast.
The numerical API accepts already joined, audited tables for deterministic tests.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
KEYS = ['game_id', 'play_id', 'nfl_id', 'frame_id']
META = KEYS + ['week', 'fold', 'role']
FAMILIES = ('native', 'long', 'role')
PRIOR = np.array([.25, .25, .5], dtype=np.float64)
FIXED = {'fallback': PRIOR, 'role_long': np.array([0., .5, .5]),
         'equal_three': np.full(3, 1/3)}
RIDGES = (.01, .1, 1., 10.)
INNER_FOLDS = 5
SPLIT_SEED = 20261128
MIN_GAIN = .001
TIE_YARDS = 1e-12
INPUT_SCHEMA = 'final-ensemble-selection-input-v1'
PREPARED_SCHEMA = 'final-ensemble-prepared-v1'
DECISION_SCHEMA = 'final-ensemble-decision-v1'
PROTOCOL = HERE/'selection_protocol.md'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def _write_json(path, value):
    with Path(path).open('x') as dest:
        json.dump(value, dest, sort_keys=True, indent=2, allow_nan=False)
        dest.write('\n')


def key_hash(frame):
    return hashlib.sha256(frame.sort_values(KEYS)[KEYS].to_numpy(dtype='<i8').tobytes()).hexdigest()


def _path(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT/path


def _game_list(values, name):
    require(isinstance(values, list) and bool(values), f'Empty or invalid {name} games')
    require(all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in values)
            and len(set(values)) == len(values), f'Invalid or duplicate {name} games')
    return set(values)


def _assignment(manifest):
    require(manifest.get('schema') == 'all18-game-folds-v1', 'Expected new all18 game assignment')
    groups = manifest['folds']
    require(len(groups) == 3 and {g['fold'] for g in groups} == {1, 2, 3},
            'Exactly three distinct outer game folds required')
    universe = set()
    by_fold = {}
    for group in groups:
        held = _game_list(group['held_games'], 'held')
        require(not universe & held, 'A held game crosses folds')
        universe.update(held)
        by_fold[group['fold']] = group
    for group in groups:
        fit = _game_list(group['fit_games'], 'fitting')
        require(fit == universe - set(group['held_games']), 'Fitting games differ from exact complement')
    require(len(universe) == manifest['games']
            and sum(g['held_rows'] for g in groups) == manifest['rows']
            and sum(g['held_plays'] for g in groups) == manifest['plays'],
            'Assignment population totals differ')
    return by_fold


def _check_frame(frame, columns):
    require(set(META + columns) <= set(frame), 'Missing keys, metadata or coordinates')
    require(len(frame) > 0 and not frame.duplicated(KEYS).any(), 'Empty or duplicate original keys')
    require(all(pd.api.types.is_integer_dtype(frame[k]) and not pd.api.types.is_bool_dtype(frame[k])
                for k in KEYS + ['week', 'fold']), 'Keys, weeks and folds must be integers')
    require(not frame[META].isna().any().any() and frame[KEYS].gt(0).all().all()
            and frame.week.between(1, 18).all(), 'Invalid original keys or metadata')
    require(set(frame.role) <= {'Targeted Receiver', 'Defensive Coverage'}, 'Unexpected forecast role')
    require(np.isfinite(frame[columns].to_numpy(dtype=np.float64)).all(), 'Nonfinite forecast coordinates')
    require(frame.groupby('game_id')[['fold', 'week']].nunique().eq(1).all().all(),
            'A game crosses folds or weeks')
    require(frame.groupby(KEYS[:3]).role.nunique().eq(1).all(), 'A player changes role within a play')


@dataclass
class PreparedOOF:
    frame: pd.DataFrame
    manifest: dict[str, Any]
    receipts: list[dict[str, Any]]
    inputs: dict[str, Any] | None = None

    @property
    def reflected(self):
        return 'native_flip_x' in self.frame


@dataclass
class SelectionDecision:
    report: dict[str, Any]
    outer_predictions: pd.DataFrame
    game_sums: pd.DataFrame


def prepare(frame, *, manifest, receipts):
    """Validate exact OOF identity and coverage, without reading files or labels."""
    groups = _assignment(manifest)
    columns = [f'{family}_{axis}' for family in FAMILIES for axis in 'xy']
    reflected = [f'{family}_flip_{axis}' for family in FAMILIES for axis in 'xy']
    require(not set(reflected) & set(frame) or set(reflected) <= set(frame),
            'Partial reflection coverage')
    if set(reflected) <= set(frame):
        columns += reflected
    _check_frame(frame, columns + ['x', 'y'])
    frame = frame.sort_values(KEYS, ignore_index=True).copy()
    require(len(frame) == manifest['rows'] and frame.game_id.nunique() == manifest['games']
            and len(frame[KEYS[:2]].drop_duplicates()) == manifest['plays'],
            'Incomplete or extra pooled original keys')
    expected = {(family, fold) for family in FAMILIES for fold in groups}
    require(len(receipts) == 9 and {(r['family'], r['fold']) for r in receipts} == expected,
            'Incomplete or duplicate family/fold receipts')
    for fold, group in groups.items():
        part = frame.loc[frame.fold.eq(fold)]
        require(set(map(int, part.game_id)) == set(group['held_games'])
                and len(part) == group['held_rows'] and key_hash(part) == group['held_keys_sha256']
                and len(part[KEYS[:2]].drop_duplicates()) == group['held_plays'],
                'Held-game identity or complete key coverage differs')
        norms = set()
        for record in (r for r in receipts if r['fold'] == fold):
            require(record['smoke'] is False and type(record['seed']) is int and record['seed'] == 0,
                    'Smoke or nonzero-seed OOF receipt')
            fit, held = (_game_list(record[k], k) for k in ('fit_games', 'held_games'))
            require(not fit & held and fit == set(group['fit_games']) and held == set(group['held_games']),
                    'Receipt fitting/held-game membership differs')
            require(record['rows'] == len(part) and record['keys_sha256'] == key_hash(part),
                    'Receipt original key coverage differs')
            norms.add(record['normalization_sha256'])
        require(len(norms) == 1 and all(isinstance(v, str) and len(v) == 64 for v in norms),
                'Families do not share the same fitting-only fold normalization')
    return PreparedOOF(frame, manifest, list(receipts))


def _solve_simplex(gram, ridge, prior=PRIOR):
    """Solve the three-variable strictly convex quadratic on every simplex face."""
    gram = np.asarray(gram, dtype=np.float64)
    prior = np.asarray(prior, dtype=np.float64)
    require(gram.shape == (3, 3) and prior.shape == (3,) and np.isfinite(gram).all()
            and np.isfinite(prior).all() and ridge > 0 and np.isfinite(ridge), 'Invalid ridge problem')
    require((prior >= 0).all() and np.isclose(prior.sum(), 1), 'Invalid simplex prior')
    matrix = (gram + gram.T)/2 + ridge*np.eye(3)
    linear = ridge*prior
    best = None
    for size in range(1, 4):
        for active in combinations(range(3), size):
            ix = np.array(active)
            block = matrix[np.ix_(ix, ix)]
            kkt = np.block([[block, np.ones((size, 1))], [np.ones((1, size)), np.zeros((1, 1))]])
            values = np.linalg.solve(kkt, np.r_[linear[ix], 1.])[:size]
            if values.min() < -1e-10:
                continue
            weights = np.zeros(3)
            weights[ix] = np.maximum(values, 0.)
            weights /= weights.sum()
            objective = float(weights @ gram @ weights + ridge*np.square(weights - prior).sum())
            if best is None or objective < best[0]:
                best = (objective, weights)
    require(best is not None and np.isfinite(best[0]), 'Simplex quadratic has no finite solution')
    return best[1]


def fit_simplex(predictions, truth, ridge):
    """Fit global XY-shared weights; predictions have shape [requests, families, 2]."""
    prediction = np.asarray(predictions, dtype=np.float64)
    target = np.asarray(truth, dtype=np.float64)
    require(prediction.ndim == 3 and prediction.shape[1:] == (3, 2)
            and target.shape == (len(prediction), 2) and len(target) > 0
            and np.isfinite(prediction).all() and np.isfinite(target).all(), 'Invalid coefficient fitting arrays')
    residual = prediction - target[:, None, :]
    gram = np.einsum('nfc,ngc->fg', residual, residual)/(2*len(target))
    return _solve_simplex(gram, ridge)


def _predictions(frame, reflected=False):
    values = np.stack([frame[[f'{f}_x', f'{f}_y']].to_numpy(dtype=np.float64) for f in FAMILIES], axis=1)
    if reflected:
        flip = np.stack([frame[[f'{f}_flip_x', f'{f}_flip_y']].to_numpy(dtype=np.float64)
                         for f in FAMILIES], axis=1)
        values = .5*(values + flip)
    return values


def _statistics(frame, predictions):
    games = frame.groupby(['fold', 'week', 'game_id'], sort=True).size().rename('rows').reset_index()
    require(games.game_id.is_unique, 'A game crosses source folds')
    lookup = pd.Series(np.arange(len(games)), index=games.game_id)
    index = frame.game_id.map(lookup).to_numpy(dtype=np.int64)
    residual = predictions - frame[['x', 'y']].to_numpy(dtype=np.float64)[:, None, :]
    sums = np.empty((len(games), 3, 3), dtype=np.float64)
    for i in range(3):
        for j in range(i, 3):
            value = np.bincount(index, weights=(residual[:, i]*residual[:, j]).sum(1), minlength=len(games))
            sums[:, i, j] = sums[:, j, i] = value
    return games, sums


def inner_game_folds(games):
    """Outcome-free five-way grouping, balancing rows within source-fold/week quotas."""
    require(games.game_id.is_unique and len(games) >= INNER_FOLDS, 'At least five unique inner games required')
    assigned = pd.Series(-1, index=games.game_id, dtype=np.int64)
    loads = np.zeros(INNER_FOLDS, dtype=np.int64)
    offset = 0
    for _, group in games.groupby(['fold', 'week'], sort=True):
        n = len(group)
        quota = [n//INNER_FOLDS + int((i-offset) % INNER_FOLDS < n % INNER_FOLDS)
                 for i in range(INNER_FOLDS)]
        offset = (offset+n) % INNER_FOLDS
        ordered = sorted(group.itertuples(index=False),
                         key=lambda r: (-int(r.rows), digest([SPLIT_SEED, int(r.game_id)])))
        for record in ordered:
            chosen = min((i for i in range(INNER_FOLDS) if quota[i]), key=lambda i: (loads[i], i))
            assigned.loc[record.game_id] = chosen
            loads[chosen] += int(record.rows)
            quota[chosen] -= 1
    require(set(assigned) == set(range(INNER_FOLDS)), 'Empty inner game fold')
    return games.game_id.map(assigned).to_numpy(dtype=np.int64)


def _fit_games(games, sums, mask, ridge):
    coordinates = 2*int(games.loc[mask, 'rows'].sum())
    require(coordinates > 0, 'Empty coefficient fitting games')
    return _solve_simplex(sums[mask].sum(0)/coordinates, ridge)


def _weighted_errors(sums, weights):
    result = np.einsum('f,gfh,h->g', weights, sums, weights)
    require(np.isfinite(result).all() and result.min() >= -1e-9, 'Invalid game squared error')
    return np.maximum(result, 0.)


def _choose_ridge(games, sums):
    assignment = inner_game_folds(games)
    errors = np.zeros(len(RIDGES))
    audits = []
    for inner in range(INNER_FOLDS):
        held = assignment == inner
        fit = ~held
        record = {'inner_fold': inner+1, 'fit_games': sorted(map(int, games.loc[fit, 'game_id'])),
                  'held_games': sorted(map(int, games.loc[held, 'game_id'])), 'weights_by_ridge': {}}
        for i, ridge in enumerate(RIDGES):
            weights = _fit_games(games, sums, fit, ridge)
            errors[i] += _weighted_errors(sums[held], weights).sum()
            record['weights_by_ridge'][str(ridge)] = weights.tolist()
        audits.append(record)
    scores = np.sqrt(errors/(2*games.rows.sum()))
    best = float(scores.min())
    selected = max(i for i in range(len(RIDGES)) if scores[i] <= best+TIE_YARDS)
    return RIDGES[selected], {'ridge_grid': list(RIDGES), 'coordinate_rmse_yards':
                             {str(r): float(s) for r, s in zip(RIDGES, scores)},
                             'selected_ridge': RIDGES[selected], 'splits': audits}


def _paired_games(games, errors, baseline, *, resamples=2000, seed=0):
    require(isinstance(resamples, int) and resamples >= 2, 'At least two game-bootstrap draws required')
    names = list(errors)
    require(baseline in names and len(games) > 0 and games.game_id.is_unique, 'Invalid paired game population')
    values = np.column_stack([2*games.rows.to_numpy(), *(np.asarray(errors[name]) for name in names)])
    require(np.isfinite(values).all() and (values[:, 0] > 0).all() and (values[:, 1:] >= 0).all(),
            'Invalid game coordinate counts or error sums')
    generator = np.random.default_rng(seed)
    totals = np.zeros((resamples, len(names)+1))
    for _, group in games.reset_index(drop=True).groupby('fold', sort=True):
        part = values[group.index]
        draws = generator.integers(len(part), size=(resamples, len(part)))
        totals += part[draws].sum(1)
    point = np.sqrt(values[:, 1:].sum(0)/values[:, 0].sum())
    draws = np.sqrt(totals[:, 1:]/totals[:, :1])
    base = names.index(baseline)
    comparisons = {}
    for i, name in enumerate(names):
        gain = draws[:, base]-draws[:, i]
        lo, hi = np.quantile(gain, [.025, .975])
        comparisons[name] = dict(improvement_yards=float(point[base]-point[i]),
                                 ci95_low_yards=float(lo), ci95_high_yards=float(hi),
                                 games_won=int((values[:, i+1] < values[:, base+1]).sum()))
    return dict(rows=int(games.rows.sum()), coordinates=int(values[:, 0].sum()), games=len(games),
                rmse_yards=dict(zip(names, map(float, point))), baseline=baseline, comparisons=comparisons,
                resamples=resamples, seed=seed, bootstrap='Paired whole games, stratified by original held fold')


def paired_summary(frame, predictions, *, baseline='fallback', resamples=2000, seed=0):
    """Coordinate-pooled paired intervals; unequal game sizes retain their actual counts."""
    _check_frame(frame, ['x', 'y'])
    require(frame.groupby('game_id').fold.nunique().eq(1).all(), 'A game crosses held folds')
    games = frame.groupby(['fold', 'game_id'], sort=True).size().rename('rows').reset_index()
    target = frame[['x', 'y']].to_numpy(dtype=np.float64)
    errors = {}
    grouped = frame.game_id
    for name, value in predictions.items():
        value = np.asarray(value, dtype=np.float64)
        require(value.shape == target.shape and np.isfinite(value).all(), 'Invalid paired prediction arrays')
        sse = pd.Series(np.square(value-target).sum(1), index=frame.index).groupby(grouped).sum()
        errors[name] = games.game_id.map(sse).to_numpy()
    result = _paired_games(games, errors, baseline, resamples=resamples, seed=seed)
    for name, values in errors.items():
        games[name+'_sse'] = values
    games['coordinates'] = 2*games.rows
    return result, games


def _passes(comparison):
    return comparison['improvement_yards'] >= MIN_GAIN and comparison['ci95_low_yards'] > 0


def _view_gate(games, statistics, *, resamples, seed):
    if 'reflection_average' not in statistics:
        return 'original', {'selected_view': 'original', 'available': False}
    errors = {name: _weighted_errors(sums, PRIOR) for name, sums in statistics.items()}
    score = _paired_games(games, errors, 'original', resamples=resamples, seed=seed)
    selected = 'reflection_average' if _passes(score['comparisons']['reflection_average']) else 'original'
    return selected, dict(selected_view=selected, available=True, fixed_weights=PRIOR.tolist(), score=score)


def final_decision(prepared, *, resamples=2000, seed=0):
    """Evaluate nested rules, apply locked gates, and fit final all-OOF weights once."""
    validated = prepare(prepared.frame, manifest=prepared.manifest, receipts=prepared.receipts)
    frame = validated.frame
    original = _predictions(frame)
    games, original_stats = _statistics(frame, original)
    statistics = {'original': original_stats}
    if validated.reflected:
        _, statistics['reflection_average'] = _statistics(frame, _predictions(frame, True))
    output = frame[META + ['x', 'y']].copy()
    output[['original_fallback_x', 'original_fallback_y']] = np.einsum('nfc,f->nc', original, PRIOR)
    if validated.reflected:
        output[['reflection_fallback_x', 'reflection_fallback_y']] = np.einsum(
            'nfc,f->nc', _predictions(frame, True), PRIOR)
    outer_audits = []
    for outer in sorted(games.fold.unique()):
        held = games.fold.eq(outer).to_numpy()
        fit = ~held
        fit_games = games.loc[fit].reset_index(drop=True)
        fit_statistics = {name: values[fit] for name, values in statistics.items()}
        view, gate = _view_gate(fit_games, fit_statistics, resamples=resamples, seed=seed)
        ridge, inner = _choose_ridge(fit_games, fit_statistics[view])
        weights = _fit_games(games, statistics[view], fit, ridge)
        rows = frame.fold.eq(outer)
        prediction = _predictions(frame.loc[rows], reflected=view == 'reflection_average')
        for name, fixed in {**FIXED, 'learned': weights}.items():
            output.loc[rows, [name+'_x', name+'_y']] = np.einsum('nfc,f->nc', prediction, fixed)
        for i, family in enumerate(FAMILIES):
            output.loc[rows, [family+'_family_x', family+'_family_y']] = prediction[:, i]
        outer_audits.append(dict(outer_fold=int(outer),
            fit_games=sorted(map(int, games.loc[fit, 'game_id'])),
            held_games=sorted(map(int, games.loc[held, 'game_id'])), reflection_gate=gate,
            selected_view=view, selected_ridge=ridge, weights=weights.tolist(), inner=inner))
    names = ['original_fallback'] + (['reflection_fallback'] if validated.reflected else [])
    names += list(FIXED) + ['learned'] + [f+'_family' for f in FAMILIES]
    predictions = {name: output[[name+'_x', name+'_y']].to_numpy() for name in names}
    primary, game_sums = paired_summary(frame, predictions, resamples=resamples, seed=seed)
    fold_scores = {}
    for outer in sorted(frame.fold.unique()):
        rows = frame.fold.eq(outer).to_numpy()
        fold_scores[str(int(outer))], _ = paired_summary(frame.loc[rows],
            {name: values[rows] for name, values in predictions.items()}, resamples=resamples, seed=seed)
    candidates = ['role_long', 'equal_three', 'learned']
    promoted = [name for name in candidates if _passes(primary['comparisons'][name])]
    chosen = 'fallback'
    if promoted:
        minimum = min(primary['rmse_yards'][name] for name in promoted)
        chosen = next(name for name in candidates if name in promoted
                      and primary['rmse_yards'][name] <= minimum+TIE_YARDS)
    final_view, final_gate = _view_gate(games, statistics, resamples=resamples, seed=seed)
    ridge, final_inner = _choose_ridge(games, statistics[final_view])
    final_weights = _fit_games(games, statistics[final_view], np.ones(len(games), dtype=bool), ridge)
    weights = final_weights if chosen == 'learned' else FIXED[chosen]
    report = dict(schema=DECISION_SCHEMA, family_order=list(FAMILIES), selected_rule=chosen,
        selected_weights=weights.tolist(), selected_view=final_view,
        reflection_average=final_view == 'reflection_average', final_seed_rule='Equal mean of seeds 0, 1, 2 within each family',
        primary=primary, fold_scores=fold_scores, outer_splits=outer_audits,
        promotion=dict(minimum_gain_yards=MIN_GAIN, strictly_positive_lower95=True,
                       qualified=promoted, tie_order=candidates, default='fallback'),
        final_reflection_gate=final_gate,
        final_learned_fit=dict(weights=final_weights.tolist(), ridge=ridge,
                               fitting_games=sorted(map(int, games.game_id)), inner=final_inner,
                               full_oof_fits=1, fitting_score_reported=False),
        assignment_sha256=digest(prepared.manifest), protocol_sha256=sha(PROTOCOL),
        input_manifest_sha256=digest(prepared.inputs) if prepared.inputs is not None else None,
        selection_source_sha256=sha(Path(__file__)),
        interpretation='Conditional meta-CV on historically explored, cross-fitted base models; '
          'base-model training overlaps outer games. Selection intervals are not adjusted for multiple candidates '
          'and condition on fitted seed-0 models. No final in-sample fitted-weight score is used.')
    return SelectionDecision(report, output, game_sums)


def _artifact(entry, group, assignment):
    directory = _path(entry['directory'])
    family, fold = entry['family'], entry['fold']
    files = {'identity': 'identity.json', 'fit': 'fit.json', 'normalization': 'normalization.json',
             'predictions': 'predictions.parquet', 'seal': 'seal.json'}
    for label, filename in files.items():
        require(sha(directory/filename) == entry[label+'_sha256'], f'Changed {family}/fold {fold} {label}')
    identity, fit, normalization, seal = (read(directory/files[name])
                                        for name in ('identity', 'fit', 'normalization', 'seal'))
    require(identity['smoke'] is False and seal['smoke'] is False and fit['smoke'] is False,
            'Smoke forecasts cannot enter final selection')
    require((identity['model'], identity['seed'], identity['fold']) == (family, 0, fold)
            and (seal['family'], seal['fold']) == (family, fold), 'Wrong family, seed or fold identity')
    require(identity['fit_games'] == group['fit_games'] and identity['held_games'] == group['held_games']
            and seal['training_games'] == group['fit_games'] and seal['held_games'] == group['held_games'],
            'Artifact fitting/held-game membership differs')
    require(identity['fit_plays'] == group['fit_plays'] and identity['held_plays'] == group['held_plays']
            and identity['fit_keys_sha256'] == group['fit_keys_sha256']
            and identity['held_play_keys_sha256'] == group['held_play_keys_sha256'], 'Artifact play cohort differs')
    require(identity['cache_sha256'] == assignment['cache_sha256'], 'Artifact parent cache differs')
    sources = identity['source_sha256']
    require(bool(sources), 'Missing frozen producer source digests')
    for name, value in sources.items():
        require(sha(_path(name)) == value, f'Changed frozen producer source: {name}')
    norm_hash = normalization['contract_sha256']
    require(norm_hash == digest({k: v for k, v in normalization.items() if k != 'contract_sha256'})
            and norm_hash == identity['normalization_sha256'] == fit['normalization_sha256']
            and normalization['assignment_sha256'] == digest(assignment), 'Normalization contract provenance differs')
    split = normalization['split']
    require(split['training_keys_sha256'] == group['fit_keys_sha256']
            and split['validation_keys_sha256'] == group['held_play_keys_sha256']
            and split['training_plays'] == group['fit_plays'] and split['validation_plays'] == group['held_plays']
            and split['training_games'] == len(group['fit_games']), 'Normalization uses a different fitting cohort')
    steps = group['fit_plays']//64
    require(identity['epochs'] == 120 and identity['ema_start'] == 30 and identity['steps_per_pass'] == steps
            and identity['selection'] == 'fixed_final_ema' and identity['precision'] == 'float32'
            and identity['loss'] == ('temporal_huber' if family == 'role' else 'gaussian')
            and fit['final_pass'] == 120 and fit['updates'] == 120*steps
            and fit['ema_updates'] == 90*steps and fit['skipped_updates'] == 0, 'Wrong fixed-final fitting budget')
    require(fit['identity_sha256'] == entry['identity_sha256']
            and seal['identity_sha256'] == entry['identity_sha256']
            and seal['fit_sha256'] == entry['fit_sha256']
            and seal['points_sha256'] == entry['predictions_sha256']
            and fit['final_sha256'] == sha(directory/'final.pt'), 'Broken fit/forecast receipt binding')
    if family == 'role':
        _role_head_bindings(directory, seal, identity, fit, normalization, group)
    table = pd.read_parquet(directory/'predictions.parquet').sort_values(KEYS, ignore_index=True)
    columns = ['pred_x', 'pred_y']
    require(not {'flip_x', 'flip_y'} & set(table) or {'flip_x', 'flip_y'} <= set(table),
            'Partial reflection coordinates')
    if 'flip_x' in table:
        columns += ['flip_x', 'flip_y']
    _check_frame(table, columns)
    require(set(table.fold) == {fold} and set(map(int, table.game_id)) == set(group['held_games'])
            and len(table) == seal['rows'] == group['held_rows']
            and key_hash(table) == seal['keys_sha256'] == group['held_keys_sha256']
            and len(table[KEYS[:2]].drop_duplicates()) == group['held_plays'], 'Incomplete artifact original keys')
    receipt = dict(family=family, fold=fold, smoke=False, seed=0, fit_games=identity['fit_games'],
                   held_games=identity['held_games'], rows=len(table), keys_sha256=key_hash(table),
                   normalization_sha256=norm_hash)
    return table, receipt


def _role_head_bindings(directory, seal, identity, fit, normalization, group):
    bound = seal['bound_files']
    require({'heads/fit.json', 'heads/moving.pt', 'heads/player_energy.pt'} <= set(bound),
            'Role forecast does not bind both refitted heads')
    for name, value in bound.items():
        path = Path(name)
        require(not path.is_absolute() and '..' not in path.parts, 'Invalid role-bound relative path')
        require(sha(directory/path) == value, f'Changed role forecast dependency: {name}')
    receipt = read(directory/'heads/fit.json')
    require(receipt['schema'] == 'final-ensemble-heads-v1'
            and receipt['receipt_sha256'] == digest({k: v for k, v in receipt.items() if k != 'receipt_sha256'}),
            'Role head receipt checksum differs')
    require(receipt['smoke'] is False and receipt['seed'] == 0 and receipt['fold'] == identity['fold']
            and receipt['fit_game_ids'] == group['fit_games'] and receipt['held_game_ids'] == group['held_games']
            and receipt['role_sha256'] == fit['final_sha256']
            and receipt['normalization_sha256'] == digest(normalization)
            and receipt['training']['plays'] == group['fit_plays']
            and receipt['training']['games'] == len(group['fit_games']), 'Role heads use a different fitting cohort')
    require(receipt['recipe']['moving']['passes'] == 12 and receipt['recipe']['moving']['seed'] == 731
            and receipt['recipe']['player_energy']['passes'] == 8
            and receipt['recipe']['player_energy']['seed'] == 37
            and receipt['recipe']['partial_minibatch'] == 'include', 'Role head recipe differs')
    for name, passes in (('moving', 12), ('player_energy', 8)):
        result = receipt[name]
        require(result['checkpoint_sha256'] == bound['heads/'+name+'.pt']
                and len(result['epochs']) == passes
                and [e['epoch'] for e in result['epochs']] == list(range(1, passes+1))
                and all(e['rows'] == receipt['training']['rows'] for e in result['epochs'])
                and result['updates'] == sum(e['updates'] for e in result['epochs']),
                'Role head budget or complete fitting-row coverage differs')


def _load_truth(assignment):
    # No load_view call: selection neither fits nor writes normalizers.
    from research.final_ensemble import common
    held_rosters = []
    for group in assignment['folds']:
        manifest, held = common.forecast_view(dict(smoke=False, held_games=group['held_games'],
            held_play_keys_sha256=group['held_play_keys_sha256'], fit_games=group['fit_games']))
        held_rosters.append(held)
    roster = pd.concat(held_rosters, ignore_index=True)
    require(common.digest(common.play_keys(roster)) == assignment['population_sha256'], 'Raw label population differs')
    return common.raw_labels(roster, manifest)


def prepare_from_manifest(path):
    """Check all nine sealed inputs before opening any outcome coordinates."""
    inputs = read(path)
    require(inputs.get('schema') == INPUT_SCHEMA, 'Wrong selection input schema')
    require(inputs['selection_protocol_sha256'] == sha(PROTOCOL)
            and inputs['selection_source_sha256'] == sha(Path(__file__)), 'Selection protocol or source changed')
    assignment_path = _path(inputs['assignment'])
    require(sha(assignment_path) == inputs['assignment_sha256'], 'Changed game assignment')
    assignment = read(assignment_path)
    groups = _assignment(assignment)
    require((assignment['plays'], assignment['games'], assignment['rows']) == (14103, 272, 561607),
            'Selection requires the new complete all18 population')
    entries = inputs['artifacts']
    require(len(entries) == 9 and {(e['family'], e['fold']) for e in entries}
            == {(family, fold) for family in FAMILIES for fold in groups}, 'Expected all nine family/fold artifacts')
    require(len({_path(e['directory']).resolve() for e in entries}) == 9, 'Duplicate artifact directory')
    tables = {family: [] for family in FAMILIES}
    receipts = []
    reflection_files = []
    for entry in entries:
        table, receipt = _artifact(entry, groups[entry['fold']], assignment)
        tables[entry['family']].append(table)
        receipts.append(receipt)
        reflection_files.append('flip_x' in table)
    require(len(set(reflection_files)) == 1, 'Partial reflection coverage across family/fold files')
    wide = None
    reflection = []
    for family in FAMILIES:
        table = pd.concat(tables[family], ignore_index=True).sort_values(KEYS, ignore_index=True)
        _check_frame(table, ['pred_x', 'pred_y'])
        reflection.append('flip_x' in table and table[['flip_x', 'flip_y']].notna().all().all())
        if wide is None:
            wide = table[META].copy()
        require(wide[META].equals(table[META]), 'Family original keys or metadata differ')
        wide[[family+'_x', family+'_y']] = table[['pred_x', 'pred_y']].to_numpy()
        if reflection[-1]:
            wide[[family+'_flip_x', family+'_flip_y']] = table[['flip_x', 'flip_y']].to_numpy()
    require(len(set(reflection)) == 1, 'Partial reflection coverage across family/fold files')
    # All forecast, membership and normalization checks precede the label read.
    placeholder = wide.assign(x=0., y=0.)
    prepare(placeholder, manifest=assignment, receipts=receipts)
    truth = _load_truth(assignment).sort_values(KEYS, ignore_index=True)
    require(wide[KEYS+['week']].equals(truth[KEYS+['week']]), 'Labels differ from complete sealed original keys')
    wide[['x', 'y']] = truth[['x', 'y']].to_numpy()
    prepared = prepare(wide, manifest=assignment, receipts=receipts)
    prepared.inputs = inputs
    return prepared


def seal_input_manifest(runtime, assignment_path=HERE/'game_folds.json'):
    """Construct the input hash manifest without reading labels or scores."""
    runtime, assignment_path = Path(runtime), Path(assignment_path)
    entries = []
    for fold in (1, 2, 3):
        for family in FAMILIES:
            directory = runtime/f'fold_{fold}'/f'{family}_seed0'
            entry = dict(family=family, fold=fold, directory=str(directory.resolve()))
            for label, filename in {'identity': 'identity.json', 'fit': 'fit.json',
                                    'normalization': 'normalization.json', 'predictions': 'predictions.parquet',
                                    'seal': 'seal.json'}.items():
                entry[label+'_sha256'] = sha(directory/filename)
            entries.append(entry)
    return dict(schema=INPUT_SCHEMA, assignment=str(assignment_path.resolve()),
                assignment_sha256=sha(assignment_path), artifacts=entries,
                selection_protocol_sha256=sha(PROTOCOL), selection_source_sha256=sha(Path(__file__)))


def save_prepared(prepared, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    prepared.frame.to_parquet(output/'oof.parquet', index=False)
    _write_json(output/'assignment.json', prepared.manifest)
    _write_json(output/'receipts.json', prepared.receipts)
    _write_json(output/'inputs.json', prepared.inputs)
    _write_json(output/'prepared.json', dict(schema=PREPARED_SCHEMA,
        files={name: sha(output/name) for name in ('oof.parquet', 'assignment.json', 'receipts.json', 'inputs.json')},
        protocol_sha256=sha(PROTOCOL), selection_source_sha256=sha(Path(__file__))))


def load_prepared(directory):
    directory = Path(directory)
    receipt = read(directory/'prepared.json')
    require(receipt['schema'] == PREPARED_SCHEMA and receipt['protocol_sha256'] == sha(PROTOCOL)
            and receipt['selection_source_sha256'] == sha(Path(__file__)), 'Prepared protocol or source changed')
    require(set(receipt['files']) == {'oof.parquet', 'assignment.json', 'receipts.json', 'inputs.json'}
            and all(sha(directory/name) == value for name, value in receipt['files'].items()), 'Changed prepared files')
    result = prepare(pd.read_parquet(directory/'oof.parquet'), manifest=read(directory/'assignment.json'),
                     receipts=read(directory/'receipts.json'))
    result.inputs = read(directory/'inputs.json')
    return result


def save_decision(decision, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    decision.outer_predictions.to_parquet(output/'outer_predictions.parquet', index=False)
    decision.game_sums.to_csv(output/'game_sums.csv', index=False, float_format='%.17g')
    report = dict(decision.report, output_files={name: sha(output/name)
                  for name in ('outer_predictions.parquet', 'game_sums.csv')})
    _write_json(output/'decision.json', report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    freeze = sub.add_parser('freeze-inputs')
    freeze.add_argument('--runtime', type=Path, required=True)
    freeze.add_argument('--assignment', type=Path, default=HERE/'game_folds.json')
    freeze.add_argument('--output', type=Path, required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('--manifest', type=Path, required=True)
    prep.add_argument('--output', type=Path, required=True)
    decide = sub.add_parser('decide')
    decide.add_argument('--prepared', type=Path, required=True)
    decide.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.action == 'freeze-inputs':
        _write_json(args.output, seal_input_manifest(args.runtime, args.assignment))
    elif args.action == 'prepare':
        prepared = prepare_from_manifest(args.manifest)
        save_prepared(prepared, args.output)
        print(json.dumps(dict(rows=len(prepared.frame), games=prepared.frame.game_id.nunique(),
                              reflected=prepared.reflected, output=str(args.output))), flush=True)
    else:
        decision = final_decision(load_prepared(args.prepared))
        save_decision(decision, args.output)
        print(json.dumps({k: decision.report[k] for k in ('selected_rule', 'selected_weights', 'selected_view', 'primary')},
                         indent=2), flush=True)


if __name__ == '__main__':
    main()
