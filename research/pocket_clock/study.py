"""Fit the registered within-teacher game splits and keep only compact evidence."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from research.held_game_energy import common as archive
from research.pocket_clock.features import describe
from scripts.analyze_leading import paired_game_bootstrap, pooled_rmse, squared_errors

KEY = archive.KEY
ARMS = ('control', 'path')
PROTOCOL = '7b0cc88c7292046321285c12cc68a8c89ba57e1bb73ca9af4a02b822c67dd2da'
TEACHER = 'cf565047c5d6b60c332be4ae6f29f76bbf07c3154c8bba41aed25e5d8f0eebb3'
sha = archive.folds.file_hash
require = archive.require
OUTPUT = HERE / 'fixed'
PARAMETERS = dict(max_iter=64, max_depth=3, max_leaf_nodes=8, learning_rate=.05,
                  min_samples_leaf=64, l2_regularization=10, max_bins=63,
                  random_state=37, early_stopping=False, loss='squared_error')


def configure():
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and len(os.sched_getaffinity(0)) <= 6,
            'Use a CPU affinity of at most six and hide CUDA')
    require(sha(HERE / 'protocol.md') == PROTOCOL, 'Frozen protocol changed')


def tracks_for_play(game, play, ids, roles, requested, horizon, direction, history, ball):
    common, path, signs = describe(history, ball, roles, requested, horizon, direction)
    select = np.flatnonzero(requested)
    return [(game, play, int(ids[slot]), horizon, roles[slot] == 'Defensive Coverage',
             *signs, common[row], path[row]) for row, slot in enumerate(select)]


def features_from_week(raw):
    raw = raw.sort_values(KEY, ignore_index=True)
    coords = raw[['x', 'y']].to_numpy()
    landing = raw[['ball_land_x', 'ball_land_y']].to_numpy()
    ids, clock = raw.nfl_id.to_numpy(), raw.frame_id.to_numpy()
    roles, wanted = raw.player_role.to_numpy(), raw.player_to_predict.to_numpy()
    horizons, directions = raw.num_frames_output.to_numpy(), raw.play_direction.to_numpy()
    records = []
    for (game, play), rows in raw.groupby(KEY[:2], sort=False).indices.items():
        players = np.unique(ids[rows])
        frames = clock[rows].reshape(len(players), -1)
        steps = frames.shape[1]
        starts = rows[::steps]
        require(np.array_equal(ids[rows], np.repeat(players, steps)) and np.all(frames == frames[:1])
                and np.all(np.diff(frames[0]) == 1), 'Invalid observation grid')
        require(np.all(roles[rows] == np.repeat(roles[starts], steps)) and
                np.all(wanted[rows] == np.repeat(wanted[starts], steps)) and
                np.all(horizons[rows] == horizons[starts[0]]) and
                np.all(directions[rows] == directions[starts[0]]) and
                np.all(landing[rows] == landing[starts[0]]), 'Inconsistent release metadata')
        direction = {'left': -1, 'right': 1}[directions[starts[0]]]
        xy = coords[rows].reshape(len(players), steps, 2)
        ball = landing[starts[0]]
        if direction < 0:
            xy = [120., 53.3] - xy
            ball = [120., 53.3] - ball
        records.extend(tracks_for_play(game, play, players, roles[starts], wanted[starts],
                                       int(horizons[starts[0]]), direction, xy.astype('f4'), ball.astype('f4')))
    return records


def track_frame(records):
    tracks = pd.DataFrame(records, columns=KEY[:3]+['horizon', 'defender', 'sign_x', 'sign_y', 'common', 'path'])
    tracks = tracks.sort_values(KEY[:3], ignore_index=True)
    require(not tracks.duplicated(KEY[:3]).any(), 'Duplicate request track')
    return tracks


def designs(tracks):
    common = np.stack(tracks.common)
    path = np.stack(tracks.path)
    require(np.isfinite(common).all() and np.isfinite(path).all(), 'Nonfinite release features')
    return dict(control=np.column_stack((common, np.zeros_like(path))), path=np.column_stack((common, path)))


def index_rows(tracks, frame):
    horizon = tracks.horizon.to_numpy()
    track = np.repeat(np.arange(len(tracks)), horizon)
    starts = horizon.cumsum() - horizon
    steps = np.arange(len(track)) - starts[track] + 1
    require(np.array_equal(frame[KEY[:3]], tracks[KEY[:3]].to_numpy()[track]) and
            np.array_equal(frame.frame_id, steps), 'Observed request keys disagree with complete row table')
    seconds = steps * .1
    return track, starts, (seconds ** 2 / (1 + seconds))


def splits(plan):
    for fold in plan['folds']:
        number = fold['fold']
        population = np.asarray(sorted(fold['held_out_games']))
        require(len(population) == 80 and len(fold['training_games']) == 160 and
                set(population).isdisjoint(fold['training_games']), 'Overlapping teacher games')
        blocks = np.random.default_rng(8200 + number).permutation(population).reshape(4, 20)
        for block, held in enumerate(blocks):
            yield number, block, np.setdiff1d(population, held), held


def estimate(tracks, matrices, models, memberships):
    result = {arm: np.full((len(tracks), 2), np.nan) for arm in ARMS}
    seen = np.zeros(len(tracks), dtype=int)
    for fold, block, _, held_games in memberships:
        held = tracks.game_id.isin(held_games).to_numpy()
        seen += held
        for defender in (False, True):
            use = held & (tracks.defender.to_numpy() == defender)
            for arm in ARMS:
                for axis in range(2):
                    model = models[fold, block, defender, arm, axis]
                    result[arm][use, axis] = model.predict(matrices[arm][use])
    require(np.all(seen == 1) and all(np.isfinite(v).all() for v in result.values()), 'Incomplete held forecast')
    return result


def digest_array(values):
    return hashlib.sha256(np.ascontiguousarray(values, dtype='<f8').tobytes()).hexdigest()


def fit(out):
    start = time.monotonic()
    require(not out.exists(), 'Choose a fresh directory for a fit')
    receipt = archive.verified_merge()
    require(receipt['teacher_sha256'] == TEACHER, 'Unexpected frozen teachers')
    plan = archive.read(archive.CROSS / 'game_folds.json')
    require(archive.folds.hash_json(plan) == receipt['assignment_sha256'], 'Unexpected game folds')
    manifest, roster = archive.folds.inputs()
    observations = []
    for week, group in roster.groupby('week'):
        observations.extend(features_from_week(archive.weekly('input', week, group, manifest)))
        print('Observed week', week, 'of 16;', len(observations), 'requested tracks', flush=True)
    tracks = track_frame(observations)
    matrices = designs(tracks)
    forecasts = pd.read_parquet(archive.BASE / 'merged/teacher.parquet').sort_values(KEY, ignore_index=True)
    truth = archive.folds.raw_rows(roster, manifest, archive.folds.RAW, coordinates=True)
    require(len(tracks) == 40981 and len(truth) == 498849 and
            truth[KEY+['week']].equals(forecasts[KEY+['week']]) and
            archive.folds.key_hash(truth) == plan['cohort_forecast_keys_sha256'], 'Unexpected retained cohort')
    track, starts, basis = index_rows(tracks, truth)
    sign = tracks[['sign_x', 'sign_y']].to_numpy()[track]
    native = forecasts[['pred_x', 'pred_y']].to_numpy()
    labels = truth[['x', 'y']].to_numpy()
    weight = np.add.reduceat(basis ** 2, starts)
    response = np.add.reduceat((labels - native) * sign * basis[:, None], starts, axis=0) / weight[:, None]
    memberships = list(splits(plan))
    params, groups = {}, []
    for fold, block, fitting_games, held_games in memberships:
        fit_rows = tracks.game_id.isin(fitting_games).to_numpy()
        require(np.all(forecasts.fold[fit_rows[track]] == fold) and
                np.all(forecasts.fold[truth.game_id.isin(held_games)] == fold), 'Teacher mismatch')
        for defender in (False, True):
            use = fit_rows & (tracks.defender.to_numpy() == defender)
            for arm in ARMS:
                for axis in range(2):
                    model = HistGradientBoostingRegressor(**PARAMETERS)
                    params[fold, block, defender, arm, axis] = model.fit(
                        matrices[arm][use], response[use, axis], sample_weight=weight[use])
                    require(model.n_iter_ == 64, 'Wrong tree budget')
        groups.append(dict(fold=fold, block=block, fit_games=fitting_games.tolist(), held_games=held_games.tolist()))
        print('Finished inner split', len(groups), 'of 12', flush=True)
    coefficients = estimate(tracks, matrices, params, memberships)
    predictions = {'native': native, **{a: native + sign * basis[:, None] * c[track] for a,c in coefficients.items()}}
    errors = {a: squared_errors(xy - labels) for a,xy in predictions.items()}
    games = truth.game_id.to_numpy()
    defense = tracks.defender.to_numpy()[track]
    scopes = dict(all=np.ones(len(track), bool), receivers=~defense, defenders=defense,
                  late_defenders=defense & (truth.frame_id.to_numpy() > 10),
                  duration_at_least_3s=matrices['control'][track, 0] >= 3)
    for rec in receipt['fold_receipts']:
        mask = forecasts.fold.to_numpy() == rec['fold']
        require(abs(pooled_rmse(errors['native'][mask]) - rec['raw_rmse_yards']) < 1e-12, 'Native score drift')
        scopes[f"teacher_{rec['fold']}"] = mask
    scores, totals = {}, []
    for scope, use in scopes.items():
        table = pd.DataFrame({a: v[use] for a,v in errors.items()}).assign(rows=1).groupby(games[use]).sum()
        totals.append(table.rename_axis('game_id').reset_index().assign(scope=scope))
        pairs = {}
        for candidate, reference in (('path','control'), ('path','native'), ('control','native')):
            pairs[f'{candidate}_vs_{reference}'] = dict(**paired_game_bootstrap(
                errors[candidate][use], errors[reference][use], games[use], 2000, 0),
                games_won=int((table[candidate] < table[reference]).sum()))
        scores[scope] = dict(rows=int(use.sum()), rmse={a: pooled_rmse(v[use]) for a,v in errors.items()}, pairs=pairs)
    out.mkdir()
    pd.concat(totals).to_csv(out / 'games.csv', index=False, float_format='%.17g')
    model_file = out / 'heads.joblib.gz'
    joblib.dump(params, model_file, compress=('gzip', 3), protocol=5)
    primary = scores['all']['pairs']
    record = dict(protocol=PROTOCOL, teacher=TEACHER, model_sha256=sha(model_file), game_sums=sha(out / 'games.csv'),
                  sources={p: sha(HERE/p) for p in ('study.py', 'features.py')},
                  upstream={p: sha(ROOT/p) for p in ('research/held_game_energy/common.py',
                    'research/crossfit_champion/folds.py','scripts/analyze_leading.py','research/phase_decoder/model.py',
                    'research/origin_innovation/extract.py')}, versions=dict(numpy=np.__version__, pandas=pd.__version__,
                    sklearn=sklearn.__version__, torch=archive.torch.__version__),
                  fit_seconds=time.monotonic()-start, cohort_key_hash=plan['cohort_forecast_keys_sha256'],
                  tracks=len(tracks), plays=len(roster), feature_width=matrices['path'].shape[1], parameters=PARAMETERS,
                  fit_groups=groups, coefficients_sha256={a: digest_array(v) for a,v in coefficients.items()},
                  scores=scores, development_gate=all(primary[a]['improvement_yards'] >= .003 and
                  primary[a]['ci95_low_yards'] > 0 for a in ('path_vs_control','path_vs_native')))
    archive.write(out / 'result.json', record)
    print(json.dumps(scores['all'], indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUTPUT)
    configure()
    fit(parser.parse_args().out)
