"""Rebuild the forecasts in a label-blocked child and independently score by game."""
import argparse
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time
import traceback

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from research.pocket_clock import study


def raw_forecasts(out, pipe):
    try:
        study.configure()
        archive = study.archive
        archive.torch.set_num_threads(min(len(os.sched_getaffinity(0)), 4))
        archive.torch.set_num_interop_threads(1)
        archive.torch.use_deterministic_algorithms(True)
        sys.path.insert(0, str(ROOT / 'research/episodic_release_adapter'))
        from predict import seal

        fit = archive.read(out / 'result.json')
        assert study.sha(out / 'heads.joblib.gz') == fit['model_sha256']
        models = joblib.load(out / 'heads.joblib.gz')
        teachers = [archive.teacher(number, False) for number in (1, 2, 3)]
        inputs = [archive.folds.RAW / f'input_2023_w{w:02}.csv' for w in range(1, 17)]
        allowed = inputs + [archive.SOURCE, Path(sys.base_prefix), ROOT / '.venv-neural',
                            Path('/usr/lib'), Path('/usr/share/zoneinfo'),
                            Path('/sys/devices/system/cpu'), Path('/proc/cpuinfo')]
        abi = seal(allowed)
        for path in (archive.folds.RAW / 'output_2023_w01.csv', archive.folds.CACHE / 'data.pkl',
                     archive.folds.RAW / 'input_2023_w17.csv', archive.BASE / 'merged/teacher.parquet'):
            try:
                path.read_bytes()
            except PermissionError:
                pass
            else:
                raise RuntimeError(f'Forecast process can open {path}')

        records, points = [], {}
        for info, model, receipt in teachers:
            manifest, _, _, held, _, _, contract = info
            count = 0
            for play, _, native, sign in archive.chunks(held, manifest, model, contract):
                ids = play.info.nfl_id.to_numpy()
                records.extend(study.tracks_for_play(play.game, play.play, ids, play.info.player_role.to_numpy(),
                    play.info.player_to_predict.to_numpy(), play.horizon, sign, play.history[:, :, :2], play.ball))
                for player, xy in zip(play.ids, native, strict=True):
                    key = (play.game, play.play, player)
                    assert key not in points
                    points[key] = xy
                count += 1
                if count % 1000 == 0:
                    print('Raw replay, teacher', receipt['fold'], 'completed', count, 'plays', flush=True)
            assert count == receipt['held_out_plays']
        tracks = study.track_frame(records)
        native = np.concatenate([points[key] for key in tracks[study.KEY[:3]].itertuples(index=False, name=None)])
        designs = study.designs(tracks)
        corrections = {arm: np.full((len(tracks), 2), np.nan) for arm in study.ARMS}
        for group in fit['fit_groups']:
            test = tracks.game_id.isin(group['held_games']).to_numpy()
            assert len(set(group['fit_games'])) == 60 and len(set(group['held_games'])) == 20
            assert set(group['fit_games']).isdisjoint(group['held_games'])
            for role in (True, False):
                mask = test & (tracks.defender.to_numpy() == role)
                for arm in study.ARMS:
                    assert np.isnan(corrections[arm][mask]).all()
                    model_key = group['fold'], group['block'], role, arm
                    corrections[arm][mask] = np.column_stack([
                        models[model_key+(axis,)].predict(designs[arm][mask]) for axis in (0, 1)])
        h = tracks.horizon.to_numpy()
        signs = tracks[['sign_x','sign_y']].to_numpy()
        times = np.concatenate([np.arange(1, n+1) * .1 for n in h])
        basis = (times*times/(1+times))[:, None]
        forecasts = {'native': native}
        for arm, coeff in corrections.items():
            assert np.isfinite(coeff).all() and study.digest_array(coeff) == fit['coefficients_sha256'][arm]
            forecasts[arm] = native + np.repeat(coeff * signs, h, axis=0) * basis
        payload = dict(forecasts=forecasts, keys=tracks[study.KEY[:3]].to_numpy(), horizons=h,
                       defender=tracks.defender.to_numpy(), durations=designs['control'][:,0],
                       landlock_abi=abi, head_hash=fit['model_sha256'],
                       state_hashes=[receipt['state_sha256'] for _, _, receipt in teachers])
        pipe.send((True, payload))
    except BaseException:
        pipe.send((False, traceback.format_exc()))
        raise
    finally:
        pipe.close()


def verify(out):
    started = time.monotonic()
    archive = study.archive
    record = archive.read(out / 'result.json')
    assert record['protocol'] == study.PROTOCOL and record['teacher'] == study.TEACHER
    for filename, digest in record['sources'].items():
        assert study.sha(HERE / filename) == digest
    for filename, digest in record['upstream'].items():
        assert study.sha(ROOT / filename) == digest
    assert study.sha(out / 'games.csv') == record['game_sums']
    ctx = multiprocessing.get_context('spawn')
    receive, send = ctx.Pipe(duplex=False)
    child = ctx.Process(target=raw_forecasts, args=(out, send))
    child.start()
    send.close()
    try:
        valid, replay = receive.recv()
    finally:
        receive.close()
        child.join()
    if not valid:
        raise RuntimeError(replay)
    assert child.exitcode == 0

    manifest, roster = archive.folds.inputs()
    truth = archive.labels(roster, manifest)
    h = replay['horizons']
    assert np.array_equal(truth[study.KEY[:3]], np.repeat(replay['keys'], h, axis=0))
    assert np.array_equal(truth.frame_id, np.concatenate([np.arange(1,n+1) for n in h]))
    assert archive.folds.key_hash(truth) == record['cohort_key_hash']
    teacher = pd.read_parquet(archive.BASE / 'merged/teacher.parquet').sort_values(study.KEY, ignore_index=True)
    assert teacher[study.KEY].equals(truth[study.KEY])
    expected = teacher[['pred_x','pred_y']].to_numpy()
    native_delta = float(np.abs(replay['forecasts']['native'] - expected).max())
    assert native_delta < 2e-4
    y = truth[['x','y']].to_numpy()
    errors = {arm: np.square(xy - y).sum(axis=1) for arm, xy in replay['forecasts'].items()}
    defender = np.repeat(replay['defender'], h)
    groups = dict(all=np.ones(len(y), bool), receivers=~defender, defenders=defender,
                  late_defenders=defender & truth.frame_id.gt(10),
                  duration_at_least_3s=np.repeat(replay['durations'], h) >= 3,
                  **{f'teacher_{i}': teacher.fold.eq(i) for i in (1,2,3)})
    original = pd.read_csv(out / 'games.csv', float_precision='round_trip').set_index(['scope','game_id'])
    deviations, precisions = [], []
    game_gap = 0.
    for scope, use in groups.items():
        summed = pd.DataFrame({a:v[use] for a,v in errors.items()}).assign(rows=1).groupby(truth.game_id[use].to_numpy()).sum()
        old = original.xs(scope).loc[summed.index]
        assert np.array_equal(summed.rows, old.rows)
        for arm in errors:
            delta = np.sqrt(summed[arm]/(2*summed.rows)) - np.sqrt(old[arm]/(2*old.rows))
            game_gap = max(game_gap, float(np.abs(delta).max()))
        draws = np.random.default_rng(0).choice(len(summed), size=(2000,len(summed)), replace=True)
        denom = 2*summed.rows.to_numpy()[draws].sum(axis=1)
        rmse = {a: float(np.sqrt(summed[a].sum()/(2*summed.rows.sum()))) for a in errors}
        bootstrap = {a: np.sqrt(summed[a].to_numpy()[draws].sum(axis=1)/denom) for a in errors}
        published = record['scores'][scope]
        assert summed.rows.sum() == published['rows']
        deviations.extend(abs(v-published['rmse'][a]) for a,v in rmse.items())
        for key, metrics in published['pairs'].items():
            a, b = key.split('_vs_')
            ci = np.percentile(bootstrap[b]-bootstrap[a], [2.5, 97.5])
            gain = rmse[b]-rmse[a]
            deviations.extend([abs(gain-metrics['improvement_yards']),
                               abs(ci[0]-metrics['ci95_low_yards']), abs(ci[1]-metrics['ci95_high_yards'])])
            precisions.append((scope,key))
            if (scope,key) == ('all','path_vs_control'):
                primary = dict(gain_yards=gain, ci95_yards=ci.tolist())
    assert game_gap < 2e-6 and max(deviations) < 2e-6
    output = dict(result_sha256=study.sha(out/'result.json'), scorer_sha256=study.sha(Path(__file__)),
                  rows=len(y), games=truth.game_id.nunique(), plays=len(roster), tracks=len(h),
                  models_sha256=replay['head_hash'], teacher_state_sha256=replay['state_hashes'],
                  landlock_abi=replay['landlock_abi'], denied=['weekly training output','future-containing cache',
                  'week 17 input','merged teacher table'], correction_coefficients_byte_identical=True,
                  max_native_component_error_yards=native_delta, max_game_rmse_discrepancy_yards=game_gap,
                  compared_intervals=len(precisions), max_point_gain_or_interval_discrepancy_yards=float(max(deviations)),
                  independently_replayed_primary=primary, seconds=time.monotonic()-started)
    archive.write(out / 'verification.json', output)
    print(json.dumps(output,indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=study.OUTPUT)
    study.configure()
    verify(parser.parse_args().out)
