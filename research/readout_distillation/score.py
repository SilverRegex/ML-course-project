"""Replay the folded student and compare it with the fixed teacher and champion readouts."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from fit import (FEATURES, HEAD, HERE, PROTOCOL_SHA, ROOT, RUNTIME, SOURCES, champion, checked_checkpoint,
                 configure, dataset, file_hash, require, source, write_json)
from analyze_leading import KEYS, align_predictions, equal_blend, normalize_keys, paired_game_bootstrap, pooled_rmse, squared_errors
from diagnostics_routing import GAUSSIAN, HUBER, SNAPSHOT, SNAPSHOT_HASH, checked_bytes, read_truth
from nfl_leading_dataset import leading_collate
from train_leading import evaluate

STUDENT = 'distilled_student'
BASE = 'huber'
TRUE_LABEL = 'true_label_readout'
TEACHER = 'equal_prediction_teacher'


@torch.inference_mode()
def benchmark(models, inputs):
    """Rotate first, second and third positions equally on one preloaded 64-play batch."""
    means = {n: (lambda m=m: m(inputs)['mean']) for n, m in models.items()}
    methods = {BASE: means[BASE], STUDENT: means[STUDENT], TEACHER: lambda: (means[BASE]() + means['gaussian']()) * 0.5}
    timings = {n: [] for n in methods}
    for _ in range(2):
        for method in methods.values():
            method()
    order = list(methods)
    for i in range(9):
        for n in order[i % 3:] + order[:i % 3]:
            start = time.perf_counter()
            methods[n]()
            timings[n].append((time.perf_counter() - start) * 1000)
    return dict(prepared_plays=len(inputs['dynamic']), math_threads=torch.get_num_threads(), warmup_forwards_per_method=2,
                milliseconds_per_batch=timings, median_milliseconds_per_batch={n: float(np.median(v)) for n, v in timings.items()})


def metrics(truth, predictions):
    actual = truth[['x', 'y']].to_numpy(np.float64)
    errors = {name: squared_errors(xy - actual) for name, xy in predictions.items()}
    games = pd.DataFrame({'game_id': truth.game_id, 'rows': 1, **errors}).groupby('game_id').sum()
    late = truth.frame_id.to_numpy() > 10
    defender = truth.player_role.eq('Defensive Coverage').to_numpy()
    masks = {'all': np.ones(len(truth), bool), 'defenders': defender, 'receivers': ~defender, 'first_second': ~late,
             'after_one_second': late, 'defenders_first_second': defender & ~late, 'defenders_after_one_second': defender & late,
             'receivers_first_second': ~defender & ~late, 'receivers_after_one_second': ~defender & late}
    disagreement = {n: squared_errors(xy - predictions[TEACHER]) for n, xy in predictions.items()}
    slices = {k: dict(rows=int(mask.sum()), rmse_yards={n: pooled_rmse(v[mask]) for n, v in errors.items()},
                      rmse_to_teacher_yards={n: pooled_rmse(v[mask]) for n, v in disagreement.items()}) for k, mask in masks.items()}
    comparisons = {}
    for cand, ref in ((STUDENT, BASE), (STUDENT, TRUE_LABEL), (STUDENT, TEACHER), (TEACHER, BASE)):
        interval = paired_game_bootstrap(errors[cand], errors[ref], truth.game_id, resamples=2000, seed=0)
        gain = games[ref] - games[cand]
        comparisons[cand + '_vs_' + ref] = dict(interval, wins=int((gain > 0).sum()), ties=int((gain == 0).sum()), losses=int((gain < 0).sum()))
    rmse = slices['all']['rmse_yards']
    fraction = (rmse[BASE] - rmse[STUDENT]) / (rmse[BASE] - rmse[TEACHER])
    return slices, comparisons, fraction, games.rename(columns={n: n + '_sse' for n in errors})


def score(directory, output):
    configure()
    started = time.perf_counter()
    output.mkdir(parents=True, exist_ok=False)
    fit = json.loads((directory / 'fit.json').read_bytes())
    require(fit['protocol_sha256'] == PROTOCOL_SHA and fit['fit_script_sha256'] == file_hash(HERE / 'fit.py'), 'Fit provenance differs')
    payload = checked_checkpoint(directory / 'model.pt', fit['checkpoint_sha256'])
    huber_ck = source('huber')
    original = huber_ck['state_dict']
    require(payload['source_checkpoint_sha256'] == {n: SOURCES[n][1] for n in ('huber', 'gaussian')}
            and payload['protocol_sha256'] == PROTOCOL_SHA and payload['normalization'] == huber_ck['conditions']['normalization']
            and payload['selection'] == 'fixed_output_distilled_point_head' and payload['state_dict'].keys() == original.keys()
            and {k for k, v in original.items() if not torch.equal(v, payload['state_dict'][k])} == HEAD,
            'Student is not the fitted Huber readout')
    snapshot = json.loads(checked_bytes(SNAPSHOT, SNAPSHOT_HASH))
    truth, raw_hashes = read_truth(snapshot)
    pinned = {}
    for job in (HUBER, GAUSSIAN):
        path = ROOT / 'runtime/discovery_slices' / job / 'evaluation/final_predictions.parquet'
        receipt = snapshot['jobs'][job]
        require(file_hash(path) == receipt['prediction_sha256'], f'{job} source parquet mismatch')
        xy, residual, label_delta = align_predictions(truth, pd.read_parquet(path), job)
        require(label_delta == 0 and abs(pooled_rmse(squared_errors(residual)) - receipt['fixed_pass_rmse_yards']) <= 1e-12,
                f'{job} baseline raw score or labels differ')
        pinned[job] = xy
    predictions = {BASE: pinned[HUBER], TEACHER: equal_blend(pinned[HUBER], pinned[GAUSSIAN])}
    ds = dataset(huber_ck['conditions'], 'validation')
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=2, collate_fn=leading_collate)
    student, true_label = champion(payload), champion(source('true_label'))
    teacher_receipt = json.loads(checked_bytes('research/weight_interpolation/result.json',
                                                '09968000d921fc1e3408fbef3396648da7a65b86d1723b18abe5de71be94dbf1'))
    true_receipt = json.loads(checked_bytes('research/role_priority/folded_replay.json',
                                            '135c2a63308c0e2fab68efe34405f4bc5e68d02eb87cd06eaf1e2471710dae0b'))
    elapsed = {}
    for name, model in ((STUDENT, student), (TRUE_LABEL, true_label)):
        start = time.perf_counter()
        native_score, frame = evaluate(model, loader, ds, torch.device('cpu'))
        frame = normalize_keys(frame, name)
        xy, residual, label_delta = align_predictions(truth, frame, name)
        require(label_delta == 0 and abs(native_score - pooled_rmse(squared_errors(residual))) < 1e-12, name + ' raw score differs')
        if name == TRUE_LABEL:
            require(abs(native_score - true_receipt['score_rmse_yards']) <= 2e-6, 'Old true-label readout replay mismatch')
        predictions[name] = xy
        elapsed[name] = time.perf_counter() - start
        print(f'{name} scored {len(xy)} raw keys in {elapsed[name]:.1f}s', flush=True)
    slices, comparisons, fraction, games = metrics(truth, predictions)
    require(abs(slices['all']['rmse_yards'][TEACHER] - teacher_receipt['scores']['all']['rmse_yards']['equal_prediction_average']) <= 1e-12,
            'Equal-average teacher score changed')
    frame = truth[KEYS + ['x', 'y', 'week', 'play_direction', 'player_role']].copy()
    for name, xy in predictions.items():
        frame[[name + '_x', name + '_y']] = xy
    frame.to_parquet(output / 'predictions.parquet', index=False)
    games.to_csv(output / 'games.csv', float_format='%.17g')
    first_batch = leading_collate([ds[i] for i in range(64)])
    bench = benchmark({BASE: champion(huber_ck), STUDENT: student, 'gaussian': champion(source('gaussian'))},
                      {k: first_batch[k] for k in FEATURES})
    result = dict(protocol_sha256=PROTOCOL_SHA, training=fit, dataset_sha256=raw_hashes, scores=slices, paired_gains=comparisons,
                  teacher_gain_fraction_transferred=fraction, fraction_definition='(Huber RMSE - student RMSE) / (Huber RMSE - teacher RMSE)',
                  source_prediction_sha256={n: snapshot['jobs'][n]['prediction_sha256'] for n in (HUBER, GAUSSIAN)},
                  true_label_readout_sha256=SOURCES['true_label'][1], checkpoint_sha256=fit['checkpoint_sha256'],
                  software={n: importlib.metadata.version(n) for n in ('numpy', 'torch', 'pandas', 'pyarrow')},
                  benchmark=bench, full_replay_seconds=elapsed, games=len(games), plays=len(ds), rows=len(truth),
                  trainer_seed=0, trainer_pass=120, development_weeks=[17, 18], source_training_weeks=[1, 16],
                  predictions_sha256=file_hash(output / 'predictions.parquet'), games_sha256=file_hash(output / 'games.csv'),
                  scoring_script_sha256=file_hash(Path(__file__)), scoring_seconds=time.perf_counter()-started)
    write_json(output / 'result.json', result)
    print(json.dumps({'scores': slices['all'], 'fraction': fraction, 'median_ms': bench['median_milliseconds_per_batch']}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit', type=Path, default=RUNTIME / 'fit')
    parser.add_argument('--output', type=Path, default=RUNTIME / 'evaluation')
    args = parser.parse_args()
    score(args.fit, args.output)
