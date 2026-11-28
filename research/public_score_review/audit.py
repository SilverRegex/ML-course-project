"""Verify the archived notebook and compare its velocity indices on raw requests."""
import argparse
import ast
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
FILE = 'nfl-big-data-bowl-2026-player-trajectory-predict.ipynb'
COMMIT = 'b4a0504c7795de45ef55f1b3d978dfccc7694da6'
DIGEST = 'd81a853df66738426932ba2e4de59187b5f1108a7227cd4dd44b6849af1cf1b4'
KEY = ['game_id', 'play_id', 'nfl_id']


def notebook(directory):
    raw = (directory / FILE).read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError('Unexpected notebook bytes')
    cells = json.loads(raw)['cells']
    src = lambda i: ''.join(cells[i]['source'])
    output = ''.join(''.join(o.get('text', [])) for o in cells[40]['outputs'])
    folds = [list(map(int, f)) for f in re.findall(r'--- Fold (\d)/5 \(train=(\d+), val=(\d+)\)', output)]
    total = int(re.search(r'Created (\d+) sequences', output)[1])
    assert len(folds) == 5 and all(t + v == total for _, t, v in folds)
    assert sum(v for _, _, v in folds) == total
    assert 'GroupKFold(n_splits=cfg.N_FOLDS)' in src(24) and "[s['game_id'] for s in sequence_ids]" in src(24)
    assert 'Xt = [sequences[i] for i in ti]' in src(24) and 'Xts, dxt, dyt, Xvs, dxv, dyv' in src(24)
    assert 'train_ensemble(\n        sequences, targets_dx, targets_dy, sids, config)' in src(40)
    assert 'evaluate_ensemble(\n        models_and_scalers, sequences, targets_dx, targets_dy, config)' in src(40)
    assert 'for model, scaler in models_and_scalers:' in src(36) and 'ens = np.mean(all_preds, axis=0)' in src(36)
    assert 'total_n += n * 2' in src(36) and 'Xs = [scaler.transform(s) for s in sequences]' in src(36)
    cols = [elt.value for elt in ast.parse(src(18)).body[0].value.elts[:17]]
    assert cols[13:16] == ['velocity_x', 'velocity_y', 'acceleration_x']
    assert 'vx = sequences[i][-1, 14]' in src(34) and 'vy = sequences[i][-1, 15]' in src(34)
    return dict(commit=COMMIT, notebook_sha256=DIGEST, emitted_rmse=float(re.search(r'Overall RMSE: ([\d.]+)',output)[1]),
                emitted_physics_rmse=float(re.search(r'Constant Velocity RMSE: ([\d.]+)', output)[1]),
                sequences=total, fold_train_and_validation=folds,
                member_sequence_forecasts=sum(t+v for _,t,v in folds),
                member_sequence_forecasts_on_fitting_games=sum(t for _,t,_ in folds),
                held_game_members_per_sequence=1, fitting_game_members_per_sequence=4)


def weekly(week, manifest):
    def read(side, cols):
        path = f'data/raw/train/{side}_2023_w{week:02d}.csv'
        with (ROOT / path).open('rb') as stream:
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        if actual != manifest[path]:
            raise ValueError(f'Raw source hash mismatch: {path}')
        return pd.read_csv(ROOT / path, usecols=cols)
    h = read('input', KEY + ['frame_id','x','y','s','a','dir'])
    y = read('output', KEY + ['frame_id','x','y'])
    if h.duplicated(KEY + ['frame_id']).any() or y.duplicated(KEY + ['frame_id']).any():
        raise ValueError('Duplicate tracking keys')
    h['history'] = h.groupby(KEY, sort=False)['frame_id'].transform('size')
    release = h.sort_values('frame_id').drop_duplicates(KEY, keep='last').drop(columns='frame_id')
    d = y.merge(release, how='left', on=KEY, validate='many_to_one', suffixes=('_future','_release'), indicator=True)
    if not d['_merge'].eq('both').all():
        raise ValueError('Future without a release')
    a = np.deg2rad(d.dir.to_numpy()); t = d.frame_id.to_numpy() / 10
    truth = d[['x_future','y_future']].to_numpy() - d[['x_release','y_release']].to_numpy()
    vx, vy, ax = d.s*np.sin(a), d.s*np.cos(a), d.a*np.cos(a)
    by_method = np.stack([(np.stack(v, axis=-1) * t[:,None] - truth)**2 for v in [(vx,vy),(vy,ax)]])
    if not np.isfinite(by_method).all():
        raise ValueError('Nonfinite physical comparison')
    return [(int(mask.sum()),by_method[:,mask].sum(axis=(1,2))) for mask in [np.ones(len(d),bool),d.history.to_numpy() >= 10]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT/'runtime/public_score_review')
    args = parser.parse_args()
    result = notebook(args.source)
    manifest = {v['path']:v['sha256'] for v in json.loads((ROOT/'data/source_manifest.json').read_bytes())['verified_files']}
    weeks = [weekly(w, manifest) for w in range(1,19)]
    result['raw_velocity_check'] = {}
    for period, part in [('weeks_1_18',weeks), ('weeks_17_18',weeks[16:])]:
        for index, cohort in enumerate(['all_requests','history_at_least_10']):
            n = sum(e[index][0] for e in part)
            correct, indexed = np.sqrt(sum(e[index][1] for e in part)/(2*n))
            result['raw_velocity_check'][period+'_'+cohort] = dict(rows=n, physical_velocity_rmse=correct, notebook_index_formula_rmse=indexed)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
