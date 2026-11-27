"""Recompute all pooled results from raw development CSVs and check folded state bytes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
KEYS = ['game_id', 'play_id', 'nfl_id', 'frame_id']


def digest(path):
    with path.open('rb') as src:
        return hashlib.file_digest(src, 'sha256').hexdigest()


def verify(directory):
    receipt = json.loads((directory/'result.json').read_text())
    for filename, expected in receipt['artifact_hashes'].items():
        if digest(directory/filename) != expected:
            raise ValueError(f'Changed artifact: {filename}')
    source = ROOT/'runtime/weight_interpolation/champion_gaussian_final.pt'
    if digest(source) != receipt['input_hashes']['source_gaussian']:
        raise ValueError('Original Gaussian state changed')
    native = torch.load(source, map_location='cpu', weights_only=True)
    folded = torch.load(directory/'model.pt', map_location='cpu', weights_only=True)
    cn = native['conditions']['normalization']
    if folded['normalization'] != cn or native['state_dict'].keys() != folded['state_dict'].keys():
        raise ValueError('State schema or normalization differs')
    std = np.array([cn['target_std'][axis] for axis in ('dx','dy')])
    delta = np.asarray(json.loads((directory/'coefficients.json').read_text()), dtype=np.float64) / std
    for name, tensor in native['state_dict'].items():
        expected = tensor.numpy()
        if name == 'head.head_mu.0.weight':
            expected = (expected.astype(np.float64) + delta[:-1].T[..., None]).astype(expected.dtype)
        elif name == 'head.head_mu.0.bias':
            expected = (expected.astype(np.float64) + delta[-1]).astype(expected.dtype)
        np.testing.assert_array_equal(expected, folded['state_dict'][name].numpy())
    weeks = []
    for filename, expected in receipt['input_hashes']['raw_labels'].items():
        path = ROOT/'data/raw/train'/filename
        if digest(path) != expected:
            raise ValueError(f'Raw label file changed: {path}')
        weeks.append(pd.read_csv(path, usecols=KEYS+['x','y']))
    truth = pd.concat(weeks).set_index(KEYS, verify_integrity=True).sort_index()
    forecasts = pd.read_parquet(directory/'predictions.parquet').set_index(KEYS, verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(truth.index, forecasts.index)
    np.testing.assert_array_equal(truth[['x','y']], forecasts[['x','y']])
    errors = {}
    for name, recorded in receipt['scores_rmse_yards'].items():
        xy = forecasts[[name+'_x',name+'_y']].to_numpy()
        errors[name] = pd.Series(((xy-truth[['x','y']].to_numpy())**2).sum(1), index=truth.index)
        np.testing.assert_allclose(np.sqrt(errors[name].mean()/2), recorded, rtol=0, atol=1e-14)
    grouping = pd.DataFrame(errors).groupby(level='game_id'); sums = grouping.sum(); counts = grouping.size()
    games = np.random.default_rng(0).integers(0,len(sums),size=(2000,len(sums)))
    boot = {name:np.sqrt(sums[name].to_numpy()[games].sum(1)/(2*counts.to_numpy()[games].sum(1))) for name in sums}
    for name, stats in receipt['paired_gains_over_references'].items():
        ci = np.quantile(boot[name]-boot['folded_gaussian'],[.025,.975])
        np.testing.assert_allclose(ci,[stats['ci95_low_yards'],stats['ci95_high_yards']],rtol=0,atol=1e-14)
        if stats['game_wins'] != int((sums[name]>sums.folded_gaussian).sum()):
            raise ValueError(f'Game win counts differ: {name}')
    diff = (boot['gaussian']-boot['folded_gaussian'])-(boot['huber']-boot['folded_huber'])
    np.testing.assert_allclose(np.quantile(diff,[.025,.975]),receipt['gaussian_gain_minus_huber_gain_ci95'],rtol=0,atol=1e-14)
    return dict(raw_rows=len(truth), games=len(sums), all_scores_and_intervals_tolerance_yards=1e-14,
                saved_folded_state_exact=True, full_key_and_label_equality=True,
                result_sha256=digest(directory/'result.json'), verifier_sha256=digest(Path(__file__)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path,nargs='?',default=ROOT/'runtime/gaussian_readout/fit')
    print(json.dumps(verify(parser.parse_args().directory),indent=2))
