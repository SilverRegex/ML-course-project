"""Certify the minimum development RMSE of restricted convex forecast pools."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from analyze_leading import align_predictions, load_truth


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def certificate(residuals):
    """Convexity: any simplex point v satisfies f(v) >= f(w)+min_i g_i-g'w."""
    matrix = residuals.reshape(-1, residuals.shape[-1])
    gram = matrix.T @ matrix / len(matrix)
    n = len(gram)
    start = np.full(n, 1 / n)
    opt = minimize(lambda w: w @ gram @ w, start, jac=lambda w: 2 * gram @ w,
                   bounds=[(0., 1.)] * n, method='SLSQP',
                   constraints=[dict(type='eq', fun=lambda w: w.sum()-1, jac=lambda w: np.ones(n))],
                   options={'ftol': 1e-15, 'maxiter': 2000})
    if not opt.success or not np.isfinite(opt.x).all():
        raise ValueError(f'Convex fit failed: {opt.message}')
    w = np.maximum(opt.x, 0.); w /= w.sum()
    # Compute the gradient from rowwise residuals, independently of the Gram solve.
    mixed = matrix @ w
    primal = float(np.mean(mixed**2))
    gradient = 2 * (mixed @ matrix) / len(matrix)
    lower = max(0., float(primal + gradient.min() - gradient @ w) - 1e-12)
    if abs(primal - w @ gram @ w) > 1e-10 or primal - lower > 1e-7:
        raise ValueError('Primal and supporting-plane bounds disagree')
    return {'rows': len(residuals), 'mse_upper': primal, 'mse_lower': lower,
            'rmse_upper': float(np.sqrt(primal)), 'rmse_lower': float(np.sqrt(lower)), 'weights': w.tolist()}


def main(args):
    status = json.loads((args.inputs / 'scoring_status.json').read_bytes())
    if status['plan_id'] != '6d6964b2a5804a3baca00424fd2717a3' or status['failed']:
        raise ValueError('Unexpected source cohort')
    truth, raw = load_truth(ROOT / 'data/cache/leading_reference/data.pkl')
    if len(truth) != 62758 or truth.game_id.nunique() != 32 or truth.week.unique().tolist() != [17, 18]:
        raise ValueError('Wrong development universe')
    arrays, labels, sources = [], [], {}
    for n in sorted(status['verified']) + ['decoder_mixed_mse', 'decoder_true_mse', 'decoder_mixed_huber']:
        if n.startswith('decoder_'):
            d = {'decoder_mixed_mse':'mixed', 'decoder_true_mse':'true', 'decoder_mixed_huber':'matched_huber'}[n]
            receipt = ROOT / 'research/decoder_adaptation/receipts' / (d + '.json')
            path = ROOT / 'runtime/decoder_adaptation' / d / 'predictions.parquet'
            r = json.loads(receipt.read_bytes()); score = r['rmse_yards']
            if r['optimizer_updates'] != 588 or r['source_sha256'] != '940b9bc75f61819462a847648acb86b6cf967d907684b1cc17dc2b50a82ebd2c':
                raise ValueError(f'Wrong adaptation: {n}')
        else:
            d = args.inputs / 'replays' / n
            receipt, path = d / 'final_evaluation.json', d / 'final_predictions.parquet'
            r = json.loads(receipt.read_bytes()); score = r['replay_rmse_yards']
            if (r['preflight'] or r['selection'] != 'fixed_final_pass' or r['epoch'] != 120 or r['seed'] != 0
                    or r['training_commit'] != '56f234fe00c0549821d668b38084716544ee59b0'
                    or r['normalization_contract_sha256'] != 'cc08c0d2e8b077ce40793cb8ff8ad2ca22f1ce0c32e56142cb6e6ed7edf90aaf'):
                raise ValueError(f'Wrong replay: {n}')
        _, resid, _ = align_predictions(truth, pd.read_parquet(path), n)
        if sha(path) != r['prediction_sha256'] or abs(np.sqrt(np.mean(resid**2)) - score) > 1e-12:
            raise ValueError(f'Prediction hash or raw score mismatch: {n}')
        arrays.append(resid); labels.append(n)
        sources[n] = {'receipt_sha256': sha(receipt), 'prediction_sha256': sha(path), 'rmse': score}
    stack = np.stack(arrays, axis=-1)
    all_rows = np.ones(len(truth), dtype=bool)
    masks = {'global': {'all': all_rows}, 'role_and_time': {}}
    for role in ('Defensive Coverage', 'Targeted Receiver'):
        for name, selected in [('first_second', truth.frame_id <= 10), ('after_one_second', truth.frame_id > 10)]:
            masks['role_and_time'][role + ' ' + name] = (truth.player_role.eq(role) & selected).to_numpy()
    result = {}
    for family, bins in masks.items():
        if not np.all(np.sum(list(bins.values()), axis=0) == 1):
            raise ValueError('Groups must cover every row exactly once')
        groups = {k: certificate(stack[mask]) for k, mask in bins.items()}
        result[family] = {bound: float(np.sqrt(sum(g['rows']*g['mse_'+bound] for g in groups.values())/len(truth)))
                          for bound in ('lower','upper')}
        result[family]['groups'] = groups
    report = dict(label='Development-label oracle; not a predictor or an official score', status=status,
                  model_order=labels, sources=sources, raw_targets=raw['raw_target_files'], results=result)
    with args.output.open('x') as out:
        json.dump(report, out, indent=2, allow_nan=False); out.write('\n')
    for name, data in result.items():
        print(name, data['lower'], data['upper'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    main(p.parse_args())
