"""Distill two frozen point forecasts into one existing Huber point convolution."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, default_collate

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNTIME = ROOT / 'runtime/readout_distillation'
sys.path[:0] = [str(ROOT / d) for d in ('scripts', 'src', 'research/role_priority')]
import fit_leading_normalization as norm
from evaluate_discovery_final import file_hash, load_inputs
from frozen_readout import solve
from nfl_champion import ChampionModel
from nfl_exploration_common import request_mask
from nfl_leading_dataset import LeadingPlayDataset
from nfl_reference_predict import _load_reference

PROTOCOL_SHA = '2d5e651e277c0cdd07e2a3eddee3d03ad97a9fc6ad26696ee59246520b24e415'
SOLVER_SHA = '9ce31ae8195195b7f340e3c043e200e417ac26029b84581118e778cc3cd774b3'
SOURCES = {
    'huber': ('runtime/role_priority/champion_huber_final.pt', '940b9bc75f61819462a847648acb86b6cf967d907684b1cc17dc2b50a82ebd2c'),
    'gaussian': ('runtime/weight_interpolation/champion_gaussian_final.pt', '47b38b40dd9e846b0511098536053cfa253751ab9ae4a45d6b17b679cc30d84c'),
    'true_label': ('runtime/role_priority/folded_model/model.pt', 'f8aef7215104ef974fff6cf42b16dfaf42308b2bed6723d88009943d2f6b1b09'),
}
FEATURES = ('dynamic', 'static', 'player_mask')
REQUEST = ('requested_player_mask', 'forecast_horizon', 'history_mask', 'forecast_shift')
HEAD = {'head.head_mu.0.weight', 'head.head_mu.0.bias'}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def configure():
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Set CUDA_VISIBLE_DEVICES to the empty string')
    require(file_hash(HERE / 'protocol.md') == PROTOCOL_SHA, 'Frozen protocol hash changed')
    torch.set_num_threads(8)
    torch.random.default_generator.manual_seed(0)


def checked_checkpoint(path, checksum):
    require(file_hash(path) == checksum, f'Checkpoint SHA-256 mismatch: {path}')
    return torch.load(path, map_location='cpu', weights_only=True)


def source(name):
    path, checksum = SOURCES[name]
    return checked_checkpoint(ROOT / path, checksum)


def champion(checkpoint):
    model = ChampionModel().eval().requires_grad_(False)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    return model


def dataset(conditions, split):
    cache, contract = load_inputs(ROOT / 'data/cache/leading_reference', conditions, norm)
    for name in ('src/nfl_champion.py', 'src/nfl_leading_dataset.py', 'src/nfl_reference_predict.py',
                 'src/nfl_exploration_common.py', 'scripts/fit_leading_normalization.py'):
        require(file_hash(ROOT / name) == conditions['source_sha256'][name], f'Frozen inference dependency changed: {name}')
    ref, cfg = _load_reference(norm.SOURCE)
    require(json.loads(json.dumps(dict(cfg))) == cache['source_configuration'], 'Reference configuration mismatch')
    roster = cache[split]
    weeks, count = (range(1, 17), 12544) if split == 'training' else ((17, 18), 1559)
    require(set(roster.week) == set(weeks) and len(roster) == count and roster.game_play_id.is_unique, 'Wrong split')
    return LeadingPlayDataset(norm.apply_normalization(ref, contract), cfg, roster, cache['data'], train=False)


def training_collate(samples):
    # The fit process only gets observations, requested horizons/players and roster indices.
    return default_collate([{name: s[name] for name in FEATURES + REQUEST + ('index',)} for s in samples])


def write_json(path, payload):
    with path.open('x') as stream:
        stream.write(json.dumps(payload, allow_nan=False, indent=2) + '\n')


@torch.inference_mode()
def fit(output):
    configure()
    require(file_hash(ROOT / 'research/role_priority/frozen_readout.py') == SOLVER_SHA, 'Original ridge solver changed')
    output.mkdir(parents=True, exist_ok=False)
    huber_ck, gaussian_ck = source('huber'), source('gaussian')
    conditions = huber_ck['conditions']
    for ck, loss in ((huber_ck, 'temporal_huber'), (gaussian_ck, 'gaussian')):
        c = ck['conditions']
        require(ck['selection'] == 'fixed_final_pass' and ck['epoch'] == 120 and ck['model_kind'] == 'ema'
                and c['arguments']['seed'] == 0 and c['arguments']['loss'] == loss and ck['controls'] == {}
                and c['normalization'] == conditions['normalization'] and c['cache_manifest'] == conditions['cache_manifest'],
                f'Invalid source identity for {loss}')
    ds = dataset(conditions, 'training')
    loader = DataLoader(ds, batch_size=64, num_workers=2, shuffle=False, collate_fn=training_collate)
    huber, gaussian = champion(huber_ck), champion(gaussian_ck)
    features = []
    hook = huber.head.head_mu.register_forward_pre_hook(lambda module, args: features.append(args[0]))
    xx, xy = np.zeros((33, 33)), np.zeros((33, 2))
    yy = 0.0
    seen = 0
    forward_seconds = {'huber': 0., 'gaussian': 0.}
    started = time.perf_counter()
    for step, batch in enumerate(loader, 1):
        inputs = {k: batch[k] for k in FEATURES}
        n = len(batch['index'])
        require(torch.equal(batch['index'], torch.arange(seen, seen + n)) and batch['forecast_shift'].eq(0).all(),
                'Wrong training order or shifted origin')
        seen += n
        mask = request_mask(batch, 48)
        tick = time.perf_counter()
        h = huber(inputs)['mean']
        forward_seconds['huber'] += time.perf_counter() - tick
        tick = time.perf_counter()
        g = gaussian(inputs)['mean']
        forward_seconds['gaussian'] += time.perf_counter() - tick
        require(h.shape == g.shape == (n, 22, 48, 2) and h.dtype == g.dtype == torch.float32
                and len(features) == 1, 'Wrong source readout shape, precision or hook count')
        z = features.pop().reshape(n, 22, 32, 48).transpose(2, 3)[mask].double().numpy()
        x = np.column_stack((z, np.ones(len(z))))
        y = (g[mask].double() - h[mask].double()).numpy() * (0.5 * ds.target_std)
        require(np.isfinite(y).all() and np.isfinite(x).all(), 'Nonfinite teacher or frozen features')
        xx += x.T @ x
        xy += x.T @ y
        yy += np.square(y).sum()
        if step == 1:
            first = inputs, mask, h[mask].double().numpy(), x
        if step % 24 == 0 or step == len(loader):
            print(f'Fit batches {step}/{len(loader)}, rows {int(xx[-1,-1])}, elapsed {time.perf_counter()-started:.1f}s', flush=True)
    hook.remove()
    require(seen == len(ds) and xx[-1,-1] == 498849, 'Incomplete requested training rows')
    tick = time.perf_counter()
    w = solve(xx, xy)
    solve_seconds = time.perf_counter() - tick
    fit_seconds = time.perf_counter() - started
    require(w.shape == (33, 2) and np.isfinite(w).all(), 'Invalid fitted coefficients')
    np.savez(output / 'fit_statistics.npz', xx=xx, xy=xy, yy=yy, coefficients=w)
    write_json(output / 'coefficients.json', {'unit': 'canonical yards', 'last_row': 'intercept', 'coefficients': w.tolist()})
    delta = torch.from_numpy(w / ds.target_std)
    point = huber.head.head_mu[0]
    point.weight.copy_(point.weight.double() + delta[:-1].T.unsqueeze(-1))
    point.bias.copy_(point.bias.double() + delta[-1])
    state = huber.state_dict()
    changed = {k for k in state if not torch.equal(state[k], huber_ck['state_dict'][k])}
    require(changed == HEAD, f'Unexpected changed tensors: {changed}')
    path = output / 'model.pt'
    with path.open('xb') as stream:
        torch.save(dict(model='champion', controls={}, hidden_dim=256, state_dict=state, normalization=conditions['normalization'],
                        selection='fixed_output_distilled_point_head', protocol_sha256=PROTOCOL_SHA,
                        source_checkpoint_sha256={k: SOURCES[k][1] for k in ('huber', 'gaussian')},
                        coefficients_sha256=file_hash(output / 'coefficients.json')), stream)
    reloaded = champion(torch.load(path, weights_only=True, map_location='cpu'))
    inputs, mask, before, design = first
    fold_delta = (reloaded(inputs)['mean'][mask].double().numpy() - before) * ds.target_std - design @ w
    fold_error = float(np.abs(fold_delta).max())
    require(fold_error < 2e-4, 'Folded outputs differ from the FP64 residual readout')
    train_sse = float(yy - 2 * (w * xy).sum() + (w * (xx @ w)).sum())
    result = dict(protocol_sha256=PROTOCOL_SHA, fit_script_sha256=file_hash(Path(__file__)), solver_sha256=SOLVER_SHA,
                  source_checkpoint_sha256={k: SOURCES[k][1] for k in ('huber', 'gaussian')}, cache_sha256=conditions['cache_sha256'],
                  normalization_sha256=conditions['normalization']['contract_sha256'], plays=seen, requested_rows=int(xx[-1,-1]),
                  batches_per_model=len(loader), forward_play_exposures=2*seen, epochs_over_training_roster=1,
                  backward_passes=0, batch_size=64, math_threads=8, loader_workers=2, target_std_yards=ds.target_std.tolist(),
                  coefficients=66, model_parameters=sum(p.numel() for p in huber.parameters()), changed_tensors=sorted(changed),
                  first_batch_max_fold_difference_yards=fold_error, forward_seconds=forward_seconds, solve_seconds=solve_seconds,
                  fit_pass_and_solve_seconds=fit_seconds, checkpoint_sha256=file_hash(path), checkpoint_bytes=path.stat().st_size,
                  coefficients_sha256=file_hash(output / 'coefficients.json'), sufficient_statistics_sha256=file_hash(output / 'fit_statistics.npz'),
                  training_teacher_disagreement_rmse_yards={'huber':float(np.sqrt(yy/(2*xx[-1,-1]))),
                                                          'unrounded_student':float(np.sqrt(train_sse/(2*xx[-1,-1])))})
    write_json(output / 'fit.json', result)
    print(f'Saved folded champion {result["checkpoint_sha256"]}; max fold difference {fold_error:.3g} yard', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=RUNTIME / 'fit')
    fit(parser.parse_args().output)
