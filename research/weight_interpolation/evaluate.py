"""Build and evaluate the prespecified champion midpoint on a local CPU."""
import argparse
import hashlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNTIME = ROOT / 'runtime/weight_interpolation'
sys.path[:0] = [str(ROOT / folder) for folder in ('scripts', 'src', 'research/role_priority')]
from analyze_leading import KEYS, align_predictions, equal_blend, normalize_keys, paired_game_bootstrap, pooled_rmse, squared_errors
from diagnostics_routing import GAUSSIAN, HUBER, REVERSE, ROUTE, SNAPSHOT, SNAPSHOT_HASH, checked_bytes, read_truth
from evaluate_discovery_final import file_hash, load_inputs
import fit_leading_normalization as norm
from nfl_champion import ChampionModel
from nfl_leading_dataset import LeadingPlayDataset, leading_collate
from nfl_reference_predict import _load_reference
from train_leading import evaluate, set_seed

MIDPOINT = 'weight_midpoint'
PRED_AVG = 'equal_prediction_average'
PROTOCOL_COMMIT = '700d723bb30b3cf13375835d6f8534320799508e'
PROTOCOL_SHA = 'ff53a75fa2d4f7b8b7835cadf87b8f5d802cbee14c0c088b80ab1c7a38cf9f2a'
SOURCE_PATHS = {HUBER: (ROOT / 'runtime/role_priority/champion_huber_final.pt', RUNTIME / 'huber_final_evaluation.json'),
                GAUSSIAN: (RUNTIME / 'champion_gaussian_final.pt', RUNTIME / 'gaussian_final_evaluation.json')}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def state_signature(state):
    """Hash newline-delimited sorted [name, dtype, shape] records and corresponding raw tensor bytes."""
    schema = hashlib.sha256()
    content = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        record = (json.dumps([name, str(tensor.dtype), list(tensor.shape)], separators=(',', ':')) + '\n').encode()
        schema.update(record)
        content.update(record)
        content.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return {'schema_sha256': schema.hexdigest(), 'state_sha256': content.hexdigest()}


def load_source(name, snapshot, truth):
    path, report_path = SOURCE_PATHS[name]
    receipt = snapshot['jobs'][name]
    require(file_hash(report_path) == receipt['final_report_sha256'], f'{name} replay report hash')
    report = json.loads(report_path.read_bytes())
    pred_path = ROOT / 'runtime/discovery_slices' / name / 'evaluation/final_predictions.parquet'
    require(file_hash(pred_path) == report['prediction_sha256'] == receipt['prediction_sha256'], f'{name} prediction hash')
    require(file_hash(path) == report['checkpoint_sha256'], f'{name} checkpoint hash')
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    c = checkpoint['conditions']
    args = c['arguments']
    require(receipt['state'] == 'complete' and not report['preflight'] and not c['smoke_only']
            and receipt['pass_number'] == report['epoch'] == checkpoint['epoch'] == args['epochs'] == 120
            and args['seed'] == report['seed'] == 0 and args['batch_size'] == report['batch_size'] == 64
            and args['precision'] == 'float32' and args['loss'] == name.removeprefix('champion_')
            and checkpoint['selection'] == report['selection'] == 'fixed_final_pass'
            and checkpoint['model_kind'] == report['model_kind'] == 'ema'
            and checkpoint['model'] == report['model'] == 'champion' and checkpoint['hidden_dim'] == 256
            and checkpoint['controls'] == report['controls'] == {} and c['git_commit'] == snapshot['training_commit']
            and report['source_training_state_sha256'] == checkpoint['source_training_state_sha256']
            and c['cache_sha256'] == report['cache_sha256']
            and c['normalization']['contract_sha256'] == report['normalization_contract_sha256']
            and checkpoint['rmse_yards'] == report['recorded_final_rmse_yards'], f'{name} checkpoint identity')
    native = normalize_keys(pd.read_parquet(pred_path), name)
    coords, residual, label_delta = align_predictions(truth, native, name)
    require(label_delta == 0, f'{name} stored native labels vs raw CSV')
    score = pooled_rmse(squared_errors(residual))
    require(abs(score - receipt['fixed_pass_rmse_yards']) <= 1e-12 and abs(score - report['replay_rmse_yards']) <= 1e-12,
            f'{name} pinned native score differs')
    info = dict(checkpoint_path=str(path.relative_to(ROOT)), checkpoint_sha256=report['checkpoint_sha256'],
                final_report_sha256=receipt['final_report_sha256'], native_predictions_sha256=report['prediction_sha256'],
                source_training_state_sha256=report['source_training_state_sha256'], split_sha256=report['run_split_sha256'],
                pinned_cpu_rmse_yards=report['replay_rmse_yards'], csv_rescore_rmse_yards=score,
                trainer_final_rmse_yards=checkpoint['rmse_yards'], **state_signature(checkpoint['state_dict']))
    return checkpoint, coords, info


def build_midpoint(model, checkpoints):
    states = [checkpoints[name]['state_dict'] for name in (HUBER, GAUSSIAN)]
    template = model.state_dict()
    parameter_names = set(dict(model.named_parameters()))
    require(all(state.keys() == template.keys() for state in states), 'State key mismatch')
    midpoint, differing_counters, counter_values = {}, {}, set()
    counts = {'floating_parameters': 0, 'floating_buffers': 0, 'integer_buffers': 0}
    for name, expected in template.items():
        a, b = (state[name] for state in states)
        require(a.shape == b.shape == expected.shape and a.dtype == b.dtype == expected.dtype, f'State layout: {name}')
        if expected.is_floating_point():
            value = ((a.double() + b.double()) * 0.5).to(expected.dtype)
            require(torch.isfinite(value).all(), f'Nonfinite midpoint: {name}')
            counts['floating_parameters' if name in parameter_names else 'floating_buffers'] += 1
        else:
            require(name not in parameter_names, f'Unexpected nonfloating parameter: {name}')
            counts['integer_buffers'] += 1
            if torch.equal(a, b):
                value = a.clone()
            else:
                require(name.endswith('.num_batches_tracked') and a.numel() == 1, f'Unequal non-counter state: {name}')
                value = torch.maximum(a, b)
                differing_counters[name] = [a.item(), b.item(), value.item()]
            if name.endswith('.num_batches_tracked'):
                counter_values.add(value.item())
        midpoint[name] = value
    return midpoint, dict(counts, trainable_scalars=sum(p.numel() for p in model.parameters()),
                          unequal_counters=differing_counters, batch_counter_values=sorted(counter_values))


def replay(model, loader, dataset, truth, name):
    score, frame = evaluate(model, loader, dataset, torch.device('cpu'))
    frame = normalize_keys(frame, name)
    coords, residual, label_delta = align_predictions(truth, frame, name)
    require(label_delta == 0 and abs(pooled_rmse(squared_errors(residual)) - score) <= 1e-12, f'{name} decoded truth/score')
    return frame, coords, score


def summarize(predictions, truth):
    actual = truth[['x', 'y']].to_numpy(np.float64)
    defender = truth.player_role.eq('Defensive Coverage').to_numpy()
    late = truth.frame_id.gt(10).to_numpy()
    predictions[ROUTE] = np.where(defender[:, None], predictions[HUBER], predictions[GAUSSIAN])
    predictions[REVERSE] = np.where(defender[:, None], predictions[GAUSSIAN], predictions[HUBER])
    predictions[PRED_AVG] = equal_blend(predictions[HUBER], predictions[GAUSSIAN])
    errors = {name: squared_errors(xy - actual) for name, xy in predictions.items()}
    games = pd.DataFrame({'game_id': truth.game_id, 'rows': 1, **errors}).groupby('game_id', sort=True).sum()
    slices = {'all': np.ones(len(truth), dtype=bool), 'defenders': defender, 'receivers': ~defender,
              'after_one_second': late, 'defenders_first_second': defender & ~late, 'defenders_after_one_second': defender & late,
              'receivers_first_second': ~defender & ~late, 'receivers_after_one_second': ~defender & late}
    scores = {k: dict(rows=int(mask.sum()), rmse_yards={n: pooled_rmse(v[mask]) for n, v in errors.items()})
              for k, mask in slices.items()}
    pairs = [(MIDPOINT, ref) for ref in predictions if ref != MIDPOINT]
    pairs += [(candidate, ref) for candidate in (PRED_AVG, ROUTE, REVERSE) for ref in (HUBER, GAUSSIAN)]
    comparisons = {}
    for candidate, ref in pairs:
        diff = games[ref] - games[candidate]
        interval = paired_game_bootstrap(errors[candidate], errors[ref], truth.game_id, resamples=2000, seed=0)
        comparisons[f'{candidate}_vs_{ref}'] = dict(interval, wins=int((diff > 0).sum()), ties=int((diff == 0).sum()),
                                                    losses=int((diff < 0).sum()))
    return scores, comparisons, games.rename(columns={name: name + '_sse' for name in errors})


def run(output):
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Set CUDA_VISIBLE_DEVICES to the empty string')
    require(file_hash(HERE / 'protocol.md') == PROTOCOL_SHA, 'Frozen protocol changed')
    require(not output.exists(), f'Choose a fresh output directory: {output}')
    started = time.monotonic()
    torch.set_num_threads(2)
    set_seed(0)
    snapshot = json.loads(checked_bytes(SNAPSHOT, SNAPSHOT_HASH))
    truth, raw_hashes = read_truth(snapshot)
    checkpoints, predictions, sources = {}, {}, {}
    for name in (HUBER, GAUSSIAN):
        checkpoints[name], predictions[name], sources[name] = load_source(name, snapshot, truth)
    cond = checkpoints[HUBER]['conditions']
    other = checkpoints[GAUSSIAN]['conditions']
    exclude = {'output', 'loss', 'device'}
    require({k: v for k, v in cond['arguments'].items() if k not in exclude}
            == {k: v for k, v in other['arguments'].items() if k not in exclude}, 'Unmatched source training arguments')
    require(all(cond[k] == other[k] for k in ('cache_manifest', 'normalization', 'source_sha256', 'parameter_count', 'augmentation')),
            'Source construction, data or normalization differ')
    modules = ('src/nfl_champion.py', 'src/nfl_leading_dataset.py', 'src/nfl_exploration_common.py', 'src/nfl_reference_predict.py',
               'scripts/fit_leading_normalization.py', 'scripts/train_neural.py')
    require(all(file_hash(ROOT / k) == cond['source_sha256'][k] for k in modules), 'Inference source differs from release')
    eval_sha = sha(inspect.getsource(evaluate).encode())
    require(eval_sha == '4047ef25e8d9872cd892c2f063f1ff3f0b5c43204385ed094d66a1210a8ca336', 'Frozen evaluator function changed')
    model = ChampionModel().eval()
    state, tensor_counts = build_midpoint(model, checkpoints)
    signature = state_signature(state)
    require(all(s['schema_sha256'] == signature['schema_sha256'] for s in sources.values()), 'Midpoint tensor schema changed')
    output.mkdir(parents=True, exist_ok=False)
    checkpoint_path = output / 'model.pt'
    artifact = dict(model='champion', controls={}, hidden_dim=256, state_dict=state, normalization=cond['normalization'],
                    selection='prespecified_fixed_pass_ema_parameter_midpoint', protocol_commit=PROTOCOL_COMMIT,
                    source_checkpoint_sha256={k: s['checkpoint_sha256'] for k, s in sources.items()}, coefficients=[0.5, 0.5])
    with checkpoint_path.open('xb') as stream:
        torch.save(artifact, stream)
    del artifact, state
    print(f'Serialized midpoint {checkpoint_path} SHA-256 {file_hash(checkpoint_path)}', flush=True)
    cache, contract = load_inputs(ROOT / 'data/cache/leading_reference', cond, norm)
    split = {k: cache[k].to_dict('records') for k in ('training', 'validation')}
    split_sha = sha((json.dumps(split, indent=2, allow_nan=False) + '\n').encode())
    require(all(s['split_sha256'] == split_sha for s in sources.values()), 'Cache split disagrees with replayed sources')
    ref, cfg = _load_reference(norm.SOURCE)
    ds = LeadingPlayDataset(norm.apply_normalization(ref, contract), cfg, cache['validation'], cache['data'], train=False)
    loader = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=False, drop_last=False, num_workers=0, collate_fn=leading_collate)
    for name in (HUBER, GAUSSIAN):
        model.load_state_dict(checkpoints[name]['state_dict'], strict=True)
        _, coords, score = replay(model, loader, ds, truth, name)
        delta = float(np.max(np.abs(coords - predictions[name])))
        difference = score - sources[name]['pinned_cpu_rmse_yards']
        require(delta <= 2e-4 and abs(difference) <= 2e-6, f'{name} local native replay mismatch: {delta}, {difference}')
        sources[name].update(local_replay_rmse_yards=score, local_minus_pinned_rmse_yards=difference,
                             local_max_coordinate_difference_yards=delta, local_equals_pinned_xy=bool(np.array_equal(coords, predictions[name])))
        print(f'{name} native replay {score:.15f} max coordinate delta {delta:.9g}, elapsed {time.monotonic()-started:.1f}s', flush=True)
    loaded = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    model.load_state_dict(loaded['state_dict'], strict=True)
    frame, predictions[MIDPOINT], score = replay(model, loader, ds, truth, MIDPOINT)
    require(state_signature(model.state_dict()) == signature, 'Midpoint state changed after load or evaluation')
    frame.to_parquet(output / 'predictions.parquet', index=False)
    scores, comparisons, games = summarize(predictions, truth)
    games.to_csv(output / 'games.csv', float_format='%.17g')
    stronger = min((HUBER, GAUSSIAN), key=lambda k: scores['all']['rmse_yards'][k])
    gain = scores['all']['rmse_yards'][stronger] - scores['all']['rmse_yards'][MIDPOINT]
    practical_gain = snapshot['fixed_pass_comparison']['practical_gain_yards']
    software = {name: importlib.metadata.version(name) for name in ('torch', 'numpy', 'pandas', 'pyarrow')}
    result = dict(protocol_commit=PROTOCOL_COMMIT, protocol_sha256=PROTOCOL_SHA, snapshot_sha256=SNAPSHOT_HASH,
                  training_commit=cond['git_commit'], training_conditions=snapshot['conditions'], sources=sources,
                  midpoint=dict(signature, **tensor_counts, checkpoint_sha256=file_hash(checkpoint_path),
                                prediction_sha256=file_hash(output / 'predictions.parquet')),
                  raw_sha256=raw_hashes, cache_sha256=cond['cache_sha256'], normalization_sha256=contract['contract_sha256'],
                  keys=KEYS, games=len(games), plays=len(ds), frame_range=[int(truth.frame_id.min()), int(truth.frame_id.max())],
                  batch_size=64, math_threads=2, loader_workers=0, device='cpu', software=software,
                  scores=scores, paired_game_gains=comparisons, stronger_single_source=stronger, gain_vs_stronger_yards=gain,
                  practical_threshold_yards=practical_gain, meets_practical_screen=gain >= practical_gain,
                  per_game_sha256=file_hash(output / 'games.csv'), elapsed_seconds=time.monotonic()-started,
                  evaluator_function_sha256=eval_sha, experiment_script_sha256=file_hash(Path(__file__)),
                  scoring_source_sha256={k: file_hash(ROOT / k) for k in ('scripts/analyze_leading.py',
                                         'scripts/evaluate_discovery_final.py', 'research/role_priority/diagnostics_routing.py')})
    (output / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(scores['all']), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=RUNTIME / 'midpoint', help='Fresh artifact directory')
    run(parser.parse_args().output)
