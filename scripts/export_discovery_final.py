"""Export the evaluated weights from the last requested training pass on CPU.

    python scripts/export_discovery_final.py --run RUN --output FINAL.pt --expected-passes 120

The destination directory must exist. The checkpoint uses train_leading's
prediction format, embeds its original conditions and normalization, and records
the training-state SHA-256. Its RMSE is the recorded final development score.
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from nfl_training_state import file_hash, load_training_state


def verified_identity(run, conditions):
    identity = conditions['training_identity']
    arguments = conditions['arguments']
    runtime_only = {'output', 'resume', 'stop_after_pass', 'progress_seconds'}
    if (identity['arguments'] != {k: v for k, v in arguments.items() if k not in runtime_only}
            or identity['dependencies'] != conditions['dependencies']
            or identity['cache_sha256'] != conditions['cache_sha256']
            or identity['backend'] != torch.device(arguments['device']).type):
        raise ValueError('Training identity disagrees with recorded conditions')

    normalization = conditions.get('normalization')
    if normalization is not None:
        from fit_leading_normalization import validate_contract
        validate_contract(normalization, identity['cache_sha256'])
    if (bool(arguments.get('normalization')) != (normalization is not None)
            or identity.get('normalization_contract_sha256') != (normalization or {}).get('contract_sha256')):
        raise ValueError('Normalization disagrees with training identity')

    root = (run / 'source').resolve()
    sources = identity['source_sha256']
    if 'scripts/train_leading.py' not in sources:
        raise ValueError('Missing trainer in source identity')
    for name, checksum in sources.items():
        path = (root / name).resolve()
        if (Path(name).is_absolute() or not path.is_relative_to(root)
                or conditions['source_sha256'].get(name) != checksum or file_hash(path) != checksum):
            raise ValueError(f'Training source mismatch for {name}')
    return identity


def export_final(run, output, *, expected_passes=None):
    run, output = Path(run), Path(output)
    if os.path.lexists(output):
        raise FileExistsError(output)
    conditions = json.loads((run / 'conditions.json').read_text())
    result = json.loads((run / 'result.json').read_text())
    status = json.loads((run / 'status.json').read_text())
    arguments = conditions['arguments']
    budget = arguments['epochs']
    if (type(budget) is not int or budget < 1 or result['conditions'] != conditions
            or status['state'] != 'complete' or status['pass'] != budget
            or (expected_passes is not None and expected_passes != budget)):
        raise ValueError('A completed run matching the requested pass budget is required')
    identity = verified_identity(run, conditions)
    epochs = [json.loads(line) for line in (run / 'epochs.jsonl').read_text().splitlines()]
    if [row['pass'] for row in epochs] != list(range(1, budget + 1)):
        raise ValueError('Pass log differs from the completed budget')
    final = epochs[-1]
    score = final['validation_rmse_yards']
    kind = final['evaluated_model']
    if (type(score) not in (int, float) or not math.isfinite(score) or score < 0
            or final['total_passes'] != budget or status['total_passes'] != budget
            or score != status['validation_rmse_yards'] or kind != status['evaluated_model']):
        raise ValueError('Invalid final-pass metric or conflicting final evaluation records')

    pointer = run / 'training_state/latest.json'
    manifest = json.loads(pointer.read_text())
    state = load_training_state(pointer, identity)
    if (state['completed_pass'] != budget or manifest != json.loads(pointer.read_text())
            or manifest['file'] != f'pass_{budget:06d}.pt'):
        raise ValueError('Committed training state differs from the final pass')
    if (state['elapsed_seconds'] != final['elapsed_seconds']
            or state['best_pass'] != final['best_pass'] or state['best_pass'] != result['best_pass']
            or state['best_score'] != final['best_rmse_yards'] or state['best_score'] != result['best_rmse_yards']):
        raise ValueError('Committed training state differs from the completed run records')
    expected_kind = 'ema' if budget > arguments['ema_start'] else 'live'
    if kind != expected_kind or (state['ema'] is not None) != (kind == 'ema'):
        raise ValueError('Evaluated model disagrees with committed EMA state or schedule')
    weights = state['ema']['state'] if kind == 'ema' else state['model_state']
    if not isinstance(weights, dict) or not weights:
        raise ValueError('Missing evaluated model state dictionary')
    checkpoint = {key: arguments[key] for key in ('model', 'controls', 'hidden_dim')}
    checkpoint.update(state_dict=weights, conditions=conditions, epoch=budget,
                      rmse_yards=score, model_kind=kind, selection='fixed_final_pass',
                      source_training_state_sha256=manifest['sha256'])

    # An exclusive hard link publishes complete bytes even if two exporters race.
    with NamedTemporaryFile(dir=output.parent, prefix='.final-pass-', delete=False) as stream:
        temporary = Path(stream.name)
        try:
            torch.save(checkpoint, stream)
            stream.flush()
            os.fsync(stream.fileno())
            checksum = file_hash(temporary)
            os.link(temporary, output)
        finally:
            temporary.unlink()
    return {'output': str(output), 'sha256': checksum, 'source_training_state_sha256': manifest['sha256'],
            'epoch': budget, 'model_kind': kind, 'rmse_yards': score}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', type=Path, required=True, help='Completed train_leading run directory')
    parser.add_argument('--output', type=Path, required=True, help='New prediction checkpoint path')
    parser.add_argument('--expected-passes', type=int, help='Require this independently specified budget')
    args = parser.parse_args()
    print(json.dumps(export_final(args.run, args.output, expected_passes=args.expected_passes)))


if __name__ == '__main__':
    main()
