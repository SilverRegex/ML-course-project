"""Run two original-trainer CPU updates per frame and independently replay the final EMA."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NORM = 'research/discovery_20261127_normalization.json'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def run(destination):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or destination.exists():
        raise ValueError('A new output directory and empty CUDA_VISIBLE_DEVICES are required')
    destination.mkdir(parents=True)
    python = sys.executable

    def pipeline(frame):
        output = destination / frame
        output.mkdir()
        with tempfile.TemporaryDirectory(dir=output, prefix='scratch-') as temporary:
            work = Path(temporary)
            checkpoint = work / 'final.pt'
            train = work / 'train'
            commands = [
                [python, 'scripts/train_leading.py', '--output', str(train), '--model', 'discovery_pass_frame',
                 '--controls', json.dumps({'frame': frame}), '--loss', 'discovery', '--device', 'cpu',
                 '--threads', '2', '--workers', '0', '--hidden-dim', '256', '--normalization', NORM,
                 '--precision', 'float32', '--seed', '0', '--epochs', '2', '--batch-size', '64',
                 '--limit-train-plays', '64', '--limit-val-plays', '32', '--ema-start', '0', '--ema-decay', '0.9',
                 '--optimizer', 'radam', '--learning-rate', '0.0005', '--weight-decay', '0.0001', '--clip-norm', '200'],
                [python, 'scripts/export_discovery_final.py', '--run', str(train), '--output', str(checkpoint),
                 '--expected-passes', '2'],
                [python, 'scripts/evaluate_discovery_final.py', '--run', str(train), '--checkpoint', str(checkpoint),
                 '--release', str(ROOT), '--raw-dir', str(ROOT/'data/raw/train'), '--output-dir', str(output/'evaluation'),
                 '--threads', '2', '--preflight'],
            ]
            with (output/'run.log').open('x') as log:
                for args in commands:
                    print(frame, Path(args[1]).name, flush=True)
                    subprocess.run(args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
            report = json.loads((output/'evaluation/final_evaluation.json').read_bytes())
            conditions = json.loads((train/'conditions.json').read_bytes())
            epochs = [json.loads(row) for row in (train/'epochs.jsonl').read_text().splitlines()]
            if ([e['pass'] for e in epochs] != [1,2] or any(e['skipped_optimizer_steps'] for e in epochs)
                    or conditions['training_plays'] != 64 or conditions['validation_plays'] != 32
                    or report['controls'] != {'frame':frame} or report['model_kind'] != 'ema'
                    or report['training_backend'] != 'cpu' or report['evaluation_backend'] != 'cpu'
                    or report['absolute_difference_yards'] > 1e-12 or report['raw_target_rows'] != 1205):
                raise ValueError('Incomplete two-update execution or final replay')
            sources = conditions['training_identity']['source_sha256']
            if sources.get('src/nfl_pass_frame.py') != digest(ROOT/'src/nfl_pass_frame.py'):
                raise ValueError('Pass-frame module missing from frozen source identity')
            return dict(commands=[['.venv-neural/bin/python', *[a.replace(str(work), '<scratch>') for a in args[1:]]]
                                  for args in commands], seed=0, precision='float32', batch_size=64, cpu_threads=2,
                        updates=2, parameter_count=conditions['parameter_count'], epochs=epochs,
                        training_play_ids=json.loads((train/'split.json').read_bytes())['training'],
                        cache_sha256=conditions['cache_sha256'], normalization_sha256=report['normalization_contract_sha256'],
                        final_report_sha256=digest(output/'evaluation/final_evaluation.json'),
                        source_sha256=sources, recorded_rmse=report['recorded_final_rmse_yards'],
                        replay_rmse=report['replay_rmse_yards'], replay_rows=report['raw_target_rows'])

    with ThreadPoolExecutor(max_workers=2) as workers:
        runs = dict(zip(('field','pass'), workers.map(pipeline, ('field','pass')), strict=True))
    if runs['field']['training_play_ids'] != runs['pass']['training_play_ids']:
        raise ValueError('Unmatched calibration runs')
    (destination/'result.json').write_text(json.dumps(dict(runs=runs, completed_utc=datetime.now(timezone.utc).isoformat(),
                                           driver_sha256=digest(Path(__file__))), indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=HERE/'cpu_acceptance')
    run(p.parse_args().output.resolve())
