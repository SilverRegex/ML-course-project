"""Run the bounded pair through the common trainer, final exporter and raw-key evaluator."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_leading_experiments as launcher


def run_job(job, settings):
    directory = Path(settings['root']) / 'runs' / job.name
    # Keep the launcher's job schema and every recipe flag for the CPU check.
    train = launcher.build_command(job, settings, 0)
    train[train.index('--device') + 1] = 'cpu'
    final = directory / 'final.pt'
    evaluation = directory / 'evaluation'
    commands = [
        train,
        [sys.executable, 'scripts/export_discovery_final.py', '--run', str(directory), '--output', str(final),
         '--expected-passes', str(job.epochs)],
        [sys.executable, 'scripts/evaluate_discovery_final.py', '--preflight', '--run', str(directory),
         '--checkpoint', str(final), '--release', str(directory / 'source'), '--cache', settings['cache'],
         '--raw-dir', 'data/raw/train', '--output-dir', str(evaluation), '--threads', str(settings['threads'])],
    ]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1', PYTHONHASHSEED=str(job.seed),
               OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS=str(settings['threads']), MKL_NUM_THREADS=str(settings['threads']))
    log = Path(settings['root']) / (job.name + '.log')
    with log.open('x') as stream:
        for cmd in commands:
            print(json.dumps(cmd), file=stream, flush=True)
            subprocess.run(cmd, check=True, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
    report = json.loads((evaluation / 'final_evaluation.json').read_bytes())
    epochs = [json.loads(row) for row in (directory / 'epochs.jsonl').read_text().splitlines()]
    conditions = json.loads((directory / 'conditions.json').read_bytes())
    if (len(epochs) != 2 or any(row['skipped_optimizer_steps'] != 0 or row['evaluated_model'] != 'ema' for row in epochs)
            or report['training_backend'] != 'cpu' or report['selection'] != 'fixed_final_pass' or report['epoch'] != 2
            or report['controls'] != job.controls or conditions['training_plays'] != job.limit_train_plays
            or conditions['validation_plays'] != job.limit_val_plays or 'position_loss' not in epochs[-1]['train_components']):
        raise ValueError('Incomplete CPU admission: ' + job.name)
    return dict(job=job.name, epochs=epochs, train_plays=conditions['training_plays'], train_rows=conditions['training_target_rows'],
                optimizer_updates=len(epochs) * (conditions['training_plays'] // settings['batch_size']),
                parameters=conditions['parameter_count'], evaluation=report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='Fresh local output directory inside the workspace')
    args = parser.parse_args()
    directory = launcher.workspace_path(args.output)
    plan_path = HERE / 'preflight_plan.json'
    plan = launcher.read_json(plan_path)
    jobs = launcher.validate_jobs(plan)
    trainer = ROOT / 'scripts/train_leading.py'
    cache = ROOT / 'data/cache/leading_reference'
    if launcher.validate_assets(jobs, cache, trainer) != plan['cache_sha256']:
        raise ValueError('CPU preflight cache differs from the plan')
    directory.mkdir(parents=True, exist_ok=False)
    settings = dict(root=str(directory), python=sys.executable, trainer=str(trainer), cache=str(cache),
                    batch_size=64, workers=0, threads=2)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda job: run_job(job, settings), jobs))
    a, b = (row['evaluation'] for row in results)
    same = ('training_source_sha256', 'cache_sha256', 'normalization_contract_sha256', 'run_split_sha256',
            'raw_target_sha256', 'raw_target_rows', 'model_kind', 'seed', 'batch_size')
    if any(a[k] != b[k] for k in same) or results[0]['parameters'] != results[1]['parameters']:
        raise ValueError('Source, layout or replay population differs across the matched pair')
    receipt = dict(preflight_plan_sha256=launcher.digest(plan_path), training_plan_sha256=launcher.digest(HERE / 'training_plan.json'),
                   batch_size=64, loader_workers=0, threads_per_job=2, jobs=results)
    (directory / 'receipt.json').write_text(json.dumps(receipt, indent=2, allow_nan=False) + '\n')
    print(json.dumps({row['job']: row['evaluation']['replay_rmse_yards'] for row in results}))


if __name__ == '__main__':
    main()
