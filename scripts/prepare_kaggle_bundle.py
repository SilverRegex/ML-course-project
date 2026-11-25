"""Stage a model dataset and inference notebook without uploading either."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import zipfile


ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--kind', choices=['reference', 'controlled'], required=True)
    parser.add_argument('--owner', help='Kaggle username, required to stage upload metadata')
    parser.add_argument('--slug', default='nfl-course-trajectory-model')
    parser.add_argument('--allow-validation-model', action='store_true',
                        help='Stage a validation model for explicit pipeline verification')
    args = parser.parse_args()
    run, output = args.run.resolve(), args.output.resolve()
    if not output.is_relative_to(ROOT):
        raise ValueError('Bundle files must remain in this workspace')
    if args.owner and not re.fullmatch(r'[a-zA-Z0-9_-]+', args.owner):
        raise ValueError('Invalid Kaggle username')
    if not re.fullmatch(r'[a-z0-9-]+', args.slug):
        raise ValueError('Slug must use lowercase letters, digits and hyphens')
    conditions = json.loads((run / 'conditions.json').read_text())
    final = (run / 'final.pt').is_file()
    if not final and not args.allow_validation_model:
        raise ValueError('Expected all-data final.pt; use explicit flag for validation-model smoke testing')
    if final:
        result = json.loads((run / 'result.json').read_text())
        if result.get('conditions') != conditions:
            raise ValueError('Final result and training conditions disagree')
        if result.get('checkpoint_sha256') != sha256(run / 'final.pt'):
            raise ValueError('Final checkpoint checksum differs from the completed run')
        if result.get('smoke_only'):
            raise ValueError('A smoke-only model cannot be staged as a final submission')
        if conditions.get('training_weeks') != list(range(1, 19)) or conditions['validation_plays'] != 0:
            raise ValueError('Final model must use all labeled weeks with no final-fit validation')
    output.mkdir(parents=True, exist_ok=False)
    dataset, notebook = output / 'dataset', output / 'notebook'
    dataset.mkdir()
    notebook.mkdir()
    model = run / ('final.pt' if final else 'best.pt')
    shutil.copyfile(model, dataset / 'model.pt')
    source_paths = ['src/nfl_neural_predict.py', 'src/nfl_sequence.py', 'src/nfl_data.py',
                    'src/nfl_feats.py']
    source_paths += (['src/nfl_reference_predict.py'] if args.kind == 'reference'
                     else ['src/nfl_champion.py', 'src/nfl_gru.py'])
    for name in source_paths:
        destination = dataset / name
        destination.parent.mkdir(exist_ok=True)
        shutil.copyfile(ROOT / name, destination)
    # Kaggle datasets create skips subdirectories by default. Package project
    # modules as a top-level archive so every required module is uploaded.
    with zipfile.ZipFile(dataset / 'code.zip', 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(source_paths):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, (dataset / name).read_bytes())
    shutil.rmtree(dataset / 'src')
    if args.kind == 'reference':
        shutil.copyfile(ROOT / 'research/public_solutions/code/chack3/nfl2026-1st-place-train/source.py',
                        dataset / 'champion_source.py')
    (dataset / 'training_conditions.json').write_text(json.dumps(conditions, indent=2) + '\n')
    files = {str(path.relative_to(dataset)): sha256(path) for path in dataset.rglob('*') if path.is_file()}
    manifest = {'created_at_utc': datetime.now(timezone.utc).isoformat(), 'model_kind': args.kind,
                'run': str(run), 'final_all_data_model': final,
                'git_commit': subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
                'files_sha256': files, 'training_conditions': conditions,
                'competition': 'nfl-big-data-bowl-2026-prediction'}
    (dataset / 'bundle_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    shutil.copyfile(ROOT / 'submissions/kaggle_inference.py', notebook / 'inference.py')
    if args.owner:
        dataset_id = f'{args.owner}/{args.slug}'
        (dataset / 'dataset-metadata.json').write_text(json.dumps({
            'title': 'NFL Course Trajectory Model', 'id': dataset_id,
            'licenses': [{'name': 'other'}]}, indent=2) + '\n')
        (notebook / 'kernel-metadata.json').write_text(json.dumps({
            'id': f'{args.owner}/{args.slug}-inference',
            'title': ' '.join(word.capitalize() if word != 'nfl' else 'NFL'
                              for word in f'{args.slug}-inference'.split('-')),
            'code_file': 'inference.py', 'language': 'python', 'kernel_type': 'script',
            'is_private': True, 'enable_gpu': True, 'enable_internet': False,
            'dataset_sources': [dataset_id],
            'competition_sources': ['nfl-big-data-bowl-2026-prediction'],
            'kernel_sources': []}, indent=2) + '\n')
    print(json.dumps({'dataset': str(dataset), 'notebook': str(notebook),
                      'final_model': final, 'upload_metadata': bool(args.owner),
                      'model_sha256': files['model.pt']}, indent=2))


if __name__ == '__main__':
    main()
