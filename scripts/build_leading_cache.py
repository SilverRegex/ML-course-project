"""Build one raw-coordinate source-numerical cache for leading-model studies."""
import argparse
import json
from pathlib import Path
import pickle
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('data/cache/leading_reference'))
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT):
        raise ValueError('Cache must remain in the project workspace')
    output.mkdir(parents=True, exist_ok=False)
    import numpy as np
    import pandas as pd
    import torch
    import train_champion_reference as source
    source.np, source.pd, source.torch = np, pd, torch
    reference, config, extraction = source.load_reference()
    arguments = source.parser().parse_args(['--output', str(output)])
    train, validation, data, manifest = source.prepare_data(reference, config, arguments, output)
    payload = {'training': train, 'validation': validation, 'data': data,
               'source_configuration': json.loads(json.dumps(dict(config))),
               'source_sha256': source.SOURCE_SHA256, 'source_version': 13,
               'dataset_files': manifest, 'extraction': extraction}
    with (output / 'data.pkl').open('wb') as stream:
        pickle.dump(payload, stream, protocol=5)
    summary = {'training_plays': len(train), 'validation_plays': len(validation),
               'source_sha256': source.SOURCE_SHA256,
               'cache_sha256': source.sha256(output / 'data.pkl'),
               'cache_bytes': (output / 'data.pkl').stat().st_size,
               'source_configuration': payload['source_configuration'], 'dataset_files': manifest}
    source.atomic_json(output / 'manifest.json', summary)
    source.emit(output, 'complete', **{key: summary[key] for key in ('training_plays', 'validation_plays', 'cache_bytes')})


if __name__ == '__main__':
    main()
