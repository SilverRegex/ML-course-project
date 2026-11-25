"""Archive public Kaggle source with version metadata and SHA-256 hashes.

Only source and metadata are downloaded. Code is kept as third-party research
material and is never executed by this downloader. Anonymous public pull
requests work for the notebooks listed in this investigation.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import gzip
import json
from pathlib import Path
from urllib.request import Request, urlopen


def pull(ref, destination):
    owner, slug = ref.split('/')
    endpoint = f'https://www.kaggle.com/api/v1/kernels/pull/{owner}/{slug}'
    request = Request(endpoint, headers={'Accept': 'application/json',
                                          'User-Agent': 'nfl-course-project-research'})
    with urlopen(request, timeout=30) as response:
        raw = response.read()
    payload = json.loads(raw)
    metadata = payload['metadata']
    blob = payload['blob']
    source = blob.get('sourceNullable') or blob['source']
    if metadata['ref'] != ref:
        raise ValueError(f'Unexpected source reference for {ref}')
    kind = metadata.get('kernelTypeNullable') or metadata['kernelType']
    extension = '.ipynb' if kind == 'notebook' else '.py'
    folder = destination / 'code' / owner / slug
    folder.mkdir(parents=True, exist_ok=True)
    source_path = folder / ('source' + extension)
    compression = None
    if kind == 'notebook':
        source_path = source_path.with_suffix('.ipynb.gz')
        source_path.write_bytes(gzip.compress(source.encode('utf-8'), mtime=0))
        compression = 'gzip'
    else:
        source_path.write_text(source, encoding='utf-8')
    (folder / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    if kind == 'notebook':
        notebook = json.loads(source)
        cells = []
        for index, cell in enumerate(notebook['cells']):
            if cell['cell_type'] == 'code':
                content = cell.get('source', [])
                text = content if isinstance(content, str) else ''.join(content)
                cells.append(f'# Cell {index}\n{text}')
        (folder / 'source.py').write_text('\n\n'.join(cells) + '\n', encoding='utf-8')
    return {
        'ref': ref,
        'url': f'https://www.kaggle.com/code/{ref}',
        'endpoint': endpoint,
        'retrieved_at_utc': datetime.now(timezone.utc).isoformat(),
        'version': metadata['currentVersionNumber'],
        'kernel_id': metadata['id'],
        'title': metadata['title'],
        'author': metadata['author'],
        'kernel_type': kind,
        'source_file': str(source_path.relative_to(destination)),
        'compression': compression,
        'source_sha256': hashlib.sha256(source.encode('utf-8')).hexdigest(),
        'response_sha256': hashlib.sha256(raw).hexdigest(),
        'source_bytes': len(source.encode('utf-8')),
        'dependencies': {name: metadata.get(name, []) for name in
                         ['datasetDataSources', 'kernelDataSources', 'competitionDataSources', 'modelDataSources']},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('refs', nargs='+', help='Public notebook references in owner/slug format')
    parser.add_argument('--destination', type=Path, default=Path('research/public_solutions'))
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    manifest_path = args.destination / 'manifest.json'
    previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else {'notebooks': [], 'failures': []}
    records = {entry['ref']: entry for entry in previous['notebooks']}
    failures = {entry['ref']: entry for entry in previous['failures']}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        pending = {executor.submit(pull, ref, args.destination): ref for ref in dict.fromkeys(args.refs)}
        for future in as_completed(pending):
            ref = pending[future]
            try:
                record = future.result()
            except Exception as error:
                failures[ref] = {'ref': ref, 'error': str(error)}
                print(f'FAILED {ref}: {error}', flush=True)
            else:
                records[ref] = record
                failures.pop(ref, None)
                print(f"Downloaded {ref} version {record['version']} ({record['source_bytes']} bytes)", flush=True)
    manifest = {'notebooks': sorted(records.values(), key=lambda record: record['ref']),
                'failures': sorted(failures.values(), key=lambda record: record['ref'])}
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    if failures:
        raise SystemExit('Some public sources could not be fetched; see manifest.json')


if __name__ == '__main__':
    main()
