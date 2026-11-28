"""Preserve one checksum-verified generation of sources, outside the inference bundle."""
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import zipfile


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f'Existing receipt differs: {path}')
        return
    with path.open('xb') as stream:
        stream.write(data)


def main(directory):
    here = Path(__file__).resolve().parent
    root = here.parents[1]
    out = root / 'runtime/route_clock_delivery'
    if directory.parent != out or len(os.sched_getaffinity(0)) > 10:
        raise ValueError('Use a local validation run and no more than ten CPU cores')
    receipt_bytes = (directory / 'receipt.json').read_bytes()
    receipt = json.loads(receipt_bytes)
    manifest_bytes = (out / 'payload/manifest.json').read_bytes()
    if not receipt['accepted'] or digest(manifest_bytes) != receipt['manifest_sha256']:
        raise ValueError('Not the accepted generation')
    manifest = json.loads(manifest_bytes)
    delivery_sources = {'build.py': receipt['archive']['build_source'],
                        'adapter.py': manifest['files']['adapter.py'],
                        'worker.py': receipt['worker_source'], 'audit.py': receipt['audit_source'],
                        'validate.sh': receipt['launcher_source']}
    expected = dict(manifest['source_generation'])
    expected.update({str((here / name).relative_to(root)): token for name, token in delivery_sources.items()})
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w') as archive:
        for name, token in sorted(expected.items()):
            data = (root / name).read_bytes()
            if digest(data) != token:
                raise ValueError(f'Not the recorded source bytes: {name}')
            info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
    source_bytes = buffer.getvalue()
    save(directory / 'source-generation.zip', source_bytes)
    with zipfile.ZipFile(directory / 'source-generation.zip') as archive:
        if {name: digest(archive.read(name)) for name in archive.namelist()} != expected:
            raise ValueError('Source snapshot readback failed')
    evidence = {'scope': 'Independent local inference delivery; not a new accuracy evaluation',
                'receipt_sha256': digest(receipt_bytes), 'bundle_sha256': receipt['archive']['archive_sha256'],
                'bundle_bytes': receipt['archive']['archive_bytes'], 'source_archive_bytes': len(source_bytes),
                'source_archive_sha256': digest(source_bytes), 'source_files': expected,
                'provenance_script_sha256': digest(Path(__file__).read_bytes())}
    save(directory / 'delivery.json', (json.dumps(evidence, indent=2, sort_keys=True) + '\n').encode())
    print('Verified source bytes for', len(expected), 'files; source archive SHA-256:', digest(source_bytes))


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
