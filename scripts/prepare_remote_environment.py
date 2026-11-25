"""Restore a checksum-verified copied neural environment within zcy-data.

Run using the remote host's standard Python; never change shell/profile files.
Waits for independently transferred archive parts, verifies each and the archive,
then repairs only workspace-local interpreter symlinks/configuration.
"""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time

BASE = Path('/AIRvePFS/dair/zcy-data/nfl-trajectory')
PYTHON = Path('/AIRvePFS/dair/zcy-data/zcy-home/miniconda3/bin/python')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    deadline = time.monotonic() + 1200
    manifest_path = BASE / 'delivery/environment_archive_manifest.json'
    while not manifest_path.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError('Environment manifest transfer did not complete')
        print(json.dumps({'event': 'waiting_for_archive_manifest'}), flush=True)
        time.sleep(15)
    manifest = json.loads(manifest_path.read_text())
    parts = BASE / 'delivery/env-parts'
    for row in manifest['parts']:
        path = parts / row['name']
        while not path.is_file() or path.stat().st_size != row['bytes']:
            if time.monotonic() >= deadline:
                raise TimeoutError('Archive part incomplete: ' + row['name'])
            print(json.dumps({'event': 'waiting_for_part', 'name': row['name']}), flush=True)
            time.sleep(15)
        if digest(path) != row['sha256']:
            raise ValueError('Archive part checksum mismatch: ' + row['name'])
    archive = BASE / 'delivery/neural-env.tar.gz'
    with archive.open('wb') as destination:
        for row in manifest['parts']:
            with (parts / row['name']).open('rb') as stream:
                for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                    destination.write(block)
    if digest(archive) != manifest['archive_sha256']:
        raise ValueError('Combined environment archive checksum mismatch')
    environment = BASE / 'envs/neural'
    environment.mkdir(parents=True, exist_ok=True)
    # The tar payload is trusted only after its complete local-source hash check.
    with tarfile.open(archive, 'r:gz') as stream:
        stream.extractall(environment)
    for name in ('python', 'python3', 'python3.13'):
        path = environment / 'bin' / name
        if path.is_symlink():
            path.unlink()
        elif path.exists():
            raise ValueError('Expected copied Python interpreter symlink: ' + str(path))
        path.symlink_to(PYTHON if name == 'python' else 'python')
    configuration = environment / 'pyvenv.cfg'
    lines = configuration.read_text().splitlines()
    lines = ['home = ' + str(PYTHON.parent) if line.startswith('home =') else line for line in lines]
    configuration.write_text('\n'.join(lines) + '\n')
    python = environment / 'bin/python'
    subprocess.run([str(python), '-c',
        'import sys,torch,numpy,pandas,pyarrow,psutil; '
        'print(sys.version); print(torch.__version__, torch.version.cuda); '
        'print("Copied environment imports passed")'], check=True,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), timeout=90)
    receipt = {'status': 'verified_ready', 'archive_sha256': manifest['archive_sha256'],
               'python': str(python), 'base_python': str(PYTHON), 'global_configuration_changed': False}
    (BASE / 'delivery/environment_ready.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
