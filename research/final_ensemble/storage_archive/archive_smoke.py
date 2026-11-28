"""Mirror the three authorized completed smoke gates, verify, then prune pass states only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
HOST = 't_a800'
REMOTE = '/AIRvePFS/dair/zcy-data/nfl-trajectory/final_ensemble_20261128/storage_archive'
GATES = ('cpu_gate_final', 'cpu_gate_verified', 'cuda_gate')
SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', HOST]


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    temporary = path.with_suffix('.part')
    with temporary.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def remote_python(code, *arguments, input_bytes=None):
    command = shlex.join(['python3', '-c', code, *arguments])
    result = subprocess.run(SSH + [command], input=input_bytes, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE)
    require(result.returncode == 0, 'Remote operation failed: ' + result.stderr.decode(errors='replace'))
    return result.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume', type=Path, help='Verify an already copied immutable archive receipt')
    arguments = parser.parse_args()
    started = time.monotonic()
    run = datetime.now(timezone.utc).strftime('completed_smoke_%Y%m%dT%H%M%S%fZ')
    dest = REMOTE + '/' + run
    receipt_path = HERE / (run + '.json')
    files = []
    for gate in GATES:
        directory = ROOT / 'runtime/held_game_landmarks' / gate
        require(directory.is_dir() and not directory.is_symlink(), 'Unexpected gate path')
        fit = json.loads((directory / 'fit.json').read_bytes())
        require(fit['updates'] == fit['ema_updates'] == 4, 'Gate is not the completed smoke fit')
        require(sha(directory / 'identity.json') == fit['identity'], 'Gate identity differs')
        for arm in ('native', 'long'):
            require(sha(directory / arm / 'final.pt') == fit['finals'][arm], 'Final weight differs')
        for path in sorted(directory.rglob('*')):
            require(not path.is_symlink(), 'Refuse symlink: ' + str(path))
            if path.is_file():
                size = path.stat()
                files.append(dict(path=str(path.relative_to(directory.parent)), bytes=size.st_size,
                                  mtime_ns=size.st_mtime_ns, sha256=sha(path),
                                  prune=bool(re.fullmatch(r'(native|long)/state/pass_\d{6}\.pt',
                                                         str(path.relative_to(directory))))))
    states = [entry for entry in files if entry['prune']]
    require(len(states) == 6 and all(entry['path'].endswith('/state/pass_000002.pt') for entry in states),
            'Authorized completed smoke states differ')
    require(sum(entry['bytes'] for entry in states) > 400_000_000, 'Less than requested recovery')
    receipt = dict(schema='verified-smoke-storage-archive-v1', phase='hashed_before_transfer',
                   host=HOST, remote_directory=dest, source_root=str(ROOT / 'runtime/held_game_landmarks'),
                   files=files, source_sha256=sha(Path(__file__)),
                   free_bytes_before=shutil.disk_usage(ROOT).free,
                   only_pass_state_files_may_be_removed=True)
    write(receipt_path, receipt)
    if arguments.resume is not None:
        receipt_path.unlink()
        previous_path = arguments.resume.resolve()
        require(previous_path.parent == HERE, 'Resume receipt must remain in this archive directory')
        previous = json.loads(previous_path.read_bytes())
        require(previous['schema'] == receipt['schema'] and previous['host'] == HOST
                and previous['phase'] == 'hashed_before_transfer'
                and previous['source_root'] == receipt['source_root']
                and previous['files'] == files and previous['remote_directory'].startswith(REMOTE + '/completed_smoke_'),
                'Resume receipt or local files differ')
        receipt, receipt_path, dest = previous, previous_path, previous['remote_directory']
        receipt['recovery_source_sha256'] = sha(Path(__file__))
        receipt['recovery_reason'] = 'Remote default Python 3.8 lacks hashlib.file_digest; use streaming SHA256'
        print('Resume verification of existing remote copy: ' + dest, flush=True)
    else:
        print(f'Hashed {len(files)} files; mirror {sum(e["bytes"] for e in files):,} bytes to {HOST}:{dest}', flush=True)
        remote_python('from pathlib import Path; import sys; Path(sys.argv[1]).mkdir(parents=True, exist_ok=False)', dest)

    def transfer(gate):
        source = ROOT / 'runtime/held_game_landmarks' / gate
        command = ['rsync', '-a', '--info=stats1', '--partial', '-e',
                   'ssh -o BatchMode=yes -o ConnectTimeout=10', '--', str(source), HOST + ':' + dest + '/']
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True, text=True)
        print(gate + ': ' + result.stdout.strip(), flush=True)

    if arguments.resume is None:
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(transfer, GATES))
    verify_code = '''import hashlib, json, os, sys
from pathlib import Path
root = Path(sys.argv[1])
manifest = json.loads(sys.stdin.buffer.read())
expected = {entry['path'] for entry in manifest['files']}
actual = {str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()}
assert actual == expected, 'Remote file roster differs'
for entry in manifest['files']:
    path = root / entry['path']
    assert not path.is_symlink() and path.stat().st_size == entry['bytes'], str(path)
    with path.open('rb') as stream:
        hasher = hashlib.sha256()
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            hasher.update(chunk)
        assert hasher.hexdigest() == entry['sha256'], str(path)
manifest['remote_all_file_hashes_verified'] = True
with (root / 'archive_manifest.json').open('x') as stream:
    json.dump(manifest, stream, indent=2, sort_keys=True)
    stream.write('\\n'); stream.flush(); os.fsync(stream.fileno())
print(json.dumps({'files_verified': len(expected), 'bytes_verified': sum(e['bytes'] for e in manifest['files'])}))
'''
    verification = json.loads(remote_python(verify_code, dest, input_bytes=json.dumps(receipt).encode()))
    receipt.update(phase='remote_verified_before_pruning', remote_verification=verification,
                   remote_manifest=dest + '/archive_manifest.json')
    write(receipt_path, receipt)
    for entry in files:
        path = ROOT / 'runtime/held_game_landmarks' / entry['path']
        status = path.stat()
        require(status.st_size == entry['bytes'] and status.st_mtime_ns == entry['mtime_ns']
                and sha(path) == entry['sha256'], 'Local file changed during mirror: ' + str(path))
    print(f'Remote hashes verified for all {len(files)} files; pruning six mirrored pass states only', flush=True)
    removed = []
    for entry in states:
        path = ROOT / 'runtime/held_game_landmarks' / entry['path']
        require(sha(path) == entry['sha256'], 'State changed immediately before prune')
        path.unlink()
        removed.append(entry['path'])
        receipt.update(phase='pruning_verified_states', removed=removed.copy())
        write(receipt_path, receipt)
    for entry in files:
        path = ROOT / 'runtime/held_game_landmarks' / entry['path']
        require(not path.exists() if entry['prune'] else path.is_file() and sha(path) == entry['sha256'],
                'Unexpected retained/pruned file: ' + str(path))
    receipt.update(phase='complete', removed=removed, recovered_bytes=sum(e['bytes'] for e in states),
                   free_bytes_after=shutil.disk_usage(ROOT).free, retained_file_count=len(files)-len(states),
                   seconds=time.monotonic()-started)
    write(receipt_path, receipt)
    print(json.dumps({k: receipt[k] for k in ('phase', 'recovered_bytes', 'free_bytes_after', 'seconds')}), flush=True)
    print('Receipt: ' + str(receipt_path), flush=True)


if __name__ == '__main__':
    main()
