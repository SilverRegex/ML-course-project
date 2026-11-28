"""Verified offload of completed training states to the authorized remote archive.

``archive_completed_run(directory, remote=DEFAULT_REMOTE)`` verifies the final
fit and its last resumable state, mirrors the complete reproducibility subset,
verifies every remote byte digest, and removes only ``state/pass_*.pt``. Final
weights, state pointers and compact provenance stay local. A completed smoke run
additionally requires its independent gate_acceptance.json receipt.
"""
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
ROOT = HERE.parents[1]
DEFAULT_REMOTE = 't_a800:/AIRvePFS/dair/zcy-data/nfl-trajectory/final_ensemble_20261128/storage_archive'
FAILURE = ROOT/'runtime/final_ensemble/admission_failures/string_game_ids'
SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, value):
    temporary = path.with_name(path.name + '.partial')
    with temporary.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    temporary.replace(path)


def target(remote):
    require(isinstance(remote, str) and remote.startswith(DEFAULT_REMOTE), 'Remote outside authorized archive')
    host, path = remote.split(':', 1)
    require(host == 't_a800' and (remote == DEFAULT_REMOTE or remote.startswith(DEFAULT_REMOTE + '/'))
            and '..' not in Path(path).parts, 'Unapproved archive target')
    return host, path


def remote_python(host, code, *arguments, payload=None):
    result = subprocess.run(SSH + [host, shlex.join(['python3', '-c', code, *arguments])],
                            input=payload, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    require(result.returncode == 0, 'Remote verification failed: ' + result.stderr.decode(errors='replace'))
    return result.stdout


def enumerate_files(directory, paths, prune):
    records = []
    for path in sorted(paths):
        require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(directory),
                'Unexpected archive source: ' + str(path))
        status = path.stat()
        name = str(path.relative_to(directory))
        records.append(dict(path=name, sha256=sha(path), bytes=status.st_size,
                            mtime_ns=status.st_mtime_ns, prune=bool(prune(name))))
    require(len({r['path'] for r in records}) == len(records), 'Duplicate archive path')
    return records


def mirror_and_prune(directory, records, remote, kind):
    directory = directory.resolve(strict=True)
    host, base = target(remote)
    marker = directory/'storage_archive.json'
    require(not marker.exists(), 'Archive receipt exists; use archive_completed_run for idempotent lookup')
    identity = hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
    remote_directory = base + '/' + kind + '_' + identity[:24]
    receipt = dict(schema='completed-training-storage-archive-v1', phase='hashed_before_transfer',
                   kind=kind, source_directory=str(directory), host=host, remote_directory=remote_directory,
                   files=records, archive_source_sha256=sha(Path(__file__)),
                   free_bytes_before=shutil.disk_usage(ROOT).free,
                   started_utc=datetime.now(timezone.utc).isoformat())
    write(marker, receipt)
    files_list = directory/'storage_archive.files'
    with files_list.open('x') as stream:
        stream.write(''.join(r['path']+'\n' for r in records))
    print(f'Mirroring {directory}: {len(records)} files/{sum(r["bytes"] for r in records):,} bytes', flush=True)
    remote_python(host, 'from pathlib import Path; import sys; Path(sys.argv[1]).mkdir(parents=True,exist_ok=True)', remote_directory)
    command = ['rsync', '-a', '--partial', '--info=stats1', '--files-from='+str(files_list),
               '-e', 'ssh -o BatchMode=yes -o ConnectTimeout=10', '--', str(directory)+'/',
               host+':'+remote_directory+'/']
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    require(result.returncode == 0, 'Archive transfer failed: ' + result.stdout)
    print(result.stdout.strip(), flush=True)
    # The default remote Python is 3.8; use only APIs supported there.
    code = '''import hashlib,json,os,sys
from pathlib import Path
root=Path(sys.argv[1]); manifest=json.loads(sys.stdin.buffer.read())
for entry in manifest['files']:
    p=root/entry['path']
    assert p.is_file() and not p.is_symlink() and p.stat().st_size==entry['bytes'],str(p)
    h=hashlib.sha256()
    with p.open('rb') as stream:
        for chunk in iter(lambda:stream.read(8388608),b''): h.update(chunk)
    assert h.hexdigest()==entry['sha256'],str(p)
manifest['all_remote_hashes_verified']=True
p=root/'archive_manifest.json'
if p.exists(): assert json.loads(p.read_bytes())==manifest,'Remote manifest conflicts'
else:
    with p.open('x') as stream:
        json.dump(manifest,stream,indent=2,sort_keys=True);stream.write('\\n');stream.flush();os.fsync(stream.fileno())
print(json.dumps({'files':len(manifest['files']),'bytes':sum(r['bytes'] for r in manifest['files'])}))
'''
    verified = json.loads(remote_python(host, code, remote_directory, payload=json.dumps(receipt).encode()))
    # Persist remote evidence before the first local deletion.
    receipt.update(phase='remote_verified_before_pruning', remote_verification=verified,
                   remote_manifest=remote_directory+'/archive_manifest.json')
    write(marker, receipt)
    for record in records:
        path = directory/record['path']; status = path.stat()
        require(status.st_size == record['bytes'] and status.st_mtime_ns == record['mtime_ns']
                and sha(path) == record['sha256'], 'Source changed during archival: ' + str(path))
    removed = []
    for record in records:
        if record['prune']:
            path = directory/record['path']
            require(sha(path) == record['sha256'], 'Source changed before prune')
            path.unlink(); removed.append(record['path'])
            receipt.update(phase='pruning_verified_states', removed=removed.copy())
            write(marker, receipt)
    receipt.update(phase='complete', removed=removed,
                   recovered_bytes=sum(r['bytes'] for r in records if r['prune']),
                   free_bytes_after=shutil.disk_usage(ROOT).free)
    write(marker, receipt)
    print(json.dumps(dict(archive=host+':'+remote_directory, recovered_bytes=receipt['recovered_bytes'],
                          free_bytes_after=receipt['free_bytes_after'])), flush=True)
    return receipt


def archive_completed_run(directory, remote=DEFAULT_REMOTE):
    """Offload a finished, receipt-bound fit; never prune final.pt/latest.json."""
    directory = Path(directory).resolve(strict=True)
    require(directory.is_relative_to((ROOT/'runtime/final_ensemble').resolve())
            and not directory.is_relative_to(FAILURE.resolve()), 'Run outside the authorized final campaign')
    identity, fit = read(directory/'identity.json'), read(directory/'fit.json')
    require(sha(directory/'identity.json') == fit['identity_sha256']
            and sha(directory/'final.pt') == fit['final_sha256'], 'Final fit/identity checksum mismatch')
    normalization = read(directory/'normalization.json')
    body = {k:v for k,v in normalization.items() if k!='contract_sha256'}
    norm_hash = hashlib.sha256(json.dumps(body,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    require(norm_hash == normalization['contract_sha256'] == identity['normalization_sha256']
            == fit['normalization_sha256'], 'Normalization provenance mismatch')
    passes, ema_start = (2, 0) if identity['smoke'] else (120, 30)
    steps = identity['fit_plays']//64
    require(identity['epochs'] == fit['final_pass'] == passes and identity['ema_start'] == ema_start
            and identity['steps_per_pass'] == steps and fit['updates'] == passes*steps
            and fit['ema_updates'] == (passes-ema_start)*steps and fit['skipped_updates'] == 0
            and identity['selection'] == 'fixed_final_ema', 'Completed fitting budget differs')
    pointer = read(directory/'state/latest.json')
    require(pointer['format_version'] == 1 and pointer['completed_pass'] == passes
            and pointer['file'] == f'pass_{passes:06d}.pt', 'Wrong completed state pointer')
    marker = directory/'storage_archive.json'
    if marker.exists():
        receipt = read(marker)
        require(receipt['phase'] == 'complete' and receipt['source_directory'] == str(directory)
                and (receipt['host']+':'+receipt['remote_directory']).startswith(remote+'/'),
                'Incomplete/conflicting archive requires explicit recovery')
        return receipt
    state = directory/'state'/pointer['file']
    require(sha(state) == pointer['sha256'], 'Latest resumable state checksum mismatch')
    if identity['smoke']:
        acceptance = read(directory/'gate_acceptance.json')
        require(acceptance['passed'] is True and acceptance['final_sha256'] == fit['final_sha256']
                and acceptance['updates'] == fit['updates'] and acceptance['held_plays'] > 0,
                'Completed smoke gate lacks valid independent acceptance')
    # Loading is CPU-only, after the source state is digest-verified.
    import torch
    payload = torch.load(state, map_location='cpu', weights_only=True)
    final = torch.load(directory/'final.pt', map_location='cpu', weights_only=True)
    require(payload['identity'] == identity == final['conditions'] and final['normalization'] == normalization
            and payload['completed_pass'] == passes and payload['selection'] is None
            and payload['ema']['decay'] == .9995 and payload['ema']['updates'] == fit['ema_updates']
            and final['epoch'] == passes and final['model_kind'] == 'ema', 'Final resumable state identity differs')
    require({int(v['step']) for v in payload['optimizer_state']['state'].values()} == {fit['updates']},
            'Final optimizer update counts differ')
    require(set(final['state_dict']) == set(payload['ema']['state']) and
            all(torch.equal(value, payload['ema']['state'][key]) for key,value in final['state_dict'].items()),
            'Final export is not the last EMA')
    del payload, final
    paths = [directory/name for name in ('identity.json','fit.json','normalization.json','final.pt','epochs.jsonl','state/latest.json')]
    paths.extend(directory.glob('state/pass_*.pt'))
    for name in ('gate_acceptance.json','seal.json','isolation.json','predictions.parquet'):
        if (directory/name).is_file(): paths.append(directory/name)
    records = enumerate_files(directory, paths, lambda name: bool(re.fullmatch(r'state/pass_\d{6}\.pt',name)))
    require(sum(r['prune'] for r in records) == 1, 'Expected exactly the last completed resumable state')
    return mirror_and_prune(directory, records, remote, 'completed_run')


def archive_failed_admission(remote=DEFAULT_REMOTE):
    """Authorized invalid string-game-ID gates: mirror everything; prune .pt only."""
    directory = FAILURE.resolve(strict=True)
    for gate in ('cpu_native','cpu_long','cpu_role'):
        run = directory/'gates'/gate
        identity, fit = read(run/'identity.json'), read(run/'fit.json')
        require(identity['smoke'] and identity['epochs'] == 2 and identity['held_plays'] == 0
                and fit['updates'] == fit['ema_updates'] == 4
                and sha(run/'identity.json') == fit['identity_sha256']
                and sha(run/'final.pt') == fit['final_sha256'], 'Unexpected quarantined admission failure')
        pointer=read(run/'state/latest.json')
        require(pointer['completed_pass'] == 2 and sha(run/'state'/pointer['file']) == pointer['sha256'],
                'Quarantined resumable state differs')
    files = [p for p in directory.rglob('*') if p.is_file()]
    records = enumerate_files(directory, files, lambda name: name.endswith('.pt'))
    require(sum(r['prune'] for r in records) == 6, 'Expected three invalid final/state pairs')
    return mirror_and_prune(directory, records, remote, 'invalid_admission')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('completed','invalid-admission','cpu-gates'))
    parser.add_argument('directory',type=Path,nargs='?')
    parser.add_argument('--remote',default=DEFAULT_REMOTE)
    args=parser.parse_args()
    if args.action=='completed':
        require(args.directory is not None,'Completed archival needs a run directory')
        archive_completed_run(args.directory,args.remote)
    elif args.action=='invalid-admission':
        archive_failed_admission(args.remote)
    else:
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(lambda name:archive_completed_run(ROOT/'runtime/final_ensemble/gates'/name,args.remote),
                          ('cpu_native','cpu_long','cpu_role')))
