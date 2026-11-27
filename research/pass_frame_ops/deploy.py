"""Stage a committed pass-frame pair after fresh local CPU acceptance, then detach on t_a800."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import socket
import subprocess
import sys
import time

BASE = Path('/AIRvePFS/dair/zcy-data/nfl-trajectory')
PARENT = '02fc567318d972e1f6fc80f32b46b12039db5e4f'
PREVIOUS = BASE/'releases/role-priority-02fc567'
HOST = 'nb-1501429561391958784-bwprxfytpdz4'
CACHE = '755699f90f1b62e38429cbd6e354b739fcdd47ce311af89062318cfce372b5dd'
CPU = dict(CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1',
           OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', PYTHONHASHSEED='0')
OPS = Path('research/pass_frame_ops')
SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', 't_a800']


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def run(args, **kwargs):
    return subprocess.run(args, check=True, **kwargs)


def git(root, *args):
    return subprocess.check_output(['git', '-C', str(root), *args], text=True).strip()


def publish(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def check_commit(commit):
    if not re.fullmatch('[a-f0-9]{40}', commit):
        raise ValueError('Supply the full integrated Git commit')


def prepare(root, commit, folder):
    """Use a separate checkout of the selected tree even when the shared workspace is dirty."""
    check_commit(commit)
    git(root, 'merge-base', '--is-ancestor', PARENT, commit)
    folder.mkdir(parents=True, exist_ok=False)
    checkout = folder/'checkout'
    run(['git','clone','-q','--shared','--no-checkout',str(root),str(checkout)])
    git(checkout, 'checkout', '-q', '--detach', commit)
    if sha(checkout/OPS/'deploy.py') != sha(Path(__file__).resolve()):
        raise ValueError('Deployment entry point differs from selected commit')
    (checkout/'.venv-neural').symlink_to(root/'.venv-neural', target_is_directory=True)
    # Keep the resolved cache path inside the checkout for launcher.workspace_path.
    # These trusted read-only input bytes are on the same project filesystem.
    cache = Path('data/cache/leading_reference')
    (checkout/cache).mkdir(parents=True)
    for name in ('manifest.json', 'data.pkl', 'split.json'):
        os.link(root/cache/name, checkout/cache/name)
    raw = Path('data/raw/train')
    (checkout/raw).mkdir(parents=True)
    for name in ('output_2023_w17.csv', 'output_2023_w18.csv'):
        os.link(root/raw/name, checkout/raw/name)
    gate = checkout/'out/neural/pass_frame_local'
    env = dict(os.environ, **CPU)
    # A system/user PYTHONPATH must not substitute different source files in the isolated checkout.
    env['PYTHONPATH'] = str(checkout/'src')
    cmds = [[str(checkout/'.venv-neural/bin/python'), '-m', 'pytest', '-q', '-p', 'no:cacheprovider',
             str(checkout/OPS/'test_ops.py')],
            [str(checkout/'.venv-neural/bin/python'), 'research/pass_frame_registry/cpu_preflight.py', '--output', str(gate)],
            [str(checkout/'.venv-neural/bin/python'), str(OPS/'controller.py'), '--commit', commit,
             '--check-local-receipt', str(gate/'receipt.json')]]
    print('Local preflight log:', folder/'local_preflight.log', flush=True)
    with (folder/'local_preflight.log').open('x') as log:
        for cmd in cmds:
            print(shlex.join(cmd), file=log, flush=True)
            run(cmd, cwd=checkout, env=env, stdout=log, stderr=subprocess.STDOUT)
    bundle = folder/'release.bundle'
    git(checkout, 'bundle', 'create', str(bundle), 'HEAD', '^'+PARENT)
    if git(checkout, 'bundle', 'list-heads', str(bundle)) != commit + ' HEAD':
        raise ValueError('Bundle does not identify the detached commit')
    return bundle, gate/'receipt.json'


def ship(commit):
    root = Path(__file__).resolve().parents[2]
    folder = root/OPS/'local_runs'/(commit+'-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    # No remote directory or worker exists until the two CPU trainer/replay jobs pass.
    bundle, evidence = prepare(root, commit, folder)
    remote = BASE/'delivery'/('pass-frame-'+commit)
    run(SSH+[shlex.join(['mkdir', str(remote)])])
    run(['scp','-q','-o','BatchMode=yes',str(bundle),str(evidence),'t_a800:'+str(remote)+'/'])
    script = Path(__file__).resolve()
    command = ['env', *[k+'='+v for k,v in CPU.items()], str(BASE/'envs/neural/bin/python'), '-',
               '--remote', '--commit', commit,'--bundle-sha',sha(bundle),'--cpu-sha',sha(evidence)]
    with script.open('rb') as f:
        result = run(SSH+[shlex.join(command)], stdin=f, stdout=subprocess.PIPE, text=True)
    receipt = json.loads(result.stdout)
    publish(folder/'remote_start.json', receipt)
    print(json.dumps(receipt, indent=2))


def remote_start(commit, bundle_sha, cpu_sha):
    check_commit(commit)
    if socket.gethostname() != HOST or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('Remote start requires the authorized t_a800 host and CPU controller')
    package = BASE/'delivery'/('pass-frame-'+commit)
    bundle, evidence = package/'release.bundle', package/'receipt.json'
    if sha(bundle) != bundle_sha or sha(evidence) != cpu_sha:
        raise ValueError('Bundle or transported local acceptance checksum mismatch')
    # This campaign has one permanent start owner across commits. Do not retry an ambiguous delivery.
    claim = BASE/'delivery/pass-frame-pair-owner.json'
    root = BASE/'releases'/('pass-frame-'+commit)
    publish(claim, dict(commit=commit, release=str(root), bundle_sha256=bundle_sha, local_cpu_sha256=cpu_sha))
    root.mkdir(exist_ok=False)
    run(['git','clone','--no-checkout','--no-hardlinks','-q',str(PREVIOUS),str(root)])
    git(root, 'bundle', 'verify', str(bundle))
    git(root, 'fetch', '-q', str(bundle), 'HEAD')
    if git(root,'rev-parse','FETCH_HEAD') != commit:
        raise ValueError('Fetched an unexpected commit')
    git(root, 'checkout', '-q','--detach',commit)
    (root/'.venv-neural').symlink_to(BASE/'envs/neural', target_is_directory=True)
    cache = root/'data/cache/leading_reference'
    cache.mkdir(parents=True, exist_ok=False)
    for name in ('manifest.json','data.pkl','split.json'):
        os.link(PREVIOUS/'data/cache/leading_reference'/name, cache/name)
    if sha(cache/'data.pkl') != CACHE:
        raise ValueError('Remote training cache checksum mismatch')
    ops = root/'out/neural/pass_frame_pair'
    ops.mkdir(parents=True)
    os.link(evidence, ops/'local_cpu.json')
    cmd = [str(root/'.venv-neural/bin/python'), '-u', str(root/OPS/'controller.py'), '--commit',commit]
    env = dict(os.environ, **CPU, PYTHONPATH=str(root/'src'))
    intent = dict(commit=commit, bundle_sha256=bundle_sha, local_cpu_sha256=cpu_sha,
                  controller_sha256=sha(root/OPS/'controller.py'), root=str(root), command=cmd)
    publish(ops/'start_intent.json', intent)
    with (ops/'controller.log').open('xb') as stream:
        p = subprocess.Popen(cmd, cwd=root, env=env, start_new_session=True, stdin=subprocess.DEVNULL,
                             stdout=stream, stderr=subprocess.STDOUT)
    import psutil
    receipt = dict(intent, pid=p.pid, created=psutil.Process(p.pid).create_time(), host=HOST)
    publish(ops/'start_receipt.json', receipt)
    for _ in range(60):
        if p.poll() is not None:
            raise RuntimeError(f'Inspect {ops}/controller.log; exit {p.returncode}')
        if (ops/'status.json').is_file():
            state = json.loads((ops/'status.json').read_bytes())
            if state['stage'] == 'failed':
                raise RuntimeError(str(state))
            print(json.dumps(dict(receipt=receipt, status=state)), flush=True)
            return
        time.sleep(1)
    raise TimeoutError(f'Inspect the existing controller receipt in {ops}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--commit', required=True)
    parser.add_argument('--remote', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--bundle-sha', help=argparse.SUPPRESS)
    parser.add_argument('--cpu-sha', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.remote:
        remote_start(args.commit, args.bundle_sha, args.cpu_sha)
    else:
        ship(args.commit)
