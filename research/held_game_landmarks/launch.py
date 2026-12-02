"""Run three isolated paired folds with checked CUDA admission and durable monitoring."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUN = ROOT/'runtime/held_game_landmarks'
RELEASE = RUN/'source'
PYTHON = ROOT/'.venv-neural/bin/python'
UUIDS = {
    2: 'GPU-b6088889-2ce8-928b-c241-99187b189ada',
    4: 'GPU-c449c36c-b7b7-ad9a-7afa-086fc4e5ff58',
    6: 'GPU-fc82bc42-e093-054d-cc92-9ad4c5cd9be7',
}


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def publish(path, value):
    temporary = path.with_suffix('.partial')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def environment(device=None):
    return dict(os.environ, CUDA_VISIBLE_DEVICES='' if device is None else UUIDS[device],
                PYTHONDONTWRITEBYTECODE='1', PYTHONHASHSEED='0', OPENBLAS_NUM_THREADS='1',
                OMP_NUM_THREADS='3', MKL_NUM_THREADS='3', NUMEXPR_NUM_THREADS='1',
                CUBLAS_WORKSPACE_CONFIG=':4096:8')


def stage():
    require(not RELEASE.exists(), 'Isolated source already exists; inspect without restaging')
    gate = read(RUN/'cpu_gate_final/identity.json')
    require(read(RUN/'cpu_gate_final/input_parity.json')['max_abs'] == [0., 0.],
            'Both raw input encodings must match')
    for name, expected in gate['source_sha256'].items():
        require(digest(ROOT/name) == expected, 'CPU-gated source changed: '+name)
    RELEASE.mkdir(parents=True)
    files = {}
    for name in gate['source_sha256']:
        if name.startswith('data/'):
            continue
        target = RELEASE/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT/name, target)
        files[name] = digest(target)
    for name in ('score.py', 'launch.py', 'test_study.py'):
        relative = Path('research/held_game_landmarks')/name
        shutil.copyfile(ROOT/relative, RELEASE/relative)
        files[str(relative)] = digest(RELEASE/relative)
    (RELEASE/'data/cache').mkdir(parents=True)
    (RELEASE/'data/raw').mkdir(parents=True)
    (RELEASE/'data/cache/leading_reference').symlink_to(ROOT/'data/cache/leading_reference', target_is_directory=True)
    (RELEASE/'data/raw/train').symlink_to(ROOT/'data/raw/train', target_is_directory=True)
    publish(RUN/'source_seal.json', dict(files=files, parent_commit=gate['source_commit'],
        cpu_gate_identity_sha256=digest(RUN/'cpu_gate_final/identity.json'),
        protocol_sha256=digest(HERE/'protocol.md'), at_unix=time.time()))


def verify():
    seal = read(RUN/'source_seal.json')
    require(all(digest(RELEASE/name) == value for name, value in seal['files'].items()),
            'Isolated execution source changed')
    return seal


def admission(device):
    raw = subprocess.check_output(['nvidia-smi', '-i', str(device),
        '--query-gpu=uuid,memory.used,memory.free', '--format=csv,noheader,nounits'], text=True)
    uuid, used, free = raw.strip().split(', ')
    require(uuid == UUIDS[device] and int(used) < 100 and int(free) > 16000,
            'Physical device is occupied or remapped')
    return dict(index=device, uuid=uuid, free_mib=int(free))


def start(mode, fold, output, name, device=None, smoke=False):
    command = [str(PYTHON), '-B', '-u', str(RELEASE/'research/held_game_landmarks/experiment.py'),
               mode, str(fold), str(output), '--threads', '3']
    if smoke:
        command.append('--smoke')
    if mode == 'fit':
        command.extend(['--device', 'cpu' if device is None else 'cuda'])
    intent = RUN/(name+'_intent.json')
    require(not intent.exists(), 'Prior launch intent exists; no automatic retry')
    inventory = admission(device) if device is not None else None
    publish(intent, dict(argv=command, visible=environment(device)['CUDA_VISIBLE_DEVICES'],
                         inventory=inventory, at_unix=time.time(), source=digest(RUN/'source_seal.json')))
    logfile = RUN/(name+'.log')
    with logfile.open('x') as stream:
        process = subprocess.Popen(command, cwd=RELEASE, env=environment(device), stdin=subprocess.DEVNULL,
                                   stdout=stream, stderr=subprocess.STDOUT)
    publish(RUN/(name+'_process.json'), dict(pid=process.pid, argv=command, start_unix=time.time()))
    return process


def wait_group(processes, stage_name):
    begun = time.monotonic()
    while True:
        states = {name: process.poll() for name, process in processes.items()}
        free = shutil.disk_usage(RUN).free
        report = dict(stage=stage_name, at_unix=time.time(), elapsed_seconds=time.monotonic()-begun,
                      processes={name: dict(pid=processes[name].pid, exit=value) for name, value in states.items()},
                      disk_free_bytes=free, alerts=[])
        for fold in (1,2,3):
            path = RUN/f'fold_{fold}/epochs.jsonl'
            if path.is_file():
                last = read_last(path)
                report[f'fold_{fold}'] = last
                if time.time()-path.stat().st_mtime > 240:
                    report['alerts'].append(f'Fold {fold} progress is stale')
        if free < 300*2**20:
            report['alerts'].append('Disk free space below 300 MiB')
        publish(RUN/'status.json', report)
        with (RUN/'monitor.jsonl').open('a') as stream:
            print(json.dumps(report), file=stream)
        failures = {name: value for name, value in states.items() if value not in (None, 0)}
        require(not failures, 'Child failed; surviving jobs retain their states: '+str(failures))
        if all(value == 0 for value in states.values()):
            return
        time.sleep(30)


def read_last(path):
    return json.loads(path.read_text().splitlines()[-1])


def run():
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN/'owner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not (RUN/'status.json').exists(), 'Existing campaign status; inspect before restart')
        if not RELEASE.exists():
            stage()
        verify()
        require(shutil.disk_usage(RUN).free > 1400*2**20, 'Insufficient space for three resumable pairs')
        gate = RUN/'cuda_gate'
        wait_group({'gate': start('fit', 1, gate, 'cuda_gate', device=2, smoke=True)}, 'cuda_gate')
        wait_group({'replay': start('predict', 1, gate, 'cuda_gate_replay', smoke=True)}, 'cuda_gate_replay')
        require(read(gate/'input_parity.json')['max_abs'] == [0., 0.], 'CUDA gate input parity failed')
        require(read(gate/'fit.json')['updates'] == 4 and read(gate/'seal.json')['smoke'] is True,
                'Incomplete actual CUDA gate')
        verify()
        processes = {f'fold_{fold}': start('fit', fold, RUN/f'fold_{fold}', f'fold_{fold}', device=device)
                     for fold, device in zip((1,2,3), (2,4,6))}
        wait_group(processes, 'full_training')
        verify()
        processes = {f'fold_{fold}': start('predict', fold, RUN/f'fold_{fold}', f'fold_{fold}_replay')
                     for fold in (1,2,3)}
        wait_group(processes, 'raw_replay')
        command = [str(PYTHON), '-B', '-u', str(RELEASE/'research/held_game_landmarks/score.py'),
                   '--runs', *[str(RUN/f'fold_{fold}') for fold in (1,2,3)], '--output', str(RUN/'scored')]
        with (RUN/'score.log').open('x') as stream:
            subprocess.run(command, cwd=RELEASE, env=environment(), stdout=stream,
                           stderr=subprocess.STDOUT, check=True)
        verify()
        publish(RUN/'status.json', dict(stage='complete', at_unix=time.time(),
            result_sha256=digest(RUN/'scored/result.json'), source=digest(RUN/'source_seal.json')))


if __name__ == '__main__':
    run()
