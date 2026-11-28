"""Read isolation before numerical imports for game-excluded raw forecasts.

Call this wrapper in a fresh process:
  python -I -B isolation.py backbone --directory RUN --threads 2
The backbone/head implementations remain ordinary importable functions; this
wrapper restricts Python and native file opens before either implementation is
loaded. Only raw observations, cohort metadata, the particular model/head fit,
its pinned Python sources and runtime libraries remain readable.
"""
import argparse
import ast
import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
KEYS = ['game_id', 'play_id', 'nfl_id', 'frame_id']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def install(allowed):
    """Landlock ABI 1 read-file restriction, inherited by every later thread."""
    require(platform.system() == 'Linux' and platform.machine() == 'x86_64',
            'Read isolation requires x86-64 Linux')
    require(len(list(Path('/proc/self/task').iterdir())) == 1,
            'Read isolation must precede numerical imports and threads')
    libc = ctypes.CDLL(None, use_errno=True)

    def checked(result):
        if result < 0:
            raise OSError(ctypes.get_errno(), os.strerror(ctypes.get_errno()))
        return result

    abi = checked(libc.syscall(444, 0, 0, 1))
    read_file = 1 << 2
    descriptor = checked(libc.syscall(444, ctypes.byref(ctypes.c_uint64(read_file)), 8, 0))

    class PathRule(ctypes.Structure):
        _pack_ = 1
        _fields_ = [('access', ctypes.c_uint64), ('fd', ctypes.c_int32)]

    try:
        for path in sorted(set(Path(p).resolve(strict=True) for p in allowed)):
            fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
            try:
                checked(libc.syscall(445, descriptor, 1, ctypes.byref(PathRule(read_file, fd)), 0))
            finally:
                os.close(fd)
        checked(libc.prctl(38, 1, 0, 0, 0))
        checked(libc.syscall(446, descriptor, 0))
    finally:
        os.close(descriptor)
    return abi


def runtime_paths():
    paths = [Path(sys.executable).resolve(), Path(sys.prefix)/'lib', Path(sys.base_prefix)/'lib']
    paths.extend(Path(p) for p in ('/usr/lib', '/lib', '/usr/share/zoneinfo',
                 '/sys/devices/system/cpu', '/sys/devices/system/node', '/proc/cpuinfo',
                 '/proc/self/maps', '/proc/self/status', '/dev/urandom', '/dev/null',
                 '/etc/ld.so.cache', '/etc/localtime') if Path(p).exists())
    return [path for path in paths if path.exists()]


def head_source_paths():
    """Read the literal source allowlist without importing the numerical module."""
    tree = ast.parse((HERE/'heads.py').read_bytes())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'SOURCE_FILES'
                                                for t in node.targets):
            return [ROOT/name for name in ast.literal_eval(node.value)]
    raise ValueError('Head source list is missing')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('backbone', 'heads'))
    parser.add_argument('--directory', type=Path, required=True, help='Backbone run containing identity.json')
    parser.add_argument('--heads', type=Path, help='Matching fitted heads directory')
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    require(sys.flags.isolated and sys.dont_write_bytecode and os.environ.get('CUDA_VISIBLE_DEVICES') == '',
            'Use CUDA_VISIBLE_DEVICES=\'\' python -I -B isolation.py')
    directory = args.directory.resolve(strict=True)
    identity = read(directory/'identity.json')
    require(identity['held_games'] and 1 <= args.threads <= 32, 'Need held games and valid CPU threads')
    sources = identity['source_sha256']
    for name, digest in sources.items():
        require(sha(ROOT/name) == digest, 'Backbone source differs: ' + name)
    source_paths = [ROOT/name for name in sources]
    allowed = runtime_paths() + source_paths + [directory, Path(__file__).resolve(),
               HERE/'common.py', HERE/'train.py', HERE/'game_folds.json', HERE/'protocol.md',
               ROOT/'data/cache/leading_reference/manifest.json', ROOT/'data/cache/leading_reference/split.json']
    split = read(ROOT/'data/cache/leading_reference/split.json')
    roster = [r for label in ('training', 'validation') for r in split[label]
              if int(r['game_id']) in identity['held_games']]
    if identity['smoke']:
        roster = roster[:4]
    weeks = sorted({int(r['week']) for r in roster})
    inputs = [ROOT/f'data/raw/train/input_2023_w{week:02d}.csv' for week in weeks]
    allowed.extend(inputs)
    forbidden = [ROOT/'data/cache/leading_reference/data.pkl',
                 *(ROOT/f'data/raw/train/output_2023_w{week:02d}.csv' for week in range(1, 19))]
    if args.action == 'heads':
        require(args.heads is not None, 'Heads forecast requires --heads')
        head_directory = args.heads.resolve(strict=True)
        allowed.extend([head_directory, HERE/'heads.py', *head_source_paths()])
        prediction_path = head_directory/'predictions.parquet'
        require(not prediction_path.exists(), 'Refuse an existing head forecast')
    else:
        prediction_path = directory/'predictions.parquet'
        require(not prediction_path.exists(), 'Refuse an existing backbone forecast')
    before = time.monotonic()
    abi = install(allowed)
    for path in forbidden:
        try:
            with path.open('rb') as stream:
                stream.read(1)
        except PermissionError:
            continue
        raise ValueError('Isolation did not deny outcomes/cache: ' + str(path))
    # Every library/native thread is created after the restriction is installed.
    sys.path[:0] = [str(HERE), str(ROOT), str(ROOT/'src'), str(ROOT/'scripts')]
    import torch
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    import train
    if args.action == 'backbone':
        from types import SimpleNamespace
        train.predict(SimpleNamespace(output=directory, threads=args.threads, fold=identity['fold'],
                                      smoke=identity['smoke'], model=identity['model']))
    else:
        import heads
        manifest, held = train.forecast_view(identity)
        predictor = heads.ForecastPredictor(directory/'final.pt', head_directory)
        points = heads.forecast_roster(predictor, held, raw_sha256=manifest, reflection=True,
                    progress=lambda event: print(json.dumps(event), flush=True))
        expected = read(HERE/'game_folds.json')['folds'][identity['fold']-1]
        if not identity['smoke']:
            require(len(points) == expected['held_rows'] and train.key_hash(points) == expected['held_keys_sha256'],
                    'Head raw forecast keys differ from assigned held games')
        points.to_parquet(prediction_path, index=False)
        train.put(head_directory/'seal.json', dict(fold=identity['fold'], smoke=identity['smoke'],
            rows=len(points), keys_sha256=train.key_hash(points), points_sha256=sha(prediction_path),
            role_sha256=sha(directory/'final.pt'), head_fit_sha256=sha(head_directory/'fit.json')))
    record = dict(schema='preimport-raw-read-isolation-v1', action=args.action, landlock_abi=abi,
                  installed_before_numerical_imports=True, wrapper_sha256=sha(Path(__file__)),
                  backbone_identity_sha256=sha(directory/'identity.json'), threads=args.threads,
                  allowed=[str(Path(p).resolve()) for p in allowed],
                  denied=[str(p.relative_to(ROOT)) for p in forbidden],
                  observations_sha256={str(p.relative_to(ROOT)): sha(p) for p in inputs},
                  points_sha256=sha(prediction_path), seconds=time.monotonic()-before)
    from common import put
    put(prediction_path.parent/'isolation.json', record)
    print(json.dumps(dict(isolated=True, action=args.action, rows=read(prediction_path.parent/'seal.json')['rows'],
                          points_sha256=record['points_sha256'])), flush=True)


if __name__ == '__main__':
    main()
