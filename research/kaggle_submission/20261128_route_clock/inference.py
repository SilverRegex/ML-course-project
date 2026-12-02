"""Fixed three-backbone route-clock ensemble, inference-only Kaggle entry."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Lock
from zipfile import ZipFile

MANIFEST_SHA = '__PINNED_MANIFEST_SHA__'
ARCHIVE_SHA = 'de2ac682013c1e45fad3c8b4fdd04a5937804e3e07b1bec05485a9c1a95aea8a'
COMP = 'nfl-big-data-bowl-2026-prediction'


def only(paths):
    found = sorted({path.resolve() for path in paths if path.exists()})
    if len(found) != 1:
        raise ValueError('Expected exactly one mounted inference resource')
    return found[0]


def main():
    os.environ.setdefault('no_grpc_proxy', 'localhost,127.0.0.1,::1')
    inputs = Path('/kaggle/input')
    local = os.environ.get('NFL_MODEL_BUNDLE')
    manifests = [Path(local)/'route_clock_manifest.json'] if local else inputs.glob('**/route_clock_manifest.json')
    path = only(manifests)
    if hashlib.sha256(path.read_bytes()).hexdigest() != MANIFEST_SHA:
        raise ValueError('Wrong version of inference manifest')
    manifest = json.loads(path.read_bytes())
    raw = os.environ.get('NFL_COMPETITION_DATA')
    files = [Path(raw)/'kaggle_evaluation/nfl_inference_server.py'] if raw else [
        base/'kaggle_evaluation/nfl_inference_server.py' for base in (inputs/'competitions'/COMP,inputs/COMP)]
    competition = only(files).parents[1]
    archive = path.parent/'route-clock.zip'
    if archive.is_file() and hashlib.sha256(archive.read_bytes()).hexdigest() != ARCHIVE_SHA:
        raise ValueError('Changed accepted inference archive')
    with TemporaryDirectory(prefix='route-clock-inference-') as temporary:
        root = Path(temporary)
        if archive.is_file():
            with ZipFile(archive) as zipped:
                if set(zipped.namelist()) != set(manifest['files']):
                    raise ValueError('Unexpected inference archive members')
                contents = {name:zipped.read(name) for name in manifest['files']}
        else:
            extracted = only([path.parent/'route-clock'])
            if {item.name for item in extracted.iterdir() if item.is_file()} != set(manifest['files']):
                raise ValueError('Unexpected automatically extracted inference files')
            contents = {name:(extracted/name).read_bytes() for name in manifest['files']}
        for name, expected in manifest['files'].items():
            if Path(name).name != name or hashlib.sha256(contents[name]).hexdigest() != expected:
                raise ValueError('Changed inference file: '+name)
            (root/name).write_bytes(contents[name])
        sys.path[:0] = [str(root), str(competition)]
        import numpy as np
        import polars as pl
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        from adapter import predict as model_predict
        from kaggle_evaluation.nfl_inference_server import NFLInferenceServer
        lock = Lock()
        def predict(test, test_input):
            with lock:
                prediction = model_predict(test, test_input)
            if list(prediction.columns) != ['x','y'] or len(prediction)!=len(test) or not np.isfinite(prediction.to_numpy()).all():
                raise ValueError('Invalid finite ordered coordinate forecast')
            return prediction if isinstance(prediction,pl.DataFrame) else pl.from_pandas(prediction)
        Path('inference_environment.json').write_text(json.dumps(dict(device='cpu',manifest=MANIFEST_SHA,
            archive=ARCHIVE_SHA,model_weights=[.25,.25,.5],versions={name:importlib.metadata.version(name)
            for name in ('torch','numpy','pandas','polars','pyarrow')}),indent=2)+'\n')
        server = NFLInferenceServer(predict)
        if os.environ.get('KAGGLE_IS_COMPETITION_RERUN'):
            server.serve()
        else:
            server.run_local_gateway((str(competition),))


if __name__ == '__main__':
    main()
