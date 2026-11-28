"""CPU-only Kaggle entry for the fixed weights that replayed at 0.47031803836 yards."""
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
COMP = 'nfl-big-data-bowl-2026-prediction'
HEAD = 'research/persistent_motion_modes/fixed_final/persistent.pt'


def only(paths):
    found = sorted({p.resolve() for p in paths if p.exists()})
    if len(found) != 1:
        raise ValueError(f'Expected a single mounted resource, got {len(found)}')
    return found[0]


def main():
    os.environ.setdefault('no_grpc_proxy', 'localhost,127.0.0.1,::1')
    inp = Path('/kaggle/input')
    local = os.environ.get('NFL_MODEL_BUNDLE')
    manifest = only([Path(local)/'persistent_manifest.json'] if local else inp.glob('**/persistent_manifest.json'))
    data = manifest.read_bytes()
    if hashlib.sha256(data).hexdigest() != MANIFEST_SHA:
        raise ValueError('Wrong model bundle')
    files = json.loads(data)['files']; bundle = manifest.parent
    raw = os.environ.get('NFL_COMPETITION_DATA')
    competition = only([Path(raw)/'kaggle_evaluation/nfl_inference_server.py'] if raw else [base/'kaggle_evaluation/nfl_inference_server.py' for base in (inp/'competitions'/COMP,inp/COMP)]).parents[1]
    with TemporaryDirectory(prefix='persistent-serving-') as tmp:
        root = Path(tmp)
        archive = bundle/'forecast.zip'
        if archive.is_file():
            with ZipFile(archive) as zipped:
                if sorted(zipped.namelist()) != sorted(files):
                    raise ValueError('Wrong archive members')
                for name in files:
                    dest = root/name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(zipped.read(name))
        else:
            root = only([d for d in (bundle/'forecast',bundle) if (d/HEAD).is_file()])
        for name, expected in files.items():
            if hashlib.sha256((root/name).read_bytes()).hexdigest() != expected:
                raise ValueError('Unexpected inference bytes: '+name)
        sys.path[:0] = [str(root), str(root/'src'), str(competition)]
        import torch
        import numpy as np
        import polars as pl
        from research.persistent_motion_modes.serve import PlayForecaster
        from kaggle_evaluation.nfl_inference_server import NFLInferenceServer
        torch.set_num_threads(1); torch.set_num_interop_threads(1)
        model = PlayForecaster(root/HEAD, files[HEAD]); lock = Lock()
        def predict(test, test_input):
            with lock:
                frame = model.predict(test, test_input)
            if list(frame) != ['x','y'] or len(frame) != len(test) or not np.isfinite(frame.to_numpy()).all():
                raise ValueError('Invalid release forecast')
            return pl.from_pandas(frame)
        versions = {s:importlib.metadata.version(s) for s in ('torch','numpy','pandas','polars','pyarrow')}
        Path('inference_environment.json').write_text(json.dumps(dict(device='cpu',manifest=MANIFEST_SHA,versions=versions),indent=2)+'\n')
        server = NFLInferenceServer(predict)
        if os.environ.get('KAGGLE_IS_COMPETITION_RERUN'):
            server.serve()
        else:
            server.run_local_gateway((str(competition),))


if __name__ == '__main__':
    main()
