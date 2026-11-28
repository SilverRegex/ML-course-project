"""Private inference-only final all-data Kaggle entry, ZIP/extracted compatible."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Lock
from zipfile import ZipFile

MANIFEST_SHA='__MANIFEST_SHA__'
ARCHIVE_SHA='__ARCHIVE_SHA__'
COMP='nfl-big-data-bowl-2026-prediction'


def only(paths):
    values=sorted({p.resolve() for p in paths if p.exists()})
    if len(values)!=1:raise ValueError('Expected exactly one inference resource')
    return values[0]


def main():
    os.environ.setdefault('no_grpc_proxy','localhost,127.0.0.1,::1')
    local=os.environ.get('NFL_MODEL_BUNDLE');inputs=Path('/kaggle/input')
    manifest_path=only([Path(local)/'final_ensemble_manifest.json'] if local else inputs.glob('**/final_ensemble_manifest.json'))
    if hashlib.sha256(manifest_path.read_bytes()).hexdigest()!=MANIFEST_SHA:raise ValueError('Wrong final manifest')
    manifest=json.loads(manifest_path.read_bytes())
    if not manifest['all_weeks_refit'] or manifest['training_rows']!=561607:raise ValueError('Expected complete final fit')
    raw=os.environ.get('NFL_COMPETITION_DATA')
    server=only([Path(raw)/'kaggle_evaluation/nfl_inference_server.py'] if raw else
       [base/'kaggle_evaluation/nfl_inference_server.py' for base in (inputs/'competitions'/COMP,inputs/COMP)])
    competition=server.parents[1];archive=manifest_path.parent/'final-ensemble.zip'
    if archive.exists() and hashlib.sha256(archive.read_bytes()).hexdigest()!=ARCHIVE_SHA:raise ValueError('Changed final archive')
    with TemporaryDirectory(prefix='nfl-final-') as temporary:
        root=Path(temporary)
        if archive.is_file():
            with ZipFile(archive) as zipped:
                if set(zipped.namelist())!=set(manifest['files']):raise ValueError('Unexpected ZIP members')
                contents={name:zipped.read(name) for name in manifest['files']}
        else:
            extracted=only([manifest_path.parent/'final-ensemble'])
            if {p.name for p in extracted.iterdir() if p.is_file()}!=set(manifest['files']):raise ValueError('Unexpected extracted files')
            contents={name:(extracted/name).read_bytes() for name in manifest['files']}
        for name,expected in manifest['files'].items():
            if Path(name).name!=name or hashlib.sha256(contents[name]).hexdigest()!=expected:raise ValueError('Changed serving member '+name)
            (root/name).write_bytes(contents[name])
        sys.path[:0]=[str(root),str(competition)]
        import torch
        import polars as pl
        import numpy as np
        torch.set_num_threads(1);torch.set_num_interop_threads(1)
        from adapter import predict as model_predict
        from kaggle_evaluation.nfl_inference_server import NFLInferenceServer
        lock=Lock()
        def predict(test,test_input):
            with lock:result=model_predict(test,test_input)
            if list(result.columns)!=['x','y'] or len(result)!=len(test) or not np.isfinite(result.to_numpy()).all():raise ValueError('Invalid callback output')
            return result if isinstance(result,pl.DataFrame) else pl.from_pandas(result)
        Path('inference_environment.json').write_text(json.dumps(dict(manifest=MANIFEST_SHA,archive=ARCHIVE_SHA,
            families=manifest['families'],weights=manifest['weights'],seeds=[0,1,2],all_weeks_refit=True,
            versions={name:importlib.metadata.version(name) for name in ('torch','numpy','pandas','polars','pyarrow')}),indent=2)+'\n')
        inference= NFLInferenceServer(predict)
        if os.environ.get('KAGGLE_IS_COMPETITION_RERUN'):inference.serve()
        else:inference.run_local_gateway((str(competition),))


if __name__=='__main__':main()
