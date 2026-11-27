"""Replay a clean payload with only competition gateway code and its two public input files."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from zipfile import ZipFile

import pandas as pd
from build import build, ROOT, RECEIPT, RECEIPT_SHA


def digest(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def verify(package,work):
    work.mkdir(parents=True,exist_ok=False)
    rec=json.loads(RECEIPT.read_bytes()); archive_sha=digest(package)
    rebuilt=io.BytesIO();build(rebuilt)
    if hashlib.sha256(rebuilt.getbuffer()).hexdigest()!=archive_sha: raise ValueError('Second build differs')
    raw=ROOT/'data/raw'; start=time.monotonic()
    with TemporaryDirectory(dir=work) as tmp:
        temp=Path(tmp).resolve();payload=temp/'snapshot';official=temp/'fixture';run=temp/'run';run.mkdir();official.mkdir()
        with ZipFile(package) as z:
            for f in z.namelist():
                if Path(f).is_absolute() or '..' in Path(f).parts:raise ValueError('Invalid archive path')
            z.extractall(payload);members=len(z.infolist())
        shutil.copytree(raw/'kaggle_evaluation',official/'kaggle_evaluation',ignore=shutil.ignore_patterns('__pycache__','*.pyc','*.1.py'))
        for name in ('test.csv','test_input.csv'):shutil.copyfile(raw/name,official/name)
        for name,sha in rec['public_local_mock']['input_hashes_unchanged'].items():
            if digest(official/name)!=sha:raise ValueError(f'Wrong official fixture: {name}')
        env={k:v for k,v in os.environ.items() if k not in ('PYTHONPATH','PYTHONHOME','KAGGLE_IS_COMPETITION_RERUN') and not k.startswith('KAGGLE_')}
        env.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',POLARS_MAX_THREADS='1',no_grpc_proxy='localhost,127.0.0.1,::1')
        with (work/'gateway.log').open('x') as log:
            subprocess.run([sys.executable,'-I','-B',str(payload/'serve.py'),str(official),'--local'],env=env,cwd=run,check=True,stdout=log,stderr=subprocess.STDOUT,timeout=180)
        actual=run/'submission.parquet'; reference=ROOT/'runtime/role_energy_serving/mock/gateway/submission.parquet'
        if digest(reference)!=rec['public_local_mock']['gateway_artifact_sha256']: raise ValueError('Wrong golden mock')
        a=pd.read_parquet(actual);pd.testing.assert_frame_equal(a,pd.read_parquet(reference),check_exact=True)
        if len(a)!=5837 or list(a)!=['id','x','y'] or a.id.duplicated().any(): raise ValueError('Incomplete mock rows')
        result=dict(package_sha256=archive_sha,package_bytes=package.stat().st_size,members=members,two_builds_byte_equal=True,
                    mock_ids_order_and_coordinates_bitwise_equal=True,rows=len(a),plays=143,mock_sha256=digest(actual),
                    serving_receipt_sha256=RECEIPT_SHA,python_isolated_mode=True,use_training_data=False,
                    interpreter=sys.version.split()[0],torch_threads=1,wall_seconds=time.monotonic()-start)
        (work/'receipt.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('package',type=Path);p.add_argument('work',type=Path);a=p.parse_args();verify(a.package,a.work)
