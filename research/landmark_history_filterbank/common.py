import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1]
PROJECT = Path(os.environ.get('FILTERBANK_PROJECT', SOURCE)).resolve()
HOME = PROJECT/'research/landmark_history_filterbank'
RUN = HOME/'run'
CACHE = PROJECT/'data/cache/leading_reference'
NORM = SOURCE/'research/discovery_20261127_normalization.json'
CACHE_SHA = '755699f90f1b62e38429cbd6e354b739fcdd47ce311af89062318cfce372b5dd'
NORM_SHA = 'cc08c0d2e8b077ce40793cb8ff8ad2ca22f1ce0c32e56142cb6e6ed7edf90aaf'
REFERENCE = PROJECT/'runtime/route_progress_clock/monitor/final/comparison/forecasts.parquet'
ROLE = PROJECT/'research/role_corridor_energy/means.parquet'
sys.path[:0] = [str(SOURCE),str(SOURCE/'src'),str(SOURCE/'scripts')]


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value,indent=2,allow_nan=False)+'\n')


def check(condition,message):
    if not condition:
        raise ValueError(message)


def check_freeze():
    freeze = read(HOME/'freeze.json')
    check(all(sha(SOURCE/name)==digest for name,digest in freeze['files'].items()),'Frozen source drift')
    return sha(HOME/'freeze.json')
