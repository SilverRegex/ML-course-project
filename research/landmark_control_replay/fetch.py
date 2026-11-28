"""Fetch one accepted seed-1 checkpoint and verify seed-0 tensor identity without transfer."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
START = ROOT/'research/landmark_dropout/verified_start.json'
FINAL = ROOT/'runtime/landmark_dropout/monitor/final'
ACCEPT = '70e16029ef807089e956e4cd8f8545f49e680caaf2357e92f27e509e67cada12'
SEED0 = 'ac1c1f56d193d68c306802651b3dc22a1d8787ca5c16007b808c551648bef57a'
SEED1 = 'a0bed3655d39607daf513aee1a4a1503e69a1c132592f66c343be809bbbcc850'
NATIVE = '47b38b40dd9e846b0511098536053cfa253751ab9ae4a45d6b17b679cc30d84c'
CHECKPOINT = HERE/'seed1.pt'
GAUSSIAN = ROOT/'runtime/weight_interpolation/champion_gaussian_final.pt'
COMMIT = 'ae79a5540dbbd76980c88cb85852282aaf52bb85'
STATE = '''import hashlib,json,sys,torch
path, expected = sys.argv[1:]
with open(path,'rb') as stream:
    if hashlib.file_digest(stream,'sha256').hexdigest() != expected: raise ValueError('Wrong checkpoint')
    stream.seek(0); obj=torch.load(stream,map_location='cpu',weights_only=False)
rows=[]
for name,value in sorted(obj['state_dict'].items()):
    tensor=value.detach().cpu().contiguous()
    rows.append([name,str(tensor.dtype),list(tensor.shape),hashlib.sha256(tensor.numpy().tobytes()).hexdigest()])
print(json.dumps(dict(tensors=len(rows),state_sha256=hashlib.sha256(json.dumps(rows,separators=(',',':')).encode()).hexdigest(),normalization=obj['conditions']['normalization']['contract_sha256'])))
'''


def sha(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    with path.open('x') as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write('\n')


def text(command, **kwargs):
    return subprocess.check_output(command, text=True, **kwargs).strip()


def fetch():
    check(not CHECKPOINT.exists() and not (HERE/'fetch.json').exists(), 'Refusing to overwrite retained evidence')
    start = read(START)['start']
    check(sha(START) == 'ed40569f8237acbe809de7a23a8827321c0edf5763d9e4b72089b6b2423b21de' and
          start['commit'] == COMMIT and read(FINAL.parent/'status.json')['stage'] == 'complete' and
          sha(FINAL/'full_acceptance.json') == read(FINAL/'hashes.json')['full_acceptance.json'] == ACCEPT, 'Wrong campaign')
    ops = Path(start['ops'])
    remote = [ops/f'replay/full/landmark_continuous_seed{seed}/final.pt' for seed in (0, 1)]
    acceptance = read(FINAL/'full_acceptance.json')
    for seed, checksum in enumerate((SEED0, SEED1)):
        identity = acceptance[f'landmark_continuous_seed{seed}']['evaluation']
        check((identity['training_commit'], identity['seed'], identity['model'], identity['controls'], identity['epoch'],
               identity['model_kind'], identity['selection'], identity['checkpoint_sha256'], identity['preflight']) ==
              (COMMIT, seed, 'discovery_landmark_dropout', {'landmarks':'continuous'}, 120, 'ema', 'fixed_final_pass', checksum, False),
              'Unverified model selection')
    ssh = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', 't_a800']
    host = text(ssh+['hostname'])
    check(host == start['host'], 'Wrong host')
    values = [line.split()[0] for line in text(ssh+['sha256sum', str(ops/'full_acceptance.json'), *map(str, remote)]).splitlines()]
    check(values == [ACCEPT, SEED0, SEED1], 'Remote bytes do not match accepted campaign')
    temp = HERE/'download.partial'
    check(not temp.exists(), 'Incomplete download already exists')
    subprocess.run(['scp','-q','-o','BatchMode=yes',f't_a800:{remote[1]}',str(temp)], check=True)
    check(sha(temp) == SEED1, 'Downloaded bytes differ')
    temp.rename(CHECKPOINT)
    print('Only seed 1 downloaded:', CHECKPOINT.stat().st_size, 'bytes;', SEED1, flush=True)
    common_env = ['env','PYTHONDONTWRITEBYTECODE=1','OPENBLAS_NUM_THREADS=1','OMP_NUM_THREADS=1','CUDA_VISIBLE_DEVICES=']
    proof = json.loads(text(ssh+common_env+[str(ops.parents[2]/'.venv-neural/bin/python'), '-B', '-', str(remote[0]), SEED0], input=STATE))
    native = json.loads(text(common_env+[sys.executable, '-B','-',str(GAUSSIAN),NATIVE], input=STATE))
    check(proof == native, 'Remote and native seed 0 tensors/normalization differ; stop before scoring')
    write(HERE/'fetch.json', dict(host=host, release_commit=COMMIT, upstream_start=sha(START), acceptance=ACCEPT,
          remote_paths=list(map(str, remote)), remote_checkpoint_sha256=[SEED0,SEED1], fetched='seed1',
          downloaded_bytes=CHECKPOINT.stat().st_size, local_seed1=sha(CHECKPOINT), local_seed0=sha(GAUSSIAN),
          seed0_remote_state=proof, seed0_local_state=native, fetch_code=sha(Path(__file__))))
    print('Seed 0 exact parameter and buffer identity:', proof, flush=True)


if __name__ == '__main__':
    fetch()
