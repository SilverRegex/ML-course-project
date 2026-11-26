"""Actual CUDA pass-boundary replay against the uninterrupted diagnostic."""
import copy
import json
import os
from pathlib import Path
import subprocess
import time

import pandas as pd
import torch

root = Path(__file__).parent
settings = json.loads((root / 'commands.json').read_text())
env = dict(os.environ, CUDA_VISIBLE_DEVICES='1', PYTHONHASHSEED='0', OMP_NUM_THREADS='2',
           OPENBLAS_NUM_THREADS='1', CUBLAS_WORKSPACE_CONFIG=':4096:8')
while not (root / 'muon_native.exit.json').exists():
    time.sleep(3)
reference = root / 'muon_native'
cmd = settings['commands'][0]['command'].copy()
output = root / 'muon_native_resumed'
cmd[cmd.index('--output') + 1] = str(output)
commands = [cmd + ['--stop-after-pass', '2'], cmd + ['--resume']]
(root / 'replay_commands.json').write_text(json.dumps(commands, indent=2) + '\n')
for index, command in enumerate(commands):
    free = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True).splitlines()
    if int(free[1]) < 8192:
        raise RuntimeError('Insufficient free VRAM for bounded replay')
    with (root / f'replay_{index}.log').open('xb') as log:
        subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
def state(path):
    manifest = json.loads((path / 'training_state/latest.json').read_text())
    import hashlib
    payload_path = path / 'training_state' / manifest['file']
    assert hashlib.sha256(payload_path.read_bytes()).hexdigest() == manifest['sha256']
    return torch.load(payload_path, weights_only=True, map_location='cpu')
def exact(a, b, prefix=''):
    if torch.is_tensor(a):
        torch.testing.assert_close(a, b, rtol=0, atol=0, msg=prefix)
    elif isinstance(a, dict):
        assert a.keys() == b.keys(), prefix
        for key in a:
            exact(a[key], b[key], prefix + '/' + str(key))
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), prefix
        for i, (x, y) in enumerate(zip(a, b)):
            exact(x, y, prefix + '/' + str(i))
    else:
        assert a == b, (prefix, a, b)
a, b = state(reference), state(output)
checked = ['model_state', 'optimizer_state', 'scheduler_state', 'scaler_state', 'ema', 'rng',
           'best_score', 'best_pass', 'completed_pass', 'identity']
for key in checked:
    exact(a[key], b[key], key)
pd.testing.assert_frame_equal(pd.read_parquet(reference / 'validation_predictions.parquet'),
                              pd.read_parquet(output / 'validation_predictions.parquet'), check_exact=True)
report = {'status': 'passed', 'device': 'CUDA GPU1', 'source_release': '3243ec9', 'checked_exact': checked,
          'saved_predictions_exact': True, 'conditions': '16 train/4 validation plays; batch4; seed0; FP32 forward/Newton-Schulz; 4passes vs stop2/resume4; Muon.002/AdamW.0005; EMA.9 from first pass',
          'limits': 'Small fixed data/config/device only; not a general CUDA bitwise guarantee or full-data accuracy result'}
(root / 'replay_acceptance.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report), flush=True)
