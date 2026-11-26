import json
import os
from pathlib import Path
import subprocess
import time

root = Path(__file__).parent
settings = json.loads((root / 'commands.json').read_text())
for arm in settings['commands']:
    free = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True).splitlines()
    if int(free[1]) < 8192:
        raise RuntimeError('GPU1 diagnostic needs at least 8 GiB free; no launch')
    started = time.time()
    with (root / (arm['name'] + '.log')).open('xb') as stream:
        result = subprocess.run(arm['command'], cwd=root.parents[2],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES='1', PYTHONHASHSEED='0', OMP_NUM_THREADS='2',
                     OPENBLAS_NUM_THREADS='1', CUBLAS_WORKSPACE_CONFIG=':4096:8'),
            stdout=stream, stderr=subprocess.STDOUT)
    (root / (arm['name'] + '.exit.json')).write_text(json.dumps({'exit_code': result.returncode, 'elapsed_seconds': time.time()-started}))
    print(arm['name'], result.returncode, flush=True)
