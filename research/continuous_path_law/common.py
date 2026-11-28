import hashlib
import json
import os
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / 'runtime/continuous_path_law'
UP = ROOT / 'runtime/role_energy_confirmation'
GAUSSIAN = ROOT / 'runtime/objective_transport/forecasts.parquet'
FREEZE = HERE / 'freeze.json'
ARMS = ('mean_only', 'continuous')
sys.path[:0] = [str(ROOT / 'research/role_corridor_energy'), str(ROOT), str(ROOT / 'src'), str(ROOT / 'scripts')]
import release_data as release

check, sha, dump = release.require, release.sha, release.write_json


def read(path):
    return json.loads(path.read_bytes())


def content(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def freeze():
    sources = [HERE / name for name in ('protocol.md', 'model.py', 'common.py', 'fit.py', 'test_law.py')]
    sources.extend([release.SPLIT, release.MANIFEST, ROOT/'research/joint_energy_decoder/scene.py',
                    ROOT/'src/nfl_primary_path_scores.py', ROOT/'src/nfl_champion.py', ROOT/'src/nfl_champion_context.py'])
    check(sha(GAUSSIAN) == 'a295a3b87514472cefb42855a58a21281d817b34a15865930f0cc1bf23731f60', 'Gaussian identity')
    members = {}
    for seed in range(3):
        prior = UP / f'seed_{seed}'
        binding = read(prior / 'inputs.json')
        control = read(prior / 'fit/fit.json')
        seal = read(prior / 'release/sealed.json')
        check(control['role_sha256'] == binding['role_sha256'] and control['corridor_sha256'] == binding['moving_sha256'], 'Seed binding')
        check(sha(Path(binding['role'])) == binding['role_sha256'] and sha(Path(binding['moving'])) == binding['moving_sha256'], 'Missing parent')
        check(seal['fit_sha256'] == sha(prior/'fit/fit.json'), 'Four-path fit/seal mismatch')
        for name, reference in control['code_sha256'].items():
            check(sha(ROOT/name) == reference, 'Four-path source: ' + name)
            sources.append(ROOT/name)
        for name, digest in seal['hashes'].items():
            check(sha(prior/'release'/name) == digest, 'Four-path release: ' + name)
        for arm in release.ARMS:
            info = control['fits'][arm]
            check(info['updates'] == 1568 and sha(prior/'fit'/f'{arm}.pt') == info['checkpoint_sha256'], 'Four-path checkpoint')
        members[str(seed)] = {name: sha(prior/name) for name in ('inputs.json','fit/fit.json','release/sealed.json','evaluation/energy_games.csv')}
    dump(FREEZE, dict(created_utc=datetime.now(timezone.utc).isoformat(), members=members, gaussian=sha(GAUSSIAN),
                      sources={str(path.relative_to(ROOT)):sha(path) for path in sorted(set(sources))}))


def configure(seed):
    import torch
    check(os.environ.get('CUDA_VISIBLE_DEVICES') == '6', 'Unexpected device assignment')
    frozen = read(FREEZE)
    for name, digest in frozen['sources'].items():
        check(sha(ROOT/name) == digest, 'Frozen source: ' + name)
    prior = UP/f'seed_{seed}'
    for name, digest in frozen['members'][str(seed)].items():
        check(sha(prior/name) == digest, 'Frozen reference: ' + name)
    binding = read(prior/'inputs.json')
    release.serving.ROLE_SHA, release.serving.HEAD_SHA = binding['role_sha256'], binding['moving_sha256']
    release.serving.RoleCorridorPredictor = partial(release.serving.RoleCorridorPredictor, role_path=Path(binding['role']), readout_path=Path(binding['moving']))
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    return prior, OUT/f'seed_{seed}'


if __name__ == '__main__':
    freeze()
