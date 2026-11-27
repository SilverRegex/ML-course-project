"""Check immutable upstream receipts and publish new local evidence exclusively."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RUN = ROOT / 'runtime/role_energy_serving'
TRANSFER = ROOT / 'runtime/role_corridor_energy'
RAW = ROOT / 'data/raw'
PINS = {
    'research/role_corridor_energy/verification.json': 'b82ab25f64f09e55e5f7001398b1d6075d295786fe87042908c74184acd287a1',
    'runtime/role_corridor_energy/verification.json': 'b82ab25f64f09e55e5f7001398b1d6075d295786fe87042908c74184acd287a1',
    'research/role_corridor_energy/result.json': '2a4b35ff038abde23633c7f9c8201d28b6bd7e1d831e1547b29d60d24d922d48',
    'runtime/role_corridor_energy/evaluation/result.json': '2a4b35ff038abde23633c7f9c8201d28b6bd7e1d831e1547b29d60d24d922d48',
    'runtime/role_corridor_energy/release/sealed.json': '31d9a0f2e43989265f419a973ebc95994990ec257a06deb89782785b570a25ba',
    'runtime/role_corridor_energy/fit/fit.json': '30cd08e64f34f06dda49e0bc2ec57dac5baf549ab7cd2fb61bac782d2f8c0387',
    'research/role_corridor_serving/manifest.json': '466fc33c9eda07d7489a6f863f28504cf520ca7c642fcde9a1568391ae871996',
}


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def require_hash(path, expected):
    if sha(path) != expected:
        raise ValueError(f'Changed pinned source: {path}')


def write_json(path, data):
    with path.open('x') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')


def save_frame(path, frame):
    with path.open('xb') as stream:
        frame.to_parquet(stream, index=False)


def environment():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or len(os.sched_getaffinity(0)) > 5:
        raise ValueError('Run on CPU with affinity limited to five cores')


def upstream():
    for name, expected in PINS.items():
        require_hash(ROOT/name, expected)
    verification = json.loads((TRANSFER/'verification.json').read_bytes())
    seal = json.loads((TRANSFER/'release/sealed.json').read_bytes())
    fit = json.loads((TRANSFER/'fit/fit.json').read_bytes())
    parent = json.loads((ROOT/'research/role_corridor_serving/manifest.json').read_bytes())
    if verification['raw_keys'] != 62758 or verification['forecasts_sha256'] != seal['hashes']['means.parquet'] or seal['fit_sha256'] != PINS['runtime/role_corridor_energy/fit/fit.json']:
        raise ValueError('Transfer verification, fit and sealed predictions disagree')
    sources = {**parent['serving_source_sha256'], **fit['code_sha256'],
               'research/role_corridor_energy/forecast.py': seal['script_sha256'],
               'research/joint_energy_decoder/scene.py': fit['head_source_sha256'],
               'src/nfl_primary_path_scores.py': '6f6ab46094c9b805d71ac1cc51234bd336224ccca5abd46bc909f485ac92cea4'}
    weights = {k:v['sha256'] for k,v in parent['weights'].items()}
    weights['runtime/role_corridor_energy/fit/player_energy.pt'] = fit['fits']['player_energy']['checkpoint_sha256']
    for name, expected in {**sources, **weights}.items():
        require_hash(ROOT/name, expected)
    return seal, sources, weights
