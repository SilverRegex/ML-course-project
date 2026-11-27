"""Build a deterministic archive containing only inference code, trained weights and a manifest."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RECEIPT = ROOT/'research/role_energy_serving/receipt.json'
RECEIPT_SHA = '1c96dbf18974bc47718591190770c39149494c5ac8c8a475858e5002d753a64c'
CODE = ('research/role_energy_serving/gateway.py', 'research/role_energy_serving/predictor.py',
        'research/role_corridor_energy/release_data.py', 'research/joint_energy_decoder/scene.py',
        'research/role_corridor_serving/predictor.py','research/flight_corridor/features.py',
        'src/nfl_champion.py','src/nfl_role_decomposition.py','src/nfl_champion_context.py',
        'src/nfl_exploration_common.py','src/nfl_primary_path_scores.py','src/nfl_leading_objectives.py',
        'src/nfl_losses.py','src/nfl_robust_losses.py')


def contents():
    raw = RECEIPT.read_bytes()
    if sha256(raw).hexdigest() != RECEIPT_SHA: raise ValueError('Unexpected serving receipt')
    rec = json.loads(raw)
    source_hash = rec['upstream_source_sha256'] | rec['local_source_and_diagnostic_sha256']
    expected = {k:source_hash[k] for k in CODE} | {k:v['sha256'] for k,v in rec['weights'].items()}
    files = {}
    for name,h in expected.items():
        src = ROOT/name if name!='runtime/role_corridor_energy/fit/player_energy.pt' else ROOT/'research/role_corridor_energy/player_energy.pt'
        files[name] = src.read_bytes()
        if sha256(files[name]).hexdigest()!=h: raise ValueError(f'Wrong source bytes: {name}')
    files['serve.py'] = (HERE/'serve.py').read_bytes()
    manifest = dict(format_version=1, serving_receipt_sha256=RECEIPT_SHA, tested_python=rec['python'],
                    tested_environment=rec['software'], callback=rec['callback'],
                    files={name:sha256(buf).hexdigest() for name,buf in sorted(files.items())})
    files['manifest.json'] = (json.dumps(manifest,indent=2,sort_keys=True)+'\n').encode()
    return files


def build(target):
    files = contents()
    with ZipFile(target,'x' if isinstance(target,Path) else 'w',compression=ZIP_DEFLATED,compresslevel=6) as package:
        for name,buf in sorted(files.items()):
            info=ZipInfo(name,(1980,1,1,0,0,0));info.create_system=3;info.external_attr=0o100644 << 16
            package.writestr(info,buf,compress_type=ZIP_DEFLATED,compresslevel=6)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);args=p.parse_args();build(args.output)
