"""Recover each native trainer from git objects and verify the checkpoint's exact source manifest."""
import hashlib
import importlib.metadata
import io
import json
from pathlib import Path
import shutil
import subprocess
import tarfile

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONTROLS = [('runtime/role_corridor/role_final.pt', 'b364c74f975118bf26547029b4cd13ab23103979cff90a9b0edc5be861609287'),
            ('runtime/role_corridor_confirmation/inputs/seed_1/role_specialized_seed1/final.pt', 'c689301d0c5b6d8dce004582ca7247c8a0fe0dfc681898a712f9fcc102773f70')]


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def freeze():
    release = HERE/'release'
    release.mkdir(exist_ok=False)
    receipts = []
    for seed, (name, digest) in enumerate(CONTROLS):
        assert sha(ROOT/name) == digest
        ck = torch.load(ROOT/name, map_location='cpu', weights_only=False)
        conditions = ck['conditions']; identity = conditions['training_identity']; args = conditions['arguments']
        assert (ck['model'], ck['controls'], ck['epoch'], ck['model_kind'], ck['selection']) == ('discovery_role_decomposition', {'mode':'role'}, 120, 'ema', 'fixed_final_pass')
        assert (args['seed'], args['batch_size'], args['epochs'], args['hidden_dim'], conditions['training_plays'], conditions['training_target_rows']) == (seed, 64, 120, 256, 12544, 498849)
        assert identity['backend'] == 'cuda' and conditions['gpu_name'] == 'NVIDIA A800-SXM4-80GB'
        assert identity['dependencies'] == {key:importlib.metadata.version(key) for key in identity['dependencies']}
        assert sha(ROOT/'data/cache/leading_reference/data.pkl') == identity['cache_sha256']
        assert conditions['cache_manifest'] == json.loads((ROOT/'data/cache/leading_reference/manifest.json').read_text())
        assert conditions['normalization']['contract_sha256'] == identity['normalization_contract_sha256'] == 'cc08c0d2e8b077ce40793cb8ff8ad2ca22f1ce0c32e56142cb6e6ed7edf90aaf'
        folder = release/f'seed{seed}'; folder.mkdir()
        revision = conditions['git_commit']
        names = subprocess.check_output(['git','ls-tree','-r','--name-only',revision,'src','scripts'],cwd=ROOT,text=True).splitlines()
        names = sorted(set(n for n in names if n.endswith('.py')) | set(identity['source_sha256']))
        archive = subprocess.check_output(['git','archive',revision,'--',*names],cwd=ROOT)
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            tar.extractall(folder,filter='data')
        assert all(sha(folder/key) == value for key,value in identity['source_sha256'].items())
        assert all(sha(folder/key) == value for key,value in conditions['source_sha256'].items())
        (folder/'arguments.json').write_text(json.dumps(args,indent=2)+'\n')
        receipts.append(dict(seed=seed,native=name,sha256=digest,commit=revision,identity=identity,parameter_count=conditions['parameter_count'],
                             normalization=identity['normalization_contract_sha256']))
    def matched(args):
        return {key:v for key,v in args.items() if key not in ('seed','cache')}
    assert matched(receipts[0]['identity']['arguments']) == matched(receipts[1]['identity']['arguments'])
    for name in ('train.py','protocol.md','admission.py'):
        shutil.copyfile(HERE/name,release/name)
    shutil.copyfile(ROOT/'src/nfl_route_history.py',release/'nfl_route_history.py')
    sources = {str(path.relative_to(release)):sha(path) for path in sorted(release.rglob('*')) if path.is_file()}
    (release/'seal.json').write_text(json.dumps(dict(native=receipts,files=sources),indent=2)+'\n')
    for path in sorted(release.rglob('*'),reverse=True): path.chmod(0o555 if path.is_dir() else 0o444)
    release.chmod(0o555)
    print('release',sha(release/'seal.json'),flush=True)


if __name__ == '__main__': freeze()
