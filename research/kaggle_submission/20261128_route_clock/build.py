"""Stage the exact accepted inference ZIP without retraining or fitted ensemble weights."""
import hashlib
import json
import os
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUN = ROOT/'runtime/kaggle/route_clock0468095'
DATA = RUN/'dataset'
NB = RUN/'notebook'
COMP = 'nfl-big-data-bowl-2026-prediction'
DATASET = 'gladiabotz/nfl-route-clock-0468095'
KERNEL = 'gladiabotz/nfl-route-clock-0468095-inference'
ARCHIVE_SHA = 'de2ac682013c1e45fad3c8b4fdd04a5937804e3e07b1bec05485a9c1a95aea8a'


def sha(content):
    return hashlib.sha256(content).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value,indent=2,sort_keys=True)+'\n')


def build():
    decision = json.loads((HERE/'tta_result.json').read_bytes())
    if decision['selected'] != 'native':
        raise ValueError('This release serves only the preaccepted native predictor')
    archive = ROOT/'runtime/route_clock_delivery/route-clock.zip'
    if sha(archive.read_bytes()) != ARCHIVE_SHA:
        raise ValueError('Wrong accepted archive')
    acceptance = json.loads((ROOT/'runtime/route_clock_delivery/validated/receipt.json').read_bytes())
    if not acceptance['accepted']:
        raise ValueError('No accepted original inference replay')
    DATA.mkdir(parents=True,exist_ok=False)
    NB.mkdir(parents=True,exist_ok=False)
    with ZipFile(archive) as zipped:
        members = {name:sha(zipped.read(name)) for name in zipped.namelist()}
    os.link(archive, DATA/'route-clock.zip')
    manifest = dict(files=members, archive_sha256=ARCHIVE_SHA, model_weights=[.25,.25,.5],
        development_rmse=.4680945762116238, training_weeks=list(range(1,17)), validation_weeks=[17,18],
        backbone_seeds=dict(gaussian=[0,1],role=[0]), fixed_final_pass=120,
        all_weeks_refit=False, test_time_augmentation=False,
        selection='Fixed accepted three-backbone mean; no development-fitted regression coefficients',
        sample_bias='Development games repeatedly examined; private leaderboard is external evaluation',
        protocol_sha256=sha((HERE/'protocol.md').read_bytes()),
        tta_result_sha256=sha((HERE/'tta_result.json').read_bytes()),
        credit='Champion backbone: ohkawa3 / chack3, NFL2026 1st Place Train v13')
    save(DATA/'route_clock_manifest.json',manifest)
    manifest_sha = sha((DATA/'route_clock_manifest.json').read_bytes())
    code=(HERE/'inference.py').read_text().replace('__PINNED_MANIFEST_SHA__',manifest_sha)
    (NB/'inference.py').write_text(code)
    save(DATA/'dataset-metadata.json',dict(id=DATASET,title='NFL Route Clock 0468095',licenses=[dict(name='other')]))
    save(NB/'kernel-metadata.json',dict(id=KERNEL,title='NFL Route Clock 0468095 Inference',code_file='inference.py',
        language='python',kernel_type='script',is_private=True,enable_gpu=False,enable_internet=False,
        dataset_sources=[DATASET+'/1'],competition_sources=[COMP],kernel_sources=[]))
    save(HERE/'package.json',dict(manifest=manifest,manifest_sha256=manifest_sha,
        code_sha256=sha(code.encode()),archive_sha256=ARCHIVE_SHA,archive_bytes=archive.stat().st_size))


if __name__ == '__main__':
    build()
