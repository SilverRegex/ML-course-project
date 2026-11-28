"""Package inference-only bytes and the seed-0 development checkpoints without retraining."""
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED

HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[2]; sys.path.insert(0,str(ROOT))
from research.energy_delivery.build import CODE
RUN=ROOT/'runtime/kaggle/persistent0470318'; DATA=RUN/'dataset'; NB=RUN/'notebook'
DATASET='gladiabotz/nfl-persistent-motion-0470318'; KERNEL='gladiabotz/nfl-persistent-motion-0470318-inference'; COMP='nfl-big-data-bowl-2026-prediction'
def sha(b): return hashlib.sha256(b).hexdigest()
def save(p,v): p.write_text(json.dumps(v,sort_keys=True,indent=2)+'\n')

def build():
    DATA.mkdir(exist_ok=True); NB.mkdir(exist_ok=True)
    if any(DATA.iterdir()) or any(NB.iterdir()): raise FileExistsError("Use empty staging directories")
    checked=ROOT/'research/persistent_motion_modes/fixed_final/raw_verification.json'; raw=checked.read_bytes()
    assert sha(raw)=='6004c324ecea5d1f254406e10f46e2b587b276e2e789dc43e8167bf35a0f74a3'; check=json.loads(raw)
    base=ROOT/'runtime/energy_delivery/role-energy.zip'
    if sha(base.read_bytes())!='f98d63b5f2f419eef08f2de3ba08c6afed8bafd463e0358e3e96c38b4dfcb5e7': raise ValueError('Wrong archived inference package')
    with ZipFile(base) as z:
        m=json.loads(z.read('manifest.json'));files={k:z.read(k) for k,h in m['files'].items() if k!='serve.py'}
        if not all(sha(b)==m['files'][k] for k,b in files.items()) or not set(CODE)<=set(files): raise ValueError('Invalid source package')
    extras={'research/objective_transport/gateway.py':'3247b063e7ce365225f5b94c221f243d4aba74a1c096134ad6c93ad73d70f2fd','research/persistent_motion_modes/serve.py':check['shards'][0]['gateway'],'research/persistent_motion_modes/fixed_final/persistent.pt':check['shards'][0]['model'],'runtime/weight_interpolation/champion_gaussian_final.pt':'47b38b40dd9e846b0511098536053cfa253751ab9ae4a45d6b17b679cc30d84c'}
    for k,h in extras.items():
        files[k]=(ROOT/k).read_bytes(); assert sha(files[k])==h,k
    manifest=dict(competition=COMP,files={n:sha(v) for n,v in files.items()},development_rmse=check['scores']['pair_persistent']['rmse'],development_rows=check['keys'],training_weeks=list(range(1,17)),validation_weeks=[17,18],models='Persistent role/corridor/energy and Gaussian; equal physical-coordinate mean, original weights',selection='fixed pass-120 seed-0 backbone EMAs; fixed trained heads',raw_replay_sha256=sha(raw),credit='Champion-based architecture: ohkawa3 / chack3, NFL2026 1st Place Train v13')
    save(DATA/'persistent_manifest.json',manifest)
    with ZipFile(DATA/'forecast.zip','x') as z:
        for name,b in sorted(files.items()):
            info=ZipInfo(name,(1980,1,1,0,0,0));info.external_attr=0o100644<<16
            z.writestr(info,b,compress_type=ZIP_DEFLATED,compresslevel=4)
    (NB/'inference.py').write_text((HERE/'inference.py').read_text().replace('__PINNED_MANIFEST_SHA__',sha((DATA/'persistent_manifest.json').read_bytes())))
    save(DATA/'dataset-metadata.json',dict(id=DATASET,title='NFL Persistent Motion 0470318',licenses=[dict(name='other')]))
    save(NB/'kernel-metadata.json',dict(id=KERNEL,title='NFL Persistent Motion 0470318 Inference',code_file='inference.py',language='python',kernel_type='script',is_private=True,enable_gpu=False,enable_internet=False,dataset_sources=[DATASET+'/1'],competition_sources=[COMP],kernel_sources=[]))
    save(HERE/'package.json',dict(manifest=manifest,manifest_sha256=sha((DATA/'persistent_manifest.json').read_bytes()),code_sha256=sha((NB/'inference.py').read_bytes()),archive_sha256=sha((DATA/'forecast.zip').read_bytes()),archive_bytes=(DATA/'forecast.zip').stat().st_size))
if __name__=='__main__':build()
