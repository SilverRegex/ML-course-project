"""Immutable interfaces for the local energy confirmation consumer."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT/'runtime/role_energy_confirmation'
UP = ROOT/'runtime/role_corridor_confirmation'
ENERGY = ROOT/'research/role_corridor_energy'
PROTO = 'd11db72ac90d236533f9fea7399bbf01d51150198dafd86d57405355c724262c'
PILOT = '2a4b35ff038abde23633c7f9c8201d28b6bd7e1d831e1547b29d60d24d922d48'
SOURCES = {
    'research/role_energy_confirmation/protocol.md': PROTO,
    'research/role_corridor_energy/result.json': PILOT,
    'research/role_corridor_energy/verification.json': 'b82ab25f64f09e55e5f7001398b1d6075d295786fe87042908c74184acd287a1',
    'research/role_corridor_energy/fit.py':'61d04ad96b60f63eeb4918777a4c445f72c51f5670185cabc4444551536c34ca',
    'research/role_corridor_energy/forecast.py':'1d5faee55f905a3d765ef597da34927e9a613ac0e17d05c089fce6c90c5c4c9b',
    'research/role_corridor_energy/release_data.py':'ab759d1aed4ee4533a2af983032c34e7fb84346fc043fa65e79152a8945ff8d1',
    'research/role_corridor_energy/score_transfer.py':'8379324e83ba4f854fe95dca06a2fcea81e8bb436caa4002549d746fac2721e0',
    'research/role_corridor_energy/verify.py':'d0baba0a25de0528a4971953691dd7cc3547b0dd0f5cd70a070c82c580f7d7fb',
    'research/role_corridor_confirmation/identity.py':'fab2cbf981a66e8889a8a0f48eb704a09de0b9483e41865fc6dd7c68c2e22e7b',
    'research/joint_energy_decoder/scene.py':'b63bd965f8decb47d51ca36cf11a30b32dfccbf05152d00964c9dac8b2b83626',
    'research/episodic_release_adapter/predict.py':'b7b0a5c7d6509f59ee640a353a7dcfaae6890c15f2ee0727ebac2b3e040840d5',
    'research/role_priority/diagnostics_routing.py':'cb7c671ce874d952082b7d6ff9f43e77ff526dc310bf656371d9b8144aeb53d8',
    'scripts/analyze_leading.py':'a29b8b3486cfec61b9607869a66b9f4527f9176790bb1806a020b5fc5fbe8b9a',
    'src/nfl_primary_path_scores.py':'6f6ab46094c9b805d71ac1cc51234bd336224ccca5abd46bc909f485ac92cea4',
    'src/nfl_champion_context.py':'ceea2a1e3033420c96378705d69c7547ada88256babb3c89c282eda105060b23',
    'src/nfl_champion.py':'62c5fee68b6abd4b61edf9d11a232b988e3d05f70508707998fa1ad02104aab7',
    'src/nfl_exploration_common.py':'26a7758d958b520090d866d926eb7b62b1ef192f008714ea563e997f1e9af950',
}

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def read(path):
    return json.loads(path.read_bytes())

def require(test,message):
    if not test:
        raise ValueError(message)

def write(path,obj,once=False):
    with NamedTemporaryFile(dir=path.parent,delete=False) as f:
        f.write(json.dumps(obj,indent=2,allow_nan=False).encode()+b'\n'); f.flush(); os.fsync(f.fileno())
    temp=Path(f.name)
    try:
        if once: os.link(temp,path)
        else: temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)

def verify_code():
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and len(os.sched_getaffinity(0))<=4,'CPU affinity or CUDA visibility changed')
    require(all(sha(ROOT/k)==v for k,v in SOURCES.items()),'Pinned study source changed')
    require(all(sha(ROOT/k)==v for k,v in read(ENERGY/'result.json')['training']['code_sha256'].items()),'Pinned inference source changed')

def binding(seed):
    import sys
    sys.path.insert(0,str(ROOT/'research/role_corridor_confirmation'))
    import identity
    folder=UP/f'seed_{seed}'; inputs=UP/'inputs'/f'seed_{seed}'; result=folder/'result.json'
    if not result.exists(): return None
    if seed:
        state=read(UP/'watch_status.json')['seeds'].get(str(seed),{})
        if state.get('state')!='complete':return None
        require(state['result_sha256']==sha(result),'Corridor watcher/result hash mismatch')
    else:
        require(sha(result)=='91f8ea0dc5ae1ecf20ea584f08f0240ee3a804fc98fdb57287d6edafc56fa8da','Fixture identity differs')
    r=read(result); arc=folder/'forecasts.parquet'; head=folder/'role_specialized/moving.pt'
    require((r['seed'],r['raw_keys'],r['games'],r['callback_sha256'])==(seed,62758,32,'511744dfa26fc07021adb3ec44a8d7093a3ec0d989cf2b70d82a31a447d0b11c'),'Unexpected corridor recipe')
    expected=identity.artifacts(seed,inputs)['role_specialized']; ck=expected['checkpoint']; ch=sha(ck); hh=sha(head)
    require(r['inputs']['role_specialized']['checkpoint_sha256']==expected['checkpoint_sha256']==ch and
            hh==r['artifact_hashes']['role_specialized/moving.pt']==r['fit']['role_specialized']['moving']['state_sha256'] and
            sha(arc)==r['artifact_hashes']['forecasts.parquet'],'Input model, moving head or native table differs')
    require(not seed or r['producer_ready_sha256']==sha(inputs/'ready.json')==state['ready_sha256'],'Seed ready receipt changed')
    return dict(seed=seed,role=str(ck),role_sha256=ch,moving=str(head),moving_sha256=hh,
                archive=str(arc),archive_sha256=sha(arc),native_rmse=r['full_scores']['moving']['all'],
                corridor_result_sha256=sha(result),producer_ready_sha256=r['producer_ready_sha256'],
                protocol_sha256=PROTO,pilot_sha256=PILOT)
