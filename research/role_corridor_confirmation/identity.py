"""Immutable identities and paths agreed with the six-run producer."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT/'runtime/role_corridor_confirmation'
COMMIT = '5c817def2f9c008d4110490c97f64fb4fa903bc9'
REMOTE = Path('/AIRvePFS/dair/zcy-data/nfl-trajectory/releases/role-replication-seeds12-5c817de/out/neural/discovery_role_replication')
CACHE = '755699f90f1b62e38429cbd6e354b739fcdd47ce311af89062318cfce372b5dd'
NORM = 'cc08c0d2e8b077ce40793cb8ff8ad2ca22f1ce0c32e56142cb6e6ed7edf90aaf'
SPLIT = 'd15003dd4e0f0648ae03092247cff70a6dd62e38a3004abcfb47663e3fe488bd'
ARMS = {'role_specialized':('discovery_role_decomposition',{'mode':'role'},'discovery'),
        'role_shared':('discovery_role_decomposition',{'mode':'shared'},'discovery'),
        'champion_huber':('champion',{},'temporal_huber')}
FILES = {'checkpoint':('final.pt','checkpoint_sha256'), 'predictions':('evaluation/final_predictions.parquet','prediction_sha256'),
         'evaluation':('evaluation/final_evaluation.json','evaluation_sha256')}


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def require(ok, message):
    if not ok:raise ValueError(message)


def load(path):return json.loads(Path(path).read_bytes())


def validate_ready(ready,seed):
    require(seed in (1,2) and ready['schema']=='role-replication-fixed-pass-v1' and ready['seed']==seed and
            ready['epoch']==120 and ready['commit']==COMMIT and ready['cache_sha256']==CACHE and
            ready['normalization_contract_sha256']==NORM and ready['rows']==62758,'Unexpected producer ready identity')
    names={f'{arm}_seed{seed}' for arm in ARMS};require(set(ready['jobs'])==names,'Wrong ready job roster')
    for arm,(model,controls,_) in ARMS.items():
        name=f'{arm}_seed{seed}';job=ready['jobs'][name]
        require((job['model'],job['controls'],job['epoch'],job['seed'])==(model,controls,120,seed),'Unexpected model identity '+name)
        require(Path(job['run'])==REMOTE/'full/runs'/name,'Run path differs '+name)
        for key,(file,hash_key) in FILES.items():
            require(Path(job[key])==REMOTE/'replay/full'/name/file and len(job[hash_key])==64 and
                    all(c in '0123456789abcdef' for c in job[hash_key]),'Unexpected file identity '+name+' '+key)


def artifacts(seed,directory=None):
    if seed==0:
        pair=load(ROOT/'research/role_priority/final_pair.json')['replays'];out={}
        for arm in ARMS:
            folder=ROOT/'runtime/role_final_pair'/arm if arm!='champion_huber' else ROOT/'runtime/blend_capacity/replays/champion_temporal_huber'
            ck={'role_specialized':ROOT/'runtime/role_corridor/role_final.pt','role_shared':OUT/'fixture_inputs/shared.pt',
                'champion_huber':ROOT/'runtime/role_priority/champion_huber_final.pt'}[arm]
            rec=pair['champion' if arm=='champion_huber' else arm]
            out[arm]={'checkpoint':ck,'evaluation':folder/'final_evaluation.json','predictions':folder/'final_predictions.parquet',
                      'checkpoint_sha256':rec['checkpoint_sha256'],'evaluation_sha256':rec['replay_sha256'],'prediction_sha256':rec['prediction_sha256']}
        return out
    ready=load(directory/'ready.json');validate_ready(ready,seed);out={}
    for arm in ARMS:
        name=f'{arm}_seed{seed}';row=ready['jobs'][name]
        out[arm]={k:directory/name/file for k,(file,_) in FILES.items()}
        out[arm].update({hash_key:row[hash_key] for _,hash_key in FILES.values()},ready_rmse=row['replay_rmse_yards'])
    return out
