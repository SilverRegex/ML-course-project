"""Generate release-only role-model proposals from the verified remote fixed-pass export."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import io
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT/'runtime/role_corridor'
PAIR = ROOT/'research/role_priority/final_pair.json'
PAIR_HASH = '28305da7051a2a9955a2595ae53cdad1329dc452fc2ed2020cd7eeadb2362eec'
PROTOCOL = 'f03146e81d6311caac6df50250ee3d3871e529b6bfd8b3a1755d0731e8c66f85'
CHECKPOINT = OUT/'role_final.pt'
sys.path[:0] = [str(ROOT/name) for name in ['research/origin_innovation','scripts','src']]
import extract as origins
from nfl_role_decomposition import RoleDecompositionModel
from evaluate_discovery_final import file_hash as sha, load_inputs
from analyze_leading import normalize_keys, KEYS


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sources():
    require(os.getenv('CUDA_VISIBLE_DEVICES')=='' and sha(HERE/'protocol.md')==PROTOCOL and sha(PAIR)==PAIR_HASH,
            'Require CPU and frozen preregistration/role receipt')
    receipt=json.loads(PAIR.read_bytes())['replays']['role_specialized']
    require(sha(CHECKPOINT)==receipt['checkpoint_sha256'], 'Downloaded role checkpoint SHA-256 mismatch')
    ck=torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
    cond=ck['conditions']
    require((ck['model'],ck['epoch'],ck['model_kind'],ck['selection'],ck['controls'],cond['arguments']['seed'])==
            ('discovery_role_decomposition',120,'ema','fixed_final_pass',{'mode':'role'},0), 'Wrong role export')
    for name in ('src/nfl_role_decomposition.py','src/nfl_champion.py','src/nfl_reference_predict.py',
                 'src/nfl_exploration_common.py','src/nfl_champion_context.py','scripts/fit_leading_normalization.py'):
        require(sha(ROOT/name)==cond['source_sha256'][name], f'Role inference dependency differs: {name}')
    return ck,receipt


def worker_start():
    global MODEL, ENCODER
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    ck,_=sources()
    MODEL=RoleDecompositionModel(hidden_dim=ck['hidden_dim'],**ck['controls']).eval().requires_grad_(False)
    MODEL.load_state_dict(ck['state_dict'],strict=True)
    ENCODER=origins.SourceEncoder(ck['conditions']['normalization'])


@torch.inference_mode()
def week_rows(week, roster, observations, input_sha):
    raw=(origins.RAW/f'input_2023_w{week:02d}.csv').read_bytes()
    require(hashlib.sha256(raw).hexdigest()==input_sha,'Weekly observation hash differs')
    history=pd.read_csv(io.BytesIO(raw), usecols=KEYS+['player_to_predict','player_role','play_direction','num_frames_output','x','y'])
    plays=origins.make_plays(history,roster,observations,week)
    rows=[]
    for start in range(0,len(plays),64):
        batch=plays[start:start+64]
        inputs=ENCODER.inputs(batch)
        inputs['forecast_horizon']=torch.tensor([p.horizon for p in batch])
        inputs['requested_player_mask']=torch.arange(22)[None,:]<torch.tensor([len(p.ids) for p in batch])[:,None]
        inputs['history_mask']=torch.arange(20)[None,:]>=20-torch.tensor([min(20,p.history.shape[1]) for p in batch])[:,None]
        require(set(inputs)=={'dynamic','static','player_mask','history_mask','requested_player_mask','forecast_horizon'},
                'Non-observation tensor reached role model')
        means=MODEL(inputs)['mean'].numpy()
        for p,mean in zip(batch,means,strict=True):
            n,h=len(p.ids),p.horizon; sign=-1. if p.direction=='left' else 1.
            release=p.prefix_xy[:,-1]
            xy=release[:,None]+sign*(mean[:n,:h].astype(float)*ENCODER.std+ENCODER.mean)
            require(np.isfinite(xy).all(), 'Nonfinite role proposal')
            rows.append(pd.DataFrame(dict(game_id=p.game,play_id=p.play,nfl_id=np.repeat(p.ids,h),
                frame_id=np.tile(np.arange(1,h+1),n),week=week,player_role=np.repeat(p.roles,h),
                play_direction=p.direction,horizon=h,release_x=np.repeat(release[:,0],h),release_y=np.repeat(release[:,1],h),
                pred_x=xy[...,0].ravel(),pred_y=xy[...,1].ravel())))
    return pd.concat(rows,ignore_index=True)


def main():
    start=time.monotonic();ck,receipt=sources();cond=ck['conditions']
    cache,contract=load_inputs(origins.CACHE,cond,origins.norm)
    observations={k:origins.observation_fields(v) for k,v in cache.pop('data').items()}
    hashes={Path(r['path']).name:r['sha256'] for r in cache['dataset_files']}
    require(not (OUT/'proposals.json').exists(), 'Existing proposal receipt')
    report=dict(protocol_sha256=PROTOCOL,checkpoint_sha256=receipt['checkpoint_sha256'],remote_export=
                't_a800:/AIRvePFS/dair/zcy-data/nfl-trajectory/replay_20261128/role_final_pair/role_specialized/final.pt',
                source_training_commit=cond['git_commit'],cache_sha256=cond['cache_sha256'],normalization_sha256=contract['contract_sha256'],
                source_sha256={str(p.relative_to(ROOT)):sha(p) for p in (HERE/'proposals.py',Path(origins.__file__))},splits={})
    with ProcessPoolExecutor(6,mp_context=mp.get_context('spawn'),initializer=worker_start) as pool:
        for split,name in [('training','train'),('validation','dev')]:
            roster=cache[split];tasks={}
            for week,group in roster.groupby('week'):
                week=int(week);subset={k:observations[k] for k in group.game_play_id}
                f=pool.submit(week_rows,week,group,subset,hashes[f'input_2023_w{week:02d}.csv']);tasks[f]=week
            parts=[]
            for task in as_completed(tasks):
                part=task.result();parts.append(part)
                print(f'{name} week {tasks[task]} ready, {len(part)} rows, {time.monotonic()-start:.1f}s',flush=True)
            f=normalize_keys(pd.concat(parts,ignore_index=True),f'{name} release proposals')
            dest=OUT/f'{name}_features.parquet';f.to_parquet(dest,index=False)
            r=dict(rows=len(f),plays=len(roster),games=f.game_id.nunique(),tracks=len(f[KEYS[:3]].drop_duplicates()),
                   weeks=sorted(map(int,f.week.unique())),sha256=sha(dest));report['splits'][name]=r
            if name=='dev':
                archive=ROOT/'runtime/role_final_pair/role_specialized/final_predictions.parquet'
                require(sha(archive)==receipt['prediction_sha256'],'Archived role predictions differ')
                ref=normalize_keys(pd.read_parquet(archive,columns=KEYS+['pred_x','pred_y']),'role replay')
                require(f[KEYS].equals(ref[KEYS]),'Archived role keys differ')
                r['max_abs_coordinate_difference_yards']=float(np.abs(f[['pred_x','pred_y']]-ref[['pred_x','pred_y']]).to_numpy().max())
                require(r['max_abs_coordinate_difference_yards']<=2e-4,'Role model release replay differed')
    report['seconds']=time.monotonic()-start;report['workers']=6;report['threads_per_worker']=2
    (OUT/'proposals.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(json.dumps(report['splits']),flush=True)


if __name__=='__main__':main()
