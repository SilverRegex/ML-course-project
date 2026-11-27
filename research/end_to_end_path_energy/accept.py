"""Independent verification of the final EMA states and sealed, original-field forecasts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[-4:])
os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
import numpy as np
import pandas as pd
import torch

from model import PathHead, ROOT, require

HERE = Path(__file__).resolve().parent
KEY = ['game_id', 'play_id', 'nfl_id', 'frame_id']
PLAN = '4512180a93b0d038b67e531413a902192ba68a046a66f88392566811d77a7029'
CODE = {'experiment.py':'a7e264a5a9dd0f2ad12c6d89eaaa57ef1d90f5ed1a8e58cfd0757093e747f87c',
        'model.py':'7c9855aa452a36e774ab1eab605c217188deceede0c5203827324414eefca1ed'}


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def track_scores(frame, target):
    p = frame[[f'p{k}' for k in range(4)]].to_numpy()
    paths = np.stack([frame[[f'a{k}_x', f'a{k}_y']].to_numpy() for k in range(4)], axis=1)
    point = frame[['pred_x','pred_y']].to_numpy()
    require(np.isfinite(paths).all() and np.isfinite(p).all() and (p >= 0).all(), 'Invalid atoms or probabilities')
    np.testing.assert_allclose(p.sum(1), 1, atol=1e-12, rtol=0)
    delta = float(np.max(np.abs((paths*p[:,:,None]).sum(1)-point)))
    require(delta < 1e-11, 'Scenario expectation differs from the native point')
    total = 0.; coordinate_count = 0
    for ids in frame.groupby(KEY[:3], sort=False).indices.values():
        v = paths[ids].transpose(1,0,2).reshape(4,-1); y = target[ids].ravel(); n = len(y)
        w = p[ids[0]]
        require(np.array_equal(p[ids], np.broadcast_to(w, (len(ids),4))), 'Probabilities vary with future frame')
        observed = w @ np.linalg.norm(v-y, axis=1)
        pair_distance = np.linalg.norm(v[:,None,:]-v[None,:,:], axis=-1)
        total += np.sqrt(n)*(observed - .5*(w @ pair_distance @ w))
        coordinate_count += n
    require(coordinate_count == len(frame)*2, 'Incomplete track energy coverage')
    return float(total/coordinate_count), np.square(point-target).mean(1), delta


def accept(directory, checkpoint):
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    require(sha(HERE/'plan.json') == PLAN and all(sha(HERE/k) == v for k,v in CODE.items()), 'Changed plan/code')
    plan = json.loads((HERE/'plan.json').read_bytes()); report = json.loads((directory/'receipt.json').read_bytes())
    require(report['plan_sha256'] == PLAN and report['implementation_sha256'] == CODE and
            report['protocol_sha256'] == sha(HERE/'protocol.md') == plan['protocol_sha256'], 'Run receipt identity differs')
    mode = report['mode']; budget = plan[mode]
    require(mode in ('preflight','production') and report['execution_only'] == (mode=='preflight'), 'Budget or selection differs')
    source = checkpoint or ROOT/plan['initial_checkpoint']
    require(sha(source) == report['source_checkpoint_sha256'] == plan['initial_checkpoint_sha256'], 'Parent identity differs')
    parent = torch.load(source,map_location='cpu',weights_only=True); c = parent['conditions']; initial = {'role.'+k:v for k,v in parent['state_dict'].items()}
    initial.update({'head.'+k:v for k,v in PathHead().state_dict().items()})
    split_file = ROOT/'data/cache/leading_reference/split.json'; require(sha(split_file)==plan['split_file_sha256'], 'Changed split')
    split = json.loads(split_file.read_bytes()); train = pd.DataFrame(split['training']).head(budget['train_plays']); dev = pd.DataFrame(split['validation']).head(budget['development_plays'])
    require(len(train)==report['train_plays']==budget['train_plays'] and len(dev)==report['dev_plays']==budget['development_plays'] and
            set(train.game_id).isdisjoint(dev.game_id) and train.week.between(1,16).all() and dev.week.isin([17,18]).all(), 'Cohort mismatch')
    hashes={v['path']:v['sha256'] for v in c['cache_manifest']['dataset_files']}; parts=[]
    for week,roster in dev.groupby('week'):
        rel=f'data/raw/train/output_2023_w{week:02}.csv'; path=ROOT/rel
        require(sha(path)==hashes[rel]==report['raw_dev_sha256'][path.name], 'Raw file hash differs')
        raw=pd.read_csv(path,usecols=KEY+['x','y']); parts.append(raw.merge(roster[KEY[:2]].astype('int64'),on=KEY[:2],validate='many_to_one').assign(week=week))
    y=pd.concat(parts).sort_values(KEY).reset_index(drop=True)
    require(not y.duplicated(KEY).any() and len(y)==report['raw_dev_rows']==(1205 if mode=='preflight' else 62758), 'Raw coverage differs')
    dims={}; energy_delta=[]; rmse_delta=[]; worst_center=0.; arm_errors={}; order=hashlib.sha256()
    for epoch in range(budget['passes']):order.update(np.random.default_rng(plan['permutation_seed']+epoch).permutation(len(train)).astype('<i8').tobytes())
    for arm in plan['arms']:
        receipt=report['fits'][arm]; ckpt=directory/(arm+'.pt'); pred=directory/(arm+'.parquet')
        require(sha(ckpt)==receipt['checkpoint_sha256'] and sha(pred)==report['forecasts_sha256'][arm] and receipt['shuffle_sha256']==order.hexdigest(),
                'Checkpoint, forecasts or order hash differs')
        artifact=torch.load(ckpt,map_location='cpu',weights_only=True); state=artifact['state']
        require(artifact['source_sha256']==plan['initial_checkpoint_sha256'] and artifact['plan_sha256']==PLAN and artifact['passes']==budget['passes'] and
                artifact['updates']==receipt['updates']==budget['updates'] and artifact['arm']==arm and state.keys()==initial.keys(), 'Wrong fixed final model')
        changed={k for k in state if not torch.equal(state[k],initial[k])}
        require(changed==set(receipt['changed_tensors']) and all(torch.isfinite(t).all() for t in state.values()) and
                all(not k.endswith(('running_mean','running_var','num_batches_tracked')) for k in changed), 'Invalid final tensors or buffers')
        role_changed={k for k in changed if k.startswith('role.')};head_changed=changed-role_changed
        require(bool(role_changed)==(arm!='energy_frozen') and bool(head_changed)==(arm!='mean_mse'), 'Control gradient routing mismatch')
        if arm!='energy_frozen':
            for prefix in ('role.backbone.sequence_stem.','role.backbone.encoder.','role.backbone.head.head_mu.','role.adapters.defender.','role.adapters.receiver.'):
                require(any(k.startswith(prefix) for k in changed), 'End-to-end pathway missing '+prefix)
        if arm!='mean_mse':
            require(any(k.startswith('head.logits.') for k in changed) and any(k.startswith('head.velocities.') for k in changed), 'Missing trained head outputs')
        dims[arm]=dict(changed_native_tensors=len(role_changed),changed_distribution_tensors=len(head_changed))
        frame=pd.read_parquet(pred).sort_values(KEY).reset_index(drop=True);require(frame[KEY+['week']].equals(y[KEY+['week']]), 'Duplicate/missing forecast keys')
        energy,err,delta=track_scores(frame,y[['x','y']].to_numpy()); worst_center=max(worst_center,delta);arm_errors[arm]=err
        energy_delta.append(abs(energy-report['raw_player_energy_yards'][arm]));rmse_delta.append(abs(np.sqrt(err.mean())-report['raw_rmse_yards'][arm]))
    require(max(rmse_delta+energy_delta)<1e-12, 'Raw replay differs')
    ci_delta=0.
    if mode=='production':
        groups=pd.DataFrame(dict(game=y.game_id,rows=1,**arm_errors)).groupby('game').sum();idx=np.random.default_rng(0).choice(len(groups),(2000,len(groups)),replace=True)
        den=groups.rows.to_numpy()[idx].sum(1);score=lambda name:np.sqrt(groups[name].to_numpy()[idx].sum(1)/den)
        for arm in ('energy_frozen','mean_mse'):
            pair=report['paired_game_gains']['energy_end_to_end_vs_'+arm];ci=np.quantile(score(arm)-score('energy_end_to_end'),[.025,.975]);
            ci_delta=max(ci_delta,float(max(abs(ci-[pair['ci95_low_yards'],pair['ci95_high_yards']]))))
        require(ci_delta<1e-12,'Paired game intervals differ')
    return dict(mode=mode,raw_rows=len(y),games=y.game_id.nunique(),state_changes=dims,maximum_center_error_yards=worst_center,
                maximum_rmse_difference_yards=max(rmse_delta),maximum_energy_difference_yards=max(energy_delta),
                maximum_ci_difference_yards=ci_delta if mode=='production' else None,receipt_sha256=sha(directory/'receipt.json'),
                verifier_sha256=sha(Path(__file__)),frozen_code=CODE,plan_sha256=PLAN,protocol_sha256=plan['protocol_sha256'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--directory',type=Path,default=ROOT/'runtime/end_to_end_path_energy/preflight');p.add_argument('--checkpoint',type=Path)
    args=p.parse_args();print(json.dumps(accept(args.directory,args.checkpoint),indent=2,allow_nan=False))
