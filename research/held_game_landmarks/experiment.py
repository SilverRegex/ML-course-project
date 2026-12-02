"""Train paired native/long Gaussian models on the complement of a fixed game fold."""
import argparse
import copy
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT/'research/crossfit_champion'), str(ROOT/'scripts'), str(ROOT/'src'), str(ROOT)]
import crossfit as cf
import folds
from nfl_champion import ChampionModel
from nfl_leading_dataset import LeadingPlayDataset, leading_collate
from nfl_leading_objectives import leading_objective
from nfl_reference_predict import SOURCE
from nfl_route_history import FEATURES
from nfl_training_state import save_training_state, load_training_state, restore_training_state
from research.held_game_energy.common import raw_plays
from research.origin_innovation.extract import SourceEncoder
from train_leading import ReferenceEma, apply_optimizer_update, pass_grad_scaler, set_seed

ARMS = ('native', 'long')
RUN = ROOT/'runtime/held_game_landmarks'
read = lambda p: json.loads(p.read_bytes())
sha = folds.file_hash


def require(condition, message):
    if not condition:
        raise ValueError(message)


def selected(batch, arm):
    require(arm in ARMS, 'Unknown landmark history arm')
    dynamic = batch['dynamic']
    if arm == 'long':
        dynamic = torch.cat((dynamic[..., :4], batch['route_landmarks'][..., :4], dynamic[..., 8:]), -1)
    return dict(dynamic=dynamic, static=batch['static'], player_mask=batch['player_mask'])


def state_hash(model):
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def source_hashes():
    paths = {HERE/'experiment.py', HERE/'protocol.md', SOURCE,
             cf.FROZEN, folds.CACHE/'manifest.json', folds.CACHE/'split.json'}
    paths.update(cf.HERE/'normalization'/f'fold_{fold}.json' for fold in (1, 2, 3))
    for module in tuple(sys.modules.values()):
        filename = getattr(module, '__file__', None)
        if filename and filename.endswith('.py') and Path(filename).is_absolute():
            path = Path(filename).resolve()
            if path.is_relative_to(ROOT) and path.relative_to(ROOT).parts[0] in ('src', 'scripts', 'research'):
                paths.add(path)
    return {str(path.relative_to(ROOT)): sha(path) for path in sorted(paths)}


def validate_sources(expected):
    require(expected and all(sha(ROOT/name) == digest for name, digest in expected.items()),
            'Training dependency bytes changed')


def verify_final_state(out, arm, identity):
    payload = load_training_state(out/arm/'state/latest.json', {**identity, 'arm': arm})
    updates = identity['epochs'] * identity['steps_per_pass']
    start = 0 if identity['smoke'] else 30
    record = payload['ema']
    require(payload['completed_pass'] == identity['epochs'] and payload['selection'] is None
            and record['updates'] == (identity['epochs']-start)*identity['steps_per_pass']
            and record['decay'] == .9995, 'Wrong fixed final EMA')
    steps = {int(value['step']) for value in payload['optimizer_state']['state'].values()}
    require(steps == {updates}, 'Wrong final optimizer update count')
    counters = [int(value) for name, value in record['state'].items()
                if name.endswith('num_batches_tracked')]
    require(len(counters) == 17 and set(counters) == {updates}, 'Wrong final BatchNorm counts')
    return payload


def cohort(fold, smoke):
    manifest, original = folds.inputs()
    group = cf.frozen()['folds'][fold-1]
    fit, held = cf.membership(original, group, smoke)
    require(set(fit.game_id).isdisjoint(held.game_id), 'Held game in fit')
    if smoke:
        held = held.head(4).reset_index(drop=True)
    return manifest, group, fit, held


def fit(fold, out, smoke, device, threads, resume=False):
    require(out.is_dir() if resume else not out.exists(), 'Unexpected existing or missing fit directory')
    out.mkdir(parents=True, exist_ok=resume)
    manifest, group, fitrows, held = cohort(fold, smoke)
    _, _, parent = cf.load_parent(folds.CACHE)
    data = {k:parent[k] for k in fitrows.game_play_id}
    gate_data = {k:parent[k] for k in held.game_play_id} if smoke else None
    del parent
    cfg_path = None if smoke else cf.HERE/'normalization'/f'fold_{fold}.json'
    contract, ref, cfg = cf.normalization(fitrows, held, data, manifest, cfg_path)
    if not smoke:
        require(contract['contract_sha256'] == cf.NORMALIZATIONS[fold], 'Wrong fitting-only normalization')
    cf.put(out/'normalization.json', contract)
    set_seed(0); torch.set_num_threads(threads)
    device = torch.device(device); cuda = device.type == 'cuda'
    if cuda:
        require(torch.cuda.device_count() == 1 and os.environ.get('CUDA_VISIBLE_DEVICES'), 'Require a single assigned GPU')
    epochs = 2 if smoke else 120; start_ema = 0 if smoke else 30
    ds = LeadingPlayDataset(ref,cfg,fitrows,data,train=True,seed=0,include_route_history=True)
    gen = torch.Generator().manual_seed(0)
    dl = DataLoader(ds, batch_size=64, shuffle=True, drop_last=True, generator=gen, num_workers=0 if smoke else 3,
                    collate_fn=leading_collate, pin_memory=cuda)
    initial = ChampionModel(); initial_hash = state_hash(initial)
    models = {a:copy.deepcopy(initial).to(device) for a in ARMS}; del initial
    optim = {a:torch.optim.RAdam(m.parameters(),lr=.0005,weight_decay=.0001,decoupled_weight_decay=True) for a,m in models.items()}
    scaler = pass_grad_scaler('radam', device, 'float32'); ema = dict.fromkeys(ARMS)
    commit = os.environ.get('LANDMARK_STUDY_COMMIT') or subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    identity = dict(fold=fold, smoke=smoke, epochs=epochs, fitting=folds.hash_json(folds.play_keys(fitrows)),
                    held=folds.hash_json(folds.play_keys(held)), norm=contract['contract_sha256'], seed=0, initial=initial_hash,
                    cache=folds.CACHE_HASH, assignment=cf.ASSIGNMENT, protocol=sha(HERE/'protocol.md'), code=sha(HERE/'experiment.py'),
                    source_commit=commit, source_sha256=source_hashes(), source_notebook=sha(SOURCE),
                    torch=str(torch.__version__), numpy=np.__version__,
                    packages={name: importlib.metadata.version(name) for name in ('pandas','pyarrow')},
                    device=str(device),
                    visible=os.environ.get('CUDA_VISIBLE_DEVICES'), device_name=torch.cuda.get_device_name() if cuda else 'cpu',
                    training_games=int(fitrows.game_id.nunique()), held_games=int(held.game_id.nunique()), steps_per_pass=len(dl))
    validate_sources(identity['source_sha256'])
    cf.put(out/'identity.json',identity)
    completed = 0
    prior_elapsed = 0.
    if resume:
        saved = {arm: load_training_state(out/arm/'state/latest.json', {**identity, 'arm': arm})
                 for arm in ARMS}
        completed_passes = {value['completed_pass'] for value in saved.values()}
        require(len(completed_passes) == 1, 'Paired checkpoints have different completed passes')
        completed, = completed_passes
        require(completed < epochs, 'Fixed training budget is already complete')
        require(torch.equal(saved['native']['rng']['loader'], saved['long']['rng']['loader'])
                and torch.equal(saved['native']['rng']['torch_cpu'], saved['long']['rng']['torch_cpu']),
                'Paired checkpoint random streams disagree')
        for arm in ARMS:
            ema[arm] = restore_training_state(saved[arm], model=models[arm], optimizer=optim[arm],
                scheduler=None, scaler=scaler, ema_factory=ReferenceEma, generator=gen, include_cuda=cuda)
        prior_elapsed = max(value['elapsed_seconds'] for value in saved.values())
        del saved
        with (out/'resume.jsonl').open('a') as stream:
            print(json.dumps(dict(completed_pass=completed, at_unix=time.time())), file=stream)
    begun=time.monotonic()
    for epoch in range(completed+1,epochs+1):
        ds.epoch=epoch; sums=dict.fromkeys(ARMS,0.); count=0
        if epoch==start_ema+1: ema={a:ReferenceEma(m,.9995) for a,m in models.items()}
        for batch in dl:
            b={k:v.to(device,non_blocking=cuda) for k,v in batch.items() if k in {'dynamic','static','route_landmarks','player_mask','target','target_mask','auxiliary_target'}}
            before=torch.get_rng_state(); gpu_before=torch.cuda.get_rng_state() if cuda else None
            for i,a in enumerate(ARMS):
                if i:
                    torch.set_rng_state(before)
                    if cuda: torch.cuda.set_rng_state(gpu_before)
                optim[a].zero_grad(set_to_none=True)
                loss=leading_objective(models[a](selected(b,a)),b,kind='gaussian')['loss']
                require(torch.isfinite(loss).item(), 'Nonfinite objective')
                loss.backward()
                _,skipped=apply_optimizer_update(models[a],optim[a],scaler,optimizer_kind='radam',device=device,precision='float32',clip_norm=200.,ema=ema[a])
                require(not skipped,'Skipped Gaussian optimizer step'); sums[a]+=float(loss.detach())
                if not i: cpu_after=torch.get_rng_state(); gpu_after=torch.cuda.get_rng_state() if cuda else None
            require(torch.equal(cpu_after,torch.get_rng_state()) and (not cuda or torch.equal(gpu_after,torch.cuda.get_rng_state())), 'Unmatched stochastic streams')
            count+=1
        require(count==len(dl) and count>0,'Invalid update count')
        if epoch%10==0 or epoch==epochs:
            for a in ARMS:
                save_training_state(out/a/'state',identity={**identity,'arm':a},model=models[a],optimizer=optim[a],scheduler=None,scaler=scaler,
                    ema=ema[a],generator=gen,completed_pass=epoch,best_pass=None,best_score=None,elapsed_seconds=prior_elapsed+time.monotonic()-begun,include_cuda=cuda)
        event=dict(epoch=epoch,updates=count*epoch,elapsed=prior_elapsed+time.monotonic()-begun,loss={a:sums[a]/count for a in ARMS})
        with (out/'epochs.jsonl').open('a') as f: print(json.dumps(event,allow_nan=False),file=f)
        print(json.dumps(event),flush=True)
    finals={}
    for a in ARMS:
        state=verify_final_state(out,a,identity); rec=state['ema']
        file=out/a/'final.pt'; torch.save(rec['state'],file); finals[a]=sha(file); del state,rec
    validate_sources(identity['source_sha256'])
    cf.put(out/'fit.json',dict(finals=finals,identity=sha(out/'identity.json'),updates=epochs*count,ema_updates=(epochs-start_ema)*count))
    if smoke:
        raw_ds=LeadingPlayDataset(ref,cfg,held,gate_data,train=False,include_route_history=True)
        enc=SourceEncoder(contract); index={str(k):i for i,k in enumerate(held.game_play_id)}; worst=[0.,0.]
        for play in raw_plays(held,manifest):
            refrow=raw_ds[index[f'{play.game}_{play.play}']]; obs=observation(play,enc,contract)
            for i,a in enumerate(ARMS):
                cached=selected({k:v[None] for k,v in refrow.items()},a); raw=selected(obs,a)
                require(torch.equal(cached['player_mask'],raw['player_mask']), 'Raw mask mismatch')
                worst[i]=max(worst[i],*(float((cached[k]-raw[k]).abs().max()) for k in ('dynamic','static')))
        require(max(worst)<2e-5,'Raw encoding mismatch'); cf.put(out/'input_parity.json',dict(max_abs=worst,plays=len(held)))


def observation(play,encoder,contract):
    b=encoder.inputs([play]); xy=play.history[:,-39:,:2].astype(np.float64); n,t=xy.shape[:2]; slots=min(t,20)
    when=np.linspace(0.,t-1,slots); low=np.floor(when).astype(int); frac=(when-low)[None,:,None]
    p=xy[:,low]+frac*(xy[:,np.minimum(low+1,t-1)]-xy[:,low]); r,=np.flatnonzero(play.info.player_role=='Targeted Receiver')
    offsets=np.concatenate((play.ball-p,p[r]-p),axis=-1)
    loc,scale=(np.array([contract[k][name] for name in FEATURES]) for k in ('feature_mean','feature_std'))
    long=torch.zeros(1,22,20,4); long[0,:n,-slots:]=torch.from_numpy(((offsets-loc)/scale).astype('float32'))
    b['route_landmarks']=long
    return b


@torch.inference_mode()
def predict(fold,out,smoke,threads):
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Hide CUDA devices for raw replay')
    torch.set_num_threads(threads); manifest,group,_,held=cohort(fold,smoke); contract=read(out/'normalization.json'); enc=SourceEncoder(contract)
    receipt=read(out/'fit.json'); identity=read(out/'identity.json'); models={}
    validate_sources(identity['source_sha256'])
    require(receipt['identity']==sha(out/'identity.json') and (identity['fold'],identity['smoke'],identity['norm'],identity['held'])==(fold,smoke,contract['contract_sha256'],folds.hash_json(folds.play_keys(held))),'Wrong forecast identity')
    require(receipt['updates']==identity['epochs']*identity['steps_per_pass'] and identity['epochs']==(2 if smoke else 120), 'Wrong training budget')
    for a in ARMS:
        file=out/a/'final.pt'; require(sha(file)==receipt['finals'][a], 'Final EMA changed'); models[a]=ChampionModel().eval();models[a].load_state_dict(torch.load(file,map_location='cpu',weights_only=True))
        state = verify_final_state(out, a, identity)
        require(all(torch.equal(value, state['ema']['state'][name])
                    for name, value in models[a].state_dict().items()), 'Export is not the final EMA')
        del state
    blocks=[]; seen=set()
    for play in raw_plays(held,manifest):
        k=(play.game,play.play); require(k not in seen,'Duplicate play');seen.add(k)
        b=observation(play,enc,contract); n=len(play.ids); h=play.horizon
        s=dict(game_id=play.game,play_id=play.play,week=play.week,fold=fold,nfl_id=np.repeat(play.ids,h),frame_id=np.tile(np.arange(1,h+1),n),role=np.repeat(play.roles,h))
        for a in ARMS:
            d=models[a](selected(b,a))['mean'][0,:n,:h].double().numpy(); yy=play.prefix_xy[:,-1:]+(1 if play.direction=='right' else -1)*(d*enc.std+enc.mean)
            s[a+'_x'],s[a+'_y']=yy.reshape(-1,2).T
        blocks.append(pd.DataFrame(s))
    table=pd.concat(blocks,ignore_index=True).sort_values(folds.KEYS,ignore_index=True)
    require(len(seen)==len(held) and not table.duplicated(folds.KEYS).any() and np.isfinite(table[[a+'_'+v for a in ARMS for v in 'xy']]).all().all(),'Bad sealed keys/coordinates')
    if not smoke: require(folds.key_hash(table)==group['held_out_keys_sha256'] and len(table)==group['held_out_rows'],'Held key coverage differs')
    path=out/'predictions.parquet'; require(not path.exists(),'Existing forecast');table.to_parquet(path,index=False)
    cf.put(out/'seal.json',dict(fold=fold,smoke=smoke,rows=len(table),plays=len(seen),keys=folds.key_hash(table),points=sha(path),fit=sha(out/'fit.json')))
    validate_sources(identity['source_sha256'])


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=('fit','predict'));ap.add_argument('fold',type=int,choices=(1,2,3));ap.add_argument('out',type=Path);ap.add_argument('--smoke',action='store_true');ap.add_argument('--device',default='cpu');ap.add_argument('--threads',type=int,default=2);ap.add_argument('--resume',action='store_true'); args=ap.parse_args()
    if args.mode=='fit':fit(args.fold,args.out,args.smoke,args.device,args.threads,args.resume)
    else:predict(args.fold,args.out,args.smoke,args.threads)
