"""Three fixed-budget Champion teachers, trained on the complement of each held-out game fold."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import pickle
import sys
import time
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import folds
from folds import CACHE, CACHE_HASH, COLUMNS, HERE, KEYS, RAW, ROOT, file_hash, hash_json, play_keys
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'src')]
import train_leading as trainer
import fit_leading_normalization as temporal_norm
from evaluate_discovery_final import score_raw
from nfl_reference_predict import SOURCE, _load_reference
from nfl_training_state import load_training_state, restore_training_state, save_training_state

ASSIGNMENT = 'f6aa0af6f61392ab54947e4b3f1f1dc22cafd9afdbae821743553fece7caf42d'
FROZEN = HERE/'game_folds.json'
NORMALIZATIONS = {
    1: '2675eaed90fe254adab2af84ab5a2a7493a4fdcb556b69223d318860f25c713d',
    2: 'c1504c2d0880f95aadf3c9137f406f3f5e816fac1a6693efeb2259cdedcc1fb1',
    3: 'e46efe7fa8acdc34c92e05d8b9e8027cfe085c9df3830586bd44ddc791368afe',
}


def put(path, value):
    """Publish once without exposing partial results, preserving an existing identical artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent) as f:
        f.write(json.dumps(value, indent=2, allow_nan=False, sort_keys=True).encode()+b'\n')
        f.flush()
        os.fsync(f.fileno())
        try:
            os.link(f.name, path)
        except FileExistsError:
            if json.loads(path.read_bytes()) != value:
                raise ValueError(f'Conflicting immutable artifact: {path}')


def frozen():
    value = json.loads(FROZEN.read_bytes())
    if hash_json(value) != ASSIGNMENT:
        raise ValueError('Game assignment differs from the pinned three-fold cohort')
    return value


def load_parent(cache_dir):
    manifest, train = folds.inputs(cache_dir)
    with (cache_dir/'data.pkl').open('rb') as f:
        if os.fstat(f.fileno()).st_size != manifest['cache_bytes'] or hashlib.file_digest(f,'sha256').hexdigest()!=CACHE_HASH:
            raise ValueError('Parent cache identity mismatch')
        f.seek(0)
        cache = pickle.load(f)  # Trusted, fixed digest checked on the same open file.
    if (play_keys(cache['training']) != play_keys(train) or
            cache['source_sha256'] != manifest['source_sha256'] or
            cache['source_configuration'] != manifest['source_configuration']):
        raise ValueError('Cache and pinned training cohort disagree')
    # Drop the temporal development split and its data objects before returning.
    return manifest, train, {k:cache['data'][k] for k in train.game_play_id}


def membership(train, fold, smoke):
    held = fold['held_out_games']
    fit = train[train.game_id.astype(int).isin(fold['training_games'])].copy()
    if smoke:
        held = held[:1]
        # A deterministic, small subset from the allowed training games.
        fit = fit.iloc[sorted(range(len(fit)), key=lambda i:hash_json([0,fit.game_play_id.iat[i]]))[:128]]
    hold = train[train.game_id.astype(int).isin(held)].copy()
    fit, hold = fit.reset_index(drop=True), hold.reset_index(drop=True)
    folds.split_keys({'training':fit, 'validation':hold})
    return fit, hold


def norm_module():
    """Private instance of the shared moments fitter with a game-fold membership validator.

    The canonical temporal validator forbids overlapping *weeks*. This experiment
    requires disjoint *games* within the same weeks. No global or source mutation.
    """
    spec = importlib.util.spec_from_file_location('crossfit_normalization', temporal_norm.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.split_keys = folds.split_keys
    return module


def normalization(fit, hold, data, manifest, existing=None):
    module = norm_module()
    # Only training entries are available to the statistics-fitting implementation.
    view = dict(training=fit, validation=hold, data={k:data[k] for k in fit.game_play_id},
                source_configuration=manifest['source_configuration'], source_sha256=manifest['source_sha256'])
    reference, cfg = _load_reference(SOURCE)
    if existing is None:
        contract = module.fit_contract(view, reference, cfg, CACHE_HASH)
        contract = module.seal(dict(contract, assignment_sha256=ASSIGNMENT,
                              fitter_sha256=file_hash(Path(temporal_norm.__file__)),
                              membership_rule='Disjoint games in weeks 1-16; only fitting play entries available'))
    else:
        contract = module.load_contract(existing, CACHE_HASH)
        if (contract.get('assignment_sha256') != ASSIGNMENT or
                contract.get('fitter_sha256') != file_hash(Path(temporal_norm.__file__))):
            raise ValueError('Fold normalization provenance differs')
    module.verify_cache_binding(contract, view)
    return contract, module.apply_normalization(reference, contract), cfg


def recipe(smoke):
    return dict(model='champion', loss='temporal_huber', seed=0, hidden_dim=256, precision='float32',
                epochs=2 if smoke else 120, batch_size=64, optimizer='radam', learning_rate=.0005,
                weight_decay=.0001, decoupled_weight_decay=True, clip_norm=200., scheduler='constant',
                huber_delta_yards=.5, time_decay=.03, ema_start=0 if smoke else 30, ema_decay=.9995,
                selection='fixed_final_ema', smoke=smoke)


def sources():
    paths = trainer.training_source_hashes(Path(trainer.__file__), jobs=[trainer.Job(name='teacher', model='champion')])
    for p in (Path(__file__), Path(folds.__file__), Path(temporal_norm.__file__), ROOT/'scripts/evaluate_discovery_final.py'):
        paths[str(p.resolve().relative_to(ROOT))] = file_hash(p)
    return paths


def identity(fold, fit, hold, contract, args):
    return dict(schema='crossfit-champion-teacher-v1', fold=fold['fold'], assignment_sha256=ASSIGNMENT,
                cache_sha256=CACHE_HASH, training_keys_sha256=hash_json(play_keys(fit)),
                held_out_keys_sha256=hash_json(play_keys(hold)), training_games=sorted(set(map(int,fit.game_id))),
                held_out_games=sorted(set(map(int,hold.game_id))), training_plays=len(fit), held_out_plays=len(hold),
                normalization_sha256=contract['contract_sha256'], recipe=recipe(args.smoke), source_sha256=sources(),
                device=args.device, threads=args.threads, workers=args.workers,
                dependencies={name:importlib.metadata.version(name) for name in ('torch','numpy','pandas','pyarrow')})


@contextmanager
def exclusive_run(directory):
    with (directory/'fit.lock').open('a+') as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def train_final(output, fit, fit_data, reference, cfg, id_, resume):
    r = id_['recipe']
    device = torch.device(id_['device'])
    torch.set_num_threads(id_['threads'])
    trainer.set_seed(r['seed'])
    ds = trainer.LeadingPlayDataset(reference, cfg, fit, fit_data, train=True, seed=r['seed'])
    generator = torch.Generator().manual_seed(r['seed'])
    loader = DataLoader(ds, batch_size=r['batch_size'], num_workers=id_['workers'], shuffle=True,
                        generator=generator, drop_last=True, pin_memory=device.type=='cuda', collate_fn=trainer.leading_collate)
    if not len(loader):
        raise ValueError('Empty fold training loader')
    model = trainer.make_model('champion', hidden_dim=r['hidden_dim']).to(device)
    optimizer = torch.optim.RAdam(model.parameters(), lr=r['learning_rate'], weight_decay=r['weight_decay'],
                                  decoupled_weight_decay=True)
    ema, completed, elapsed = None, 0, 0.
    scaler = trainer.pass_grad_scaler('radam', device, 'float32')
    pointer = output/'training_state/latest.json'
    if resume and pointer.is_file():
        state = load_training_state(pointer, id_)
        completed, elapsed = state['completed_pass'], state['elapsed_seconds']
        ema = restore_training_state(state, model=model, optimizer=optimizer, scheduler=None, scaler=scaler,
                                     ema_factory=trainer.ReferenceEma, generator=generator, include_cuda=device.type=='cuda')
        del state
        trainer.reconcile_uncommitted_artifacts(output, completed)
    elif resume:
        trainer.reconcile_uncommitted_artifacts(output, 0)
    for epoch in range(completed+1, r['epochs']+1):
        start = time.monotonic()
        trainer.set_training_pass(ds, epoch)
        if epoch == r['ema_start']+1:
            ema = trainer.ReferenceEma(model, r['ema_decay'])
        model.train()
        total = 0.
        for batch in loader:
            batch = {k:v.to(device, non_blocking=True) for k,v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            loss = trainer.compute_training_objective(model,batch,family='champion',kind=r['loss'],
                     delta_yards=r['huber_delta_yards'],time_decay=r['time_decay'],precision=r['precision'])['loss']
            scaler.scale(loss).backward()
            _, skipped = trainer.apply_optimizer_update(model,optimizer,scaler,optimizer_kind='radam',
                    device=device,precision=r['precision'],clip_norm=r['clip_norm'],ema=ema)
            if skipped:
                raise FloatingPointError('Unexpected skipped optimizer update')
            total += float(loss.detach())
        elapsed += time.monotonic()-start
        save_training_state(pointer.parent,identity=id_,model=model,optimizer=optimizer,scheduler=None,
                            scaler=scaler,ema=ema,generator=generator,completed_pass=epoch,best_pass=None,
                            best_score=None,elapsed_seconds=elapsed,include_cuda=device.type=='cuda',selection=None)
        print(json.dumps(dict(fold=id_['fold'], epoch=epoch, steps=len(loader), mean_training_loss=total/len(loader),
                              elapsed_seconds=elapsed, ema_updates=ema.updates if ema else 0)),flush=True)
    return len(loader)


def score(output, hold, held_data, reference, cfg, id_, manifest, raw_dir, steps):
    state = load_training_state(output/'training_state/latest.json', id_)
    r = id_['recipe']
    expected_updates = (r['epochs']-r['ema_start'])*steps
    if (state['completed_pass'] != r['epochs'] or state['ema']['updates'] != expected_updates or
            state['ema']['decay'] != r['ema_decay'] or state['selection'] is not None):
        raise ValueError('Expected the fixed final EMA and exact update count')
    model = trainer.make_model('champion',hidden_dim=r['hidden_dim']).cpu()
    model.load_state_dict(state['ema']['state'], strict=True)
    del state
    ds = trainer.LeadingPlayDataset(reference,cfg,hold,held_data,train=False)
    dl = DataLoader(ds,batch_size=64,shuffle=False,num_workers=0,collate_fn=trainer.leading_collate)
    cached_score, predictions = trainer.evaluate(model,dl,ds,torch.device('cpu'))
    raw = folds.raw_rows(hold,manifest,raw_dir,coordinates=True)
    aligned, raw_score = score_raw(predictions,raw,cached_score,cached_score)
    table = aligned.assign(fold=np.int64(id_['fold']))[COLUMNS]
    folds.verify_frame(table,raw,id_['fold'])
    if not r['smoke'] and folds.key_hash(table) != frozen()['folds'][id_['fold']-1]['held_out_keys_sha256']:
        raise ValueError('Full fold keys differ from the frozen population')
    pred_path = output/'predictions.parquet'
    temp = output/'predictions.partial.parquet'
    table.to_parquet(temp,index=False)
    os.replace(temp,pred_path)
    pointer = json.loads((output/'training_state/latest.json').read_bytes())
    result = dict(schema='crossfit-fold-predictions-v1', fold=id_['fold'], smoke=r['smoke'], final_pass=r['epochs'],
                  identity_sha256=hash_json(id_), assignment_sha256=ASSIGNMENT, normalization_sha256=id_['normalization_sha256'],
                  optimizer_updates=steps*r['epochs'], ema_updates=expected_updates, model_kind='ema',
                  state_sha256=pointer['sha256'], training_plays=id_['training_plays'], held_out_plays=len(hold),
                  rows=len(table), prediction_keys_sha256=folds.key_hash(table), predictions_sha256=file_hash(pred_path),
                  raw_rmse_yards=raw_score, cached_rmse_yards=cached_score, raw_verified=True)
    put(output/'receipt.json',result)
    return result


def fit(args):
    if args.device.startswith('cuda') and (torch.device(args.device)!=torch.device('cuda:0') or
                len(os.environ.get('CUDA_VISIBLE_DEVICES','').strip().split(','))!=1 or not os.environ.get('CUDA_VISIBLE_DEVICES')):
        raise ValueError('Assign exactly one authorized physical GPU before using cuda:0')
    output=args.output.resolve()
    output.mkdir(exist_ok=args.resume,parents=True)
    with exclusive_run(output):
        manifest, train, data = load_parent(args.cache)
        fold = frozen()['folds'][args.fold-1]
        fitting, hold = membership(train,fold,args.smoke)
        sidecar = output/'normalization.json'
        precomputed = HERE/'normalization'/f'fold_{args.fold}.json'
        contract,reference,cfg = normalization(fitting,hold,data,manifest,
                  sidecar if args.resume and sidecar.exists() else (None if args.smoke else precomputed))
        if not args.smoke and contract['contract_sha256'] != NORMALIZATIONS[args.fold]:
            raise ValueError('Full run requires the pinned complement-only normalization')
        put(sidecar,contract)
        id_ = identity(fold,fitting,hold,contract,args)
        put(output/'identity.json',id_)
        if (output/'receipt.json').exists():
            raise FileExistsError('Fold already published')
        steps = train_final(output,fitting,{k:data[k] for k in fitting.game_play_id}, reference,cfg,id_,args.resume)
        return score(output,hold,{k:data[k] for k in hold.game_play_id},reference,cfg,id_,manifest,args.raw_dir,steps)


def prepare(args):
    manifest, train, data = load_parent(args.cache)
    fold = frozen()['folds'][args.fold-1]
    fit,hold = membership(train,fold,False)
    contract,_,_ = normalization(fit,hold,data,manifest)
    if contract['contract_sha256'] != NORMALIZATIONS[args.fold]:
        raise ValueError('Recomputed fold statistics differ from the freeze')
    dest = HERE/'normalization'/f'fold_{args.fold}.json'
    put(dest,contract)
    return dict(fold=args.fold,training_games=len(fold['training_games']),training_plays=len(fit),contract_sha256=contract['contract_sha256'])


def expected_full(run, fold, train, expected):
    id_ = json.loads((run/'identity.json').read_bytes()); rec = json.loads((run/'receipt.json').read_bytes())
    fitting,hold = membership(train,fold,False)
    steps = len(fitting)//64
    contract = temporal_norm.load_contract(run/'normalization.json',CACHE_HASH)
    shared = temporal_norm.load_contract(HERE/'normalization'/f'fold_{fold["fold"]}.json',CACHE_HASH)
    pointer = json.loads((run/'training_state/latest.json').read_bytes())
    if (pointer['file'] != 'pass_000120.pt' or pointer['completed_pass'] != 120 or
            pointer['sha256'] != rec['state_sha256']):
        raise ValueError('Missing or corrupt final teacher checkpoint')
    if (id_['recipe'] != recipe(False) or rec['smoke'] or id_['fold']!=fold['fold'] or rec['fold']!=fold['fold'] or
            id_['training_games']!=fold['training_games'] or id_['held_out_games']!=fold['held_out_games'] or
            id_['training_keys_sha256']!=hash_json(play_keys(fitting)) or id_['held_out_keys_sha256']!=hash_json(play_keys(hold)) or
            id_['assignment_sha256']!=ASSIGNMENT or rec['assignment_sha256']!=ASSIGNMENT or id_['cache_sha256']!=CACHE_HASH or
            id_['source_sha256']!=sources() or hash_json(id_)!=rec['identity_sha256'] or contract!=shared or
            contract['contract_sha256'] != NORMALIZATIONS[fold['fold']] or
            contract['contract_sha256']!=id_['normalization_sha256'] or rec['normalization_sha256']!=id_['normalization_sha256'] or
            rec['final_pass']!=120 or rec['model_kind']!='ema' or rec['ema_updates']!=90*steps or
            rec['optimizer_updates']!=120*steps or rec['rows']!=fold['held_out_rows'] or not rec['raw_verified'] or
            file_hash(run/'predictions.parquet')!=rec['predictions_sha256'] or
            rec['prediction_keys_sha256']!=fold['held_out_keys_sha256']):
        raise ValueError('Fold result differs from fixed teacher protocol')
    state = load_training_state(run/'training_state/latest.json', id_)
    if (state['ema'] is None or state['ema']['updates'] != rec['ema_updates'] or
            state['ema']['decay'] != recipe(False)['ema_decay'] or state['selection'] is not None):
        raise ValueError('Fold checkpoint lacks the claimed fixed-pass EMA')
    del state
    frame=pd.read_parquet(run/'predictions.parquet')
    folds.verify_frame(frame,expected,fold['fold'])
    return frame,rec


def merge(args):
    plan=frozen(); manifest,train=folds.inputs(args.cache); raw=folds.raw_rows(train,manifest,args.raw_dir,coordinates=True)
    runs={}
    for path in args.runs:
        receipt=json.loads((path/'receipt.json').read_bytes())
        if receipt['smoke']:
            raise ValueError('Smoke output cannot enter a full teacher table')
        if receipt['fold'] in runs:
            raise ValueError('Duplicate fold supplied')
        runs[receipt['fold']]=path
    if set(runs)!={1,2,3}:
        raise ValueError('Exactly one accepted run per fold is required')
    parts=[]; receipts=[]
    for f in plan['folds']:
        expected=raw[raw.game_id.isin(f['held_out_games'])].reset_index(drop=True)
        part,receipt=expected_full(runs[f['fold']],f,train,expected)
        ordered=part.sort_values(KEYS)
        score=float(np.sqrt(np.square(ordered[['pred_x','pred_y']].to_numpy()-expected[['x','y']].to_numpy()).mean()))
        if not math.isclose(score,receipt['raw_rmse_yards'],rel_tol=0,abs_tol=1e-12):
            raise ValueError('Independent fold score does not match receipt')
        parts.append(part);receipts.append(receipt)
    merged=pd.concat(parts,ignore_index=True).sort_values(KEYS).reset_index(drop=True)
    if len(merged)!=498849 or not merged[KEYS+['week']].equals(raw[KEYS+['week']]) or folds.key_hash(merged)!=plan['cohort_forecast_keys_sha256']:
        raise ValueError('Merged teacher keys differ from original training universe')
    from tempfile import TemporaryDirectory
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(args.output):
        raise FileExistsError(args.output)
    with TemporaryDirectory(dir=args.output.parent, prefix='.crossfit-') as temp:
        stage = Path(temp)/'complete'
        stage.mkdir()
        path = stage/'teacher.parquet'
        merged.to_parquet(path, index=False)
        result = dict(rows=len(merged), games=merged.game_id.nunique(), assignment_sha256=ASSIGNMENT,
                      teacher_sha256=file_hash(path), fold_receipts=receipts)
        put(stage/'receipt.json', result)
        stage.rename(args.output)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='action',required=True)
    for name in ('freeze','prepare','fit','merge'):
        cli=sub.add_parser(name); cli.add_argument('--cache',type=Path,default=CACHE)
        cli.add_argument('--raw-dir',type=Path,default=RAW)
        if name in ('prepare','fit'):
            cli.add_argument('--fold',type=int,choices=(1,2,3),required=True)
        if name in ('fit','merge'):
            cli.add_argument('--output',type=Path,required=True)
        if name=='fit':
            cli.add_argument('--smoke',action='store_true');cli.add_argument('--resume',action='store_true')
            cli.add_argument('--device',choices=('cpu','cuda:0'),default='cpu')
            cli.add_argument('--threads',type=int,default=2);cli.add_argument('--workers',type=int,default=0)
        if name=='merge':
            cli.add_argument('--runs',type=Path,nargs=3,required=True)
    args=p.parse_args()
    if args.action=='freeze':
        result=folds.build_manifest(args.cache,args.raw_dir)
        if hash_json(result)!=ASSIGNMENT:raise ValueError('Reconstructed assignment differs from pinned freeze')
        put(FROZEN,result);result={'assignment_sha256':ASSIGNMENT,'rows':[f['held_out_rows'] for f in result['folds']]}
    elif args.action=='prepare':result=prepare(args)
    elif args.action=='fit':result=fit(args)
    else:result=merge(args)
    print(json.dumps(result,allow_nan=False),flush=True)


if __name__=='__main__':main()
