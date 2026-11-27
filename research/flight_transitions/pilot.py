"""Run both fixed CPU transition fits, then write label-free development forecasts before scoring."""
import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

from data import HERE, ROOT, RUNTIME, PROTOCOL, MANIFEST, KEYS, ALLOW, digest, label_rows, read_context, require, sources, training_targets, write_json
from model import FlightTransition
sys.path.insert(0,str(ROOT/'scripts'))
from analyze_leading import paired_game_bootstrap, pooled_rmse, squared_errors
from evaluate_discovery_final import read_raw

ARMS = ('free_only','observed_and_free')


def batches(lengths, rng=None):
    grouped = []
    buckets = (lengths-1)//8
    for k in np.unique(buckets):
        indices = np.flatnonzero(buckets==k)
        if rng is not None:
            indices = rng.permutation(indices)
        grouped.extend(indices[i:i+512] for i in range(0,len(indices),512))
    if rng is None:
        return grouped
    return [grouped[i] for i in rng.permutation(len(grouped))]


def initial_hash(model):
    h = hashlib.sha256()
    for k,v in model.state_dict().items():
        h.update(k.encode()); h.update(v.numpy().tobytes())
    return h.hexdigest()


def fit_arm(arm, train, targets, output):
    started = time.perf_counter()
    torch.random.default_generator.manual_seed(31)
    rng = np.random.default_rng(31)
    model = FlightTransition()
    initialization = initial_hash(model)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    observed = arm=='observed_and_free'
    epochs = []
    order_hash = hashlib.sha256()
    nrows, nprefix = len(train.frame),len(train.frame)-len(train.horizon)
    for epoch in range(1,9):
        free_sum, step_sum, rows, prefixes, updates = 0., 0., 0, 0, 0
        for ix in batches(train.horizon,rng):
            h = train.horizon[ix]
            t = int(h.max())
            valid = torch.arange(t)[None,:] < torch.from_numpy(h)[:,None]
            x,y = train.x[ix,:t],targets[ix,:t]
            loss, free, step = model.objective(x,y,valid,observed)
            require(bool(torch.isfinite(loss)),'Nonfinite training objective')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            updates += 1
            count = int(h.sum())
            rows += count; prefixes += count-len(h)
            free_sum += float(free)*count; step_sum += float(step)*(count-len(h))
            order_hash.update(np.array([len(ix)],dtype='<i8').tobytes()); order_hash.update(ix.astype('<i8').tobytes())
        require(rows==nrows and prefixes==nprefix,'Training coverage changed')
        epochs.append(dict(pass_number=epoch,updates=updates,rows=rows,available_real_prefixes=prefixes,
                           free_position_mse=free_sum/rows,observed_step_mse=step_sum/prefixes if observed else None))
        print(f'{arm} pass {epoch}/8, {rows} rows, {updates} updates, free MSE {free_sum/rows:.6f}, elapsed {time.perf_counter()-started:.1f}s',flush=True)
    path = output/(arm+'.pt')
    with path.open('xb') as stream:
        torch.save(dict(state_dict=model.state_dict(),arm=arm,protocol_sha256=PROTOCOL,source_manifest_sha256=MANIFEST,passes=8),stream)
    return dict(initial_state_sha256=initialization,checkpoint_sha256=digest(path),shuffle_sha256=order_hash.hexdigest(),
                seconds=time.perf_counter()-started,epochs=epochs,updates=sum(p['updates'] for p in epochs),
                parameters=sum(v.numel() for v in model.parameters()),observed_steps_supervised=8*nprefix if observed else 0)


@torch.inference_mode()
def predict(tracks,model):
    """No labels argument. Roll the saved model from zero residual at release for every request."""
    residual = np.zeros((*tracks.x.shape[:2],2),np.float32)
    start = time.perf_counter()
    for ix in batches(tracks.horizon):
        t = int(tracks.horizon[ix].max())
        residual[ix,:t] = model(tracks.x[ix,:t]).numpy()
    corr = residual[tracks.row_track,tracks.row_time]*tracks.signs[tracks.row_track]
    coords = tracks.frame[['pred_x','pred_y']].to_numpy()+corr
    require(np.isfinite(coords).all(),'Nonfinite development rollout')
    return coords,time.perf_counter()-start


def evaluate(tracks,manifest,output):
    saved = pd.read_parquet(output/'forecasts.parquet')
    raw_hashes = {r['path']:r for r in json.loads((ROOT/'data/cache/leading_reference/manifest.json').read_bytes())['dataset_files']}
    roster = tracks.frame[['week','game_id','play_id']].drop_duplicates()
    raw, hashes = read_raw(ROOT/'data/raw/train',roster,list(raw_hashes.values()),False)
    extracted = label_rows('dev',manifest,tracks)
    require(all(v==manifest['raw_sha256'][k] for k,v in hashes.items()) and raw[KEYS].equals(saved[KEYS])
            and np.array_equal(raw[['x','y']],extracted[['x','y']]) and len(raw)==62758,'Raw weekly labels differ')
    xy = raw[['x','y']].to_numpy()
    errors = {n:squared_errors(saved[[n+'_x',n+'_y']].to_numpy()-xy) for n in ('champion',)+ARMS}
    require(abs(pooled_rmse(errors['champion'])-.47903334227097266)<1e-12,'Champion replay mismatch')
    game = pd.DataFrame({'game_id':raw.game_id,'rows':1,**errors}).groupby('game_id').sum()
    defender = tracks.frame.player_role.eq('Defensive Coverage').to_numpy()
    late = raw.frame_id.gt(10).to_numpy()
    masks = dict(all=np.ones(len(raw),bool),defenders=defender,receivers=~defender,first_second=~late,after_one_second=late,
                 defenders_first_second=defender&~late,defenders_after_one_second=defender&late,
                 receivers_first_second=~defender&~late,receivers_after_one_second=~defender&late)
    scores = {k:dict(rows=int(mask.sum()),rmse={n:pooled_rmse(e[mask]) for n,e in errors.items()}) for k,mask in masks.items()}
    pairs = {}
    for candidate,comparator in ((ARMS[0],'champion'),(ARMS[1],'champion'),(ARMS[1],ARMS[0])):
        b = paired_game_bootstrap(errors[candidate],errors[comparator],raw.game_id,resamples=2000,seed=0)
        diff = game[comparator]-game[candidate]
        pairs[candidate+'_vs_'+comparator] = dict(b,wins=int(diff.gt(0).sum()),ties=int(diff.eq(0).sum()),losses=int(diff.lt(0).sum()))
    game.rename(columns={n:n+'_squared_error_sum' for n in errors}).to_csv(output/'games.csv',float_format='%.17g')
    return scores,pairs,hashes


def run(output,threads):
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','Run with CUDA hidden')
    output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    manifest,observations = sources()
    train = read_context('train',manifest,observations)
    y = training_targets(manifest,train)
    games = set(train.frame.game_id)
    train_counts = dict(games=len(games),plays=len(train.frame[KEYS[:2]].drop_duplicates()),tracks=len(train.horizon),
                        rows=len(train.frame),real_post_release_prefixes=len(train.frame)-len(train.horizon))
    print(f'Prepared training inputs in {time.perf_counter()-started:.1f}s: {train_counts}',flush=True)
    fits = {arm:fit_arm(arm,train,y,output) for arm in ARMS}
    for k in ('initial_state_sha256','shuffle_sha256','updates','parameters'):
        require(fits[ARMS[0]][k]==fits[ARMS[1]][k],'Mismatched arms: '+k)
    del y,train
    dev = read_context('dev',manifest,observations)
    require(games.isdisjoint(set(dev.frame.game_id)),'Development game used in training')
    forecasts = dev.frame[KEYS+['week','player_role','play_direction','horizon']].copy()
    forecasts[['champion_x','champion_y']] = dev.frame[['pred_x','pred_y']]
    times = {}
    for arm in ARMS:
        path = output/(arm+'.pt')
        ck = torch.load(path,map_location='cpu',weights_only=True)
        require(digest(path)==fits[arm]['checkpoint_sha256'] and ck['passes']==8 and ck['protocol_sha256']==PROTOCOL,'Wrong fitted state')
        model = FlightTransition().eval(); model.load_state_dict(ck['state_dict'],strict=True)
        coords,times[arm] = predict(dev,model)
        forecasts[[arm+'_x',arm+'_y']] = coords
    forecasts.to_parquet(output/'forecasts.parquet',index=False)
    prediction_sha = digest(output/'forecasts.parquet')
    print(f'Both label-free forecasts serialized, SHA-256 {prediction_sha}',flush=True)
    scores,pairs,hashes = evaluate(dev,manifest,output)
    result = dict(protocol_sha256=PROTOCOL,manifest_sha256=MANIFEST,champion_sha256=manifest['checkpoint_sha256'],
                  sources={n:digest(HERE/n) for n in ('data.py','model.py','pilot.py')}, inputs=manifest['artifacts'],
                  cache_sha256=manifest['cache_sha256'],normalization_sha256=manifest['normalization_sha256'],raw_dev_sha256=hashes,
                  source_allowlist=ALLOW,train=train_counts,dev=dict(games=dev.frame.game_id.nunique(),plays=len(dev.frame[KEYS[:2]].drop_duplicates()),
                  tracks=len(dev.horizon),rows=len(dev.frame)),threads=threads,seed=31,fit=fits,postprocessor_inference_seconds=times,
                  forecast_sha256=prediction_sha,games_sha256=digest(output/'games.csv'),scores=scores,paired=pairs,target_rmse_yards=.45,
                  packages={n:version(n) for n in ('numpy','pandas','torch','pyarrow')},python=sys.version.split()[0],elapsed_seconds=time.perf_counter()-started)
    write_json(output/'result.json',result)
    print(json.dumps(dict(scores=scores['all'],paired=pairs)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=RUNTIME/'pilot')
    p.add_argument('--threads',type=int,default=2)
    a=p.parse_args();run(a.output,a.threads)
