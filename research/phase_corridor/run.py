"""Fit preregistered arms, lock forecasts and independently score the raw weekly keys."""
import gc
import json
import os
import resource
import time

import numpy as np
import pandas as pd
import torch

from composition import (HERE, OUT, ROOT, FLIGHT, PHASE, EXTRACT, KEY, PROTOCOL, corridor, origin,
                         cached_train, load_split, load_upstream, observe, predict_plays, rebase,
                         require, sha, paired_game_bootstrap)


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


def score(rows, predictions, truth):
    errors = {name:np.square(xy-truth).sum(1) for name, xy in predictions.items()}
    games = (pd.DataFrame(errors).assign(game_id=rows.game_id, week=rows.week, rows=1)
             .groupby(['game_id','week']).sum())
    games.to_csv(HERE/'games.csv', float_format='%.17g')
    pairs = [('moving_phase','phase'),('static_phase','phase'),('moving_phase','static_phase'),
             ('moving_phase','standalone_moving'),('moving_phase','fixed_huber'),('phase','fixed_huber')]
    result = {}
    for name, mask in [('all',np.ones(len(rows),bool)),('week17',rows.week==17),('week18',rows.week==18)]:
        ids = rows.game_id[mask].to_numpy()
        contrasts = {}
        for candidate, control in pairs:
            a,b = errors[candidate][mask], errors[control][mask]
            ci = paired_game_bootstrap(a,b,ids,resamples=2000,seed=0)
            gains = pd.Series(b-a).groupby(ids).sum()
            ci.update(wins=int((gains>0).sum()),ties=int((gains==0).sum()))
            contrasts[f'{candidate}_vs_{control}'] = ci
        result[name] = dict(rows=int(mask.sum()),games=len(np.unique(ids)),
                            rmse_yards={k:float(np.sqrt(e[mask].mean()/2)) for k,e in errors.items()},paired=contrasts)
    return result


def main():
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='', 'Set CUDA_VISIBLE_DEVICES empty')
    require(sha(HERE/'protocol.md')==PROTOCOL and sha(EXTRACT/'manifest.json')==corridor.MANIFEST,'Protocol or extraction changed')
    require(sha(FLIGHT/'run.py')=='739c801ae93ef9a922f1aaf163f08672e81332474a08021742db619f29a7d4ac' and
            sha(FLIGHT/'features.py')=='274eeb13c8e563d7ac8d26fdfcfe0c75866395b1c932839067dc114afc03fe0c' and
            sha(PHASE/'model.py')=='17f6ecfda7677a2f979d23a07dbe7471665629702eaea005ccd80e3575be9354','Upstream method changed')
    require(not any((OUT/f'{name}.pt').exists() for name in ('static','moving')),'Use a fresh trial directory')
    torch.set_num_threads(2); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    start = time.monotonic()
    manifest = json.loads((EXTRACT/'manifest.json').read_text())
    champion, head, encoder, cond = load_upstream()
    cache, contract = origin.load_inputs(origin.CACHE, cond, origin.norm)
    train_roster, dev_roster = cache['training'], cache['validation']
    require(not set(train_roster.game_id)&set(dev_roster.game_id),'Game overlap')
    observations = {k:origin.observation_fields(v) for k,v in cache['data'].items()}
    del cache
    print('Loaded verified release observations and upstream states.',flush=True)
    train = load_split('train',manifest)
    plays, order = observe(train_roster,observations,train)
    xy, checks = cached_train(plays,train,order,champion,head,encoder)
    train = rebase(train,xy)
    print('Training phase proposals fixed, cache checks:',checks,flush=True)
    truth = corridor.labels(train,'train',manifest)
    fit = {arm:corridor.fit(train,truth,arm) for arm in ('static','moving')}
    require(fit['static']['permutation_sha256']==fit['moving']['permutation_sha256'] and
            all(v['updates']==1932 and v['parameters']==1026 for v in fit.values()),'Unmatched training recipe')
    del train, truth, xy, plays, order
    gc.collect()
    dev = load_split('dev',manifest)
    plays, order = observe(dev_roster,observations,dev)
    # Only release values cross into the deployment entry point. No base future
    # table, output dataframe, or training residual is included in these records.
    k = 0
    for p, row in zip(plays,dev_roster.itertuples(),strict=True):
        slots = order[k:k+len(p.ids)]; k += len(slots)
        p.game_id,p.play_id = int(row.game_id),int(row.play_id)
        p.direction = 'right' if dev.axes[slots[0],0]>0 else 'left'
        p.release_xy = dev.path[slots,0].copy()
        p.qb_xy,p.landing_xy = dev.passer[slots[0]].copy(), dev.landing[slots[0]].copy()
    started = time.monotonic()
    candidate, timing = predict_plays(plays,champion,head,encoder)
    require(candidate[KEY].equals(dev.rows[KEY]),'Serving key mismatch')
    phase = candidate[['phase_x','phase_y']].to_numpy()
    phase_layout = rebase(dev,phase)
    moving,_ = corridor.predict(phase_layout,'moving')
    require(np.array_equal(moving,candidate[['pred_x','pred_y']].to_numpy()),'Release-only deployment replay mismatch')
    static,_ = corridor.predict(phase_layout,'static')
    table = dev.rows[KEY+['week']].copy()
    for name,p in [('phase',phase),('moving_phase',moving),('static_phase',static)]:
        table[[name+'_x',name+'_y']] = p
    dest = OUT/'predictions.parquet'
    table.to_parquet(dest,index=False)
    require(pd.read_parquet(dest).equals(table),'Serialization mismatch')
    pred_digest = sha(dest)
    print('All serial development forecasts locked:',pred_digest,flush=True)
    archive_phase = ROOT/'runtime/phase_decoder/predictions.parquet'
    archive_corridor = ROOT/'runtime/flight_corridor/predictions.parquet'
    require(sha(archive_phase)=='db0519e164eeba5863f8158059ac2c72828622646e8f1249fedeee349a1ced1d' and
            sha(archive_corridor)=='480118b147dbd1536812c1b99ee52654e5b0228358e119fcfe66f3ad79c37a49','Upstream archived forecast changed')
    ph = pd.read_parquet(archive_phase,columns=KEY+['arrival_x','arrival_y']).sort_values(KEY).reset_index(drop=True)
    base = pd.read_parquet(archive_corridor,columns=KEY+['moving_x','moving_y','champion_x','champion_y']).sort_values(KEY).reset_index(drop=True)
    require(ph[KEY].equals(table[KEY]) and base[KEY].equals(table[KEY]),'Archived prediction keys differ')
    checks['dev_phase_vs_archive_max_abs_yards'] = float(np.max(np.abs(phase-ph[['arrival_x','arrival_y']].to_numpy())))
    require(checks['dev_phase_vs_archive_max_abs_yards']<=2e-4,'Arrival phase replay differs')
    truth = corridor.labels(dev,'dev',manifest)
    require(len(truth)==62758 and dev.rows.game_id.nunique()==32,'Wrong development scope')
    preds = dict(phase=phase, static_phase=static, moving_phase=moving,
                 standalone_moving=base[['moving_x','moving_y']].to_numpy(), fixed_huber=base[['champion_x','champion_y']].to_numpy())
    scores = score(table,preds,truth)
    sources = [HERE/'run.py', HERE/'composition.py', HERE/'protocol.md', FLIGHT/'run.py',FLIGHT/'features.py',PHASE/'model.py',
               ROOT/'research/origin_innovation/extract.py',ROOT/'scripts/analyze_leading.py']
    report = dict(protocol_sha256=PROTOCOL,source_sha256={str(p.relative_to(ROOT)):sha(p) for p in sources},
                  upstream=dict(phase_state_sha256=sha(ROOT/'runtime/phase_decoder/arrival.pt'),phase_cache_sha256=sha(ROOT/'runtime/phase_decoder/training.npz'),
                                champion_state_sha256=origin.CHECKPOINT_SHA, observation_manifest_sha256=corridor.MANIFEST,
                                phase_archive_sha256=sha(archive_phase),corridor_archive_sha256=sha(archive_corridor)),
                  checks=checks, training_rows=498849,training_plays=len(train_roster),training_games=train_roster.game_id.nunique(),
                  training=fit, dev_plays=len(dev_roster),scores=scores,predictions_sha256=pred_digest,games_sha256=sha(HERE/'games.csv'),
                  scoring='physical pooled coordinate RMSE, paired 2,000 game bootstrap draws with seed 0',
                  elapsed_seconds=time.monotonic()-start, dev_replay_and_scoring_seconds=time.monotonic()-started,
                  timing=timing,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    dump(HERE/'result.json',report)
    print(json.dumps(scores['all'],indent=2),flush=True)


if __name__=='__main__':
    main()
