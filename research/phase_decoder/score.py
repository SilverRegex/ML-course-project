"""Independent reload, weekly request/label audit and paired full-game scoring."""
import json
import resource
import time

import numpy as np
import pandas as pd
import torch
from data import ROOT, HERE, RUN, CK, PROTOCOL, ARCHIVE, ARCHIVE_SHA, sha, write_json, loader, source
from model import PhaseDecoder, champion_features
from fit import state_digest
from nfl_leading_dataset import reference_rows
from analyze_leading import KEYS, paired_game_bootstrap, squared_errors, pooled_rmse
from evaluate_discovery_final import read_raw


def audit_requests(cache, conditions):
    """Assert each adapter request is available from the weekly observation file alone."""
    records = {row['path']: row for row in conditions['cache_manifest']['dataset_files']}
    counts, hashes = {}, {}
    for split in ('training','validation'):
        expected = []
        for play in cache[split].itertuples(index=False):
            item = cache['data'][play.game_play_id]
            n,h = item['o_data'].shape[:2]
            ids = item['i_info_df'].nfl_id.iloc[:n].astype('int64')
            expected.extend((int(play.game_id), int(play.play_id), int(pid), h) for pid in ids)
        raw = []
        outside_split = 0
        cols = KEYS[:3]+['num_frames_output']
        for week in sorted(cache[split].week.unique()):
            name = f'data/raw/train/input_2023_w{week:02d}.csv'
            path = ROOT/name
            hashes[name] = sha(path)
            if hashes[name] != records[name]['sha256']:
                raise ValueError('Weekly request hash differs')
            x = pd.read_csv(path,usecols=cols+['player_to_predict'])
            week_requests = x.loc[x.player_to_predict,cols].drop_duplicates()
            designated = cache[split].loc[cache[split].week==week,KEYS[:2]].astype('int64')
            in_split = pd.MultiIndex.from_frame(week_requests[KEYS[:2]]).isin(pd.MultiIndex.from_frame(designated))
            outside_split += int((~in_split).sum())
            raw.append(week_requests.loc[in_split])
        supplied = pd.concat(raw,ignore_index=True)
        if supplied.duplicated(KEYS[:3]).any() or sorted(supplied.itertuples(index=False,name=None)) != sorted(expected):
            raise ValueError(f'{split} adapter horizon or target differs from input-only request')
        counts[split] = dict(targets=len(expected), rows=int(supplied.num_frames_output.sum()),
                             raw_target_paths_outside_designated_plays=outside_split)
    return counts, hashes


def load_head(clock, extraction, contract):
    rec = json.loads((HERE/f'{clock}_fit.json').read_bytes())
    dest = RUN/f'{clock}.pt'
    if sha(dest) != rec['weight_sha256']:
        raise ValueError('Changed saved residual head')
    saved = torch.load(dest,weights_only=True,map_location='cpu')
    if (saved['champion_sha256'], saved['clock'], saved['features_sha256'],saved['protocol_sha256'],saved['normalization_sha256']) != (
            CK, clock, extraction['features_sha256'],PROTOCOL, contract['contract_sha256']):
        raise ValueError('Wrong serving dependencies')
    head = PhaseDecoder(clock).eval().requires_grad_(False)
    head.load_state_dict(saved['state_dict'],strict=True)
    if state_digest(head) != rec['ema_sha256']:
        raise ValueError('Reloaded head parameters differ from frozen final EMA')
    return head,rec


def score():
    start = time.monotonic()
    torch.set_num_threads(8)
    model, ds, cond, contract = source('validation')
    extraction = json.loads((HERE/'extraction.json').read_bytes())
    heads,recs = {},{}
    for clock in ('physical','arrival'):
        heads[clock],recs[clock] = load_head(clock,extraction,contract)
    a,b = recs.values()
    if any(a[k]!=b[k] for k in ('initial_sha256','features_sha256','updates','parameters','protocol_sha256')) or any(
            x['batch_order_sha256']!=y['batch_order_sha256'] for x,y in zip(a['epochs'],b['epochs'],strict=True)):
        raise ValueError('Fit conditions differ')
    splits = json.loads((ROOT/'data/cache/leading_reference/split.json').read_bytes())
    req_counts,req_hashes = audit_requests({'data':ds.data,**{k:pd.DataFrame(splits[k]) for k in ('training','validation')}},cond)
    predictions = {k:[] for k in ('champion',*heads)}
    direct_parity = 0.
    with torch.inference_mode():
        for i, batch in enumerate(loader(ds)):
            observations = {k:batch[k] for k in ('dynamic','static','player_mask','requested_player_mask','forecast_horizon')}
            req = observations['requested_player_mask']
            features, mean, length = champion_features(model,observations)
            direct = model(observations)['mean'][req]
            direct_parity = max(direct_parity, float((direct-mean).abs().max()))
            if direct_parity > 1e-5:
                raise ValueError('Packed champion output differs from full champion')
            for name in predictions:
                normalized = mean
                if name in heads:
                    correction,_ = heads[name](features,length)
                    normalized = mean + correction/batch['target_std']
                dense = torch.zeros((*req.shape,48,2),dtype=normalized.dtype)
                dense[req] = normalized
                predictions[name].extend(dense.numpy())
            if i%8==0:
                print(f'Reloaded predictions: {i+1}/25 batches',flush=True)
    raw, raw_hashes = read_raw(ROOT/'data/raw/train',ds.frame,cond['cache_manifest']['dataset_files'],False)
    if len(raw)!=62758 or raw.game_id.nunique()!=32 or raw[KEYS[:2]].drop_duplicates().shape[0]!=1559:
        raise ValueError('Wrong development scope')
    frame = raw.copy()
    errors = {}
    for arm, vals in predictions.items():
        f = reference_rows(ds,vals).astype({k:'int64' for k in KEYS}).sort_values(KEYS).reset_index(drop=True)
        if not f[KEYS].equals(raw[KEYS]) or not np.array_equal(f[['x','y','week']],raw[['x','y','week']]):
            raise ValueError('Mismatch with raw keys/labels/weeks')
        xy = f[['pred_x','pred_y']].to_numpy()
        frame[[f'{arm}_x',f'{arm}_y']] = xy
        errors[arm] = squared_errors(xy-raw[['x','y']].to_numpy())
    if sha(ARCHIVE)!=ARCHIVE_SHA:
        raise ValueError('Parent archive changed')
    archived = pd.read_parquet(ARCHIVE).astype({k:'int64' for k in KEYS}).sort_values(KEYS).reset_index(drop=True)
    if not archived[KEYS].equals(raw[KEYS]) or not np.array_equal(archived[['x','y']],raw[['x','y']]):
        raise ValueError('Parent archive/request mismatch')
    parity = abs(frame[['champion_x','champion_y']].to_numpy()-archived[['pred_x','pred_y']].to_numpy()).max()
    if parity > 2e-4:
        raise ValueError('Parent archive does not replay')
    horizon = raw.groupby(KEYS[:3]).frame_id.transform('max')
    masks = {'all': np.ones(len(frame),bool),'week17':raw.week==17,'week18':raw.week==18,
             'horizon_1_8':horizon<=8,'horizon_9_16':(horizon>=9)&(horizon<=16),'horizon_17_48':horizon>=17}
    game_sums = pd.DataFrame(errors).assign(game_id=raw.game_id,week=raw.week,rows=1).groupby(['game_id','week']).sum()
    game_sums.to_csv(HERE/'games.csv',float_format='%.17g')
    scores = {}
    for name,mask in masks.items():
        games=frame.game_id[mask].to_numpy()
        entry = dict(rows=int(mask.sum()),games=len(np.unique(games)),rmse_yards={k:pooled_rmse(e[mask]) for k,e in errors.items()},paired={})
        for challenger,control in [('arrival','physical'),('arrival','champion'),('physical','champion')]:
            first,second=errors[challenger][mask],errors[control][mask]
            ci=paired_game_bootstrap(first,second,games,resamples=2000,seed=0)
            gains=pd.Series(second-first).groupby(games).sum()
            ci.update(games_won=int((gains>0).sum()),games_tied=int((gains==0).sum()))
            entry['paired'][challenger+'_vs_'+control]=ci
        scores[name]=entry
    path=RUN/'predictions.parquet'; frame.to_parquet(path,index=False)
    all_scores=scores['all'];pairs=all_scores['paired']
    result = dict(protocol_sha256=PROTOCOL,checkpoint_sha256=CK,normalization_sha256=contract['contract_sha256'],
        raw_input_sha256=req_hashes,raw_output_sha256=raw_hashes,request_audit=req_counts,
        champion_prediction_sha256=ARCHIVE_SHA,predictions_sha256=sha(path),source_sha256={p.name:sha(p) for p in HERE.glob('*.py')},
        max_packed_vs_full_champion_normalized=direct_parity,max_champion_archive_difference_yards=float(parity),scores=scores,
        target_045={k:bool(v<=.45) for k,v in all_scores['rmse_yards'].items()},
        arrival_mechanism_supported=bool(pairs['arrival_vs_physical']['ci95_low_yards']>0 and pairs['arrival_vs_champion']['improvement_yards']>0),
        gain_at_least_005={k:bool(pairs[k+'_vs_champion']['improvement_yards']>=.005) for k in heads},
        expenses=dict(shared_extraction_seconds=extraction['wall_seconds'],fit_seconds={k:v['wall_seconds'] for k,v in recs.items()},
                      fit_cpu_seconds={k:v['cpu_seconds'] for k,v in recs.items()},evaluation_wall_seconds=time.monotonic()-start,
                      evaluation_cpu_seconds=time.process_time(),evaluation_worker_cpu_seconds=sum(resource.getrusage(resource.RUSAGE_CHILDREN)[:2]),
                      evaluation_maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,extra_parameters=a['parameters'],parent_parameters=sum(p.numel() for p in model.parameters())))
    write_json(HERE/'result.json',result)
    print(json.dumps(all_scores,indent=2),flush=True)


if __name__=='__main__':
    score()
