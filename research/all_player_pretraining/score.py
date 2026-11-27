"""Reload the three frozen EMA checkpoints and verify the complete weekly request."""
from itertools import combinations
import json
import resource
import time

import numpy as np
import pandas as pd
from common import (ARMS, ARCHIVE, ARCHIVE_SHA, CK, HERE, PROTOCOL, ROOT, RUN,
                    ChampionModel, inputs, leading_collate, native, sha, torch, write_json)
from nfl_leading_dataset import reference_rows
from evaluate_discovery_final import KEYS, read_raw
from analyze_leading import paired_game_bootstrap, pooled_rmse, squared_errors


def score():
    start=time.monotonic(); torch.set_num_threads(8)
    receipts={a:json.loads((HERE/f'{a}_fit.json').read_bytes()) for a in ARMS}
    shared=json.loads((HERE/'schedule_receipt.json').read_bytes())
    parent,cache,contract=inputs()
    models = {'champion':ChampionModel().eval()}
    models['champion'].load_state_dict(parent['state_dict'],strict=True)
    fine_digests=set()
    for arm,r in receipts.items():
        path=RUN/f'{arm}.pt'
        if sha(path)!=r['weights_sha256'] or r['initial_sha256']!=CK or r['protocol_sha256']!=PROTOCOL or r['schedule_sha256']!=shared['schedule_sha256']:
            raise ValueError('Checkpoint receipt differs from the frozen design')
        for f,h in r['source_sha256'].items():
            if sha(HERE/f)!=h: raise ValueError(f'Training source changed: {f}')
        fine_digests.add(r['stages']['fine']['batches_sha256'])
        ck=torch.load(path,weights_only=True,map_location='cpu')
        if ck['arm']!=arm or ck['normalization']!=contract or ck['source_sha256']!=CK:raise ValueError('Saved model identity mismatch')
        models[arm]=ChampionModel().eval();models[arm].load_state_dict(ck['state_dict'],strict=True)
    if len(fine_digests)!=1:raise ValueError('Fine-tuning inputs or labels differed across arms')
    ds=native(cache['validation'],cache,contract)
    loader=torch.utils.data.DataLoader(ds,batch_size=64,shuffle=False,num_workers=2,collate_fn=leading_collate)
    outputs={a:[] for a in models}
    with torch.inference_mode():
        for i,b in enumerate(loader,1):
            obs={k:b[k] for k in ('dynamic','static','player_mask')}
            for a,m in models.items():outputs[a].extend(m(obs)['mean'].numpy())
            if i==1 or i%5==0:print(f'Replayed batch {i}/{len(loader)} for four models after {time.monotonic()-start:.1f}s',flush=True)
    raw,raw_hashes=read_raw(ROOT/'data/raw/train',cache['validation'],parent['conditions']['cache_manifest']['dataset_files'],False)
    if len(raw)!=62758 or raw.game_id.nunique()!=32 or len(raw[KEYS[:2]].drop_duplicates())!=1559:raise ValueError('Unexpected dev request')
    forecasts=raw.copy()
    for name,out in outputs.items():
        f=reference_rows(ds,out).astype({k:'int64' for k in KEYS}).sort_values(KEYS).reset_index(drop=True)
        if not raw[KEYS].equals(f[KEYS]) or not np.array_equal(raw[['x','y','week']],f[['x','y','week']]):raise ValueError('Forecast keys, labels or weeks disagree with weekly source')
        forecasts[[name+'_x',name+'_y']]=f[['pred_x','pred_y']].to_numpy()
    if sha(ARCHIVE)!=ARCHIVE_SHA:raise ValueError('Parent archive hash differs')
    archived=pd.read_parquet(ARCHIVE).astype({k:'int64' for k in KEYS}).sort_values(KEYS).reset_index(drop=True)
    if not archived[KEYS].equals(raw[KEYS]) or not np.array_equal(archived[['x','y']],raw[['x','y']]):raise ValueError('Parent archive raw keys differ')
    max_delta=np.abs(forecasts[['champion_x','champion_y']].to_numpy()-archived[['pred_x','pred_y']].to_numpy()).max()
    if max_delta>2e-4:raise ValueError('Parent exceeds forecast replay tolerance')
    dest=RUN/'forecasts.parquet';forecasts.to_parquet(dest,index=False);f=pd.read_parquet(dest)
    pd.testing.assert_frame_equal(f,forecasts,check_exact=True)
    errors={a:squared_errors(f[[a+'_x',a+'_y']].to_numpy()-raw[['x','y']].to_numpy()) for a in models}
    game_sums=pd.DataFrame(errors).assign(game_id=raw.game_id,week=raw.week,rows=1).groupby(['game_id','week']).sum()
    game_sums.to_csv(HERE/'games.csv',float_format='%.17g')
    pairs=list(combinations(ARMS,2))+[(a,'champion') for a in ARMS]
    stats={}
    for label,mask in [('all',np.ones(len(raw),bool)),('week17',f.week==17),('week18',f.week==18)]:
        gid=raw.game_id[mask].to_numpy()
        comparisons={}
        for a,b in pairs:
            first,second=errors[a][mask],errors[b][mask]
            interval=paired_game_bootstrap(first,second,gid,resamples=2000,seed=0)
            game_difference=pd.Series(second-first).groupby(gid).sum()
            interval.update(games_won=int((game_difference>0).sum()),games_tied=int((game_difference==0).sum()))
            comparisons[a+'_vs_'+b]=interval
        stats[label]=dict(rmse_yards={a:pooled_rmse(e[mask]) for a,e in errors.items()},rows=int(mask.sum()),games=len(np.unique(gid)),pairs=comparisons)
    allstats=stats['all'];comparisons=allstats['pairs']
    decision=(comparisons['history_vs_masked_native']['ci95_low_yards']>0 and comparisons['history_vs_ordinary_native']['improvement_yards']>0 and comparisons['history_vs_champion']['improvement_yards']>0)
    result=dict(scores=stats,champion_max_error_vs_archived_forecast_yards=float(max_delta),larger_confirmation_warranted=bool(decision),history_hits_absolute_045=allstats['rmse_yards']['history']<=.45,
                history_gains_at_least_005_vs_champion=comparisons['history_vs_champion']['improvement_yards']>=.005,raw_output_sha256=raw_hashes,forecast_sha256=sha(dest),
                archive_sha256=ARCHIVE_SHA,protocol_sha256=PROTOCOL,initial_sha256=CK,matched_fine_batches_sha256=fine_digests.pop(),game_sums_sha256=sha(HERE/'games.csv'),
                fit_receipts_sha256={a:sha(HERE/f'{a}_fit.json') for a in ARMS},scoring_source_sha256=sha(HERE/'score.py'),
                reload_score_wall_seconds=time.monotonic()-start,cpu_seconds=time.process_time(),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    write_json(HERE/'result.json',result);print(json.dumps(allstats,indent=2),flush=True)

if __name__=='__main__':score()
