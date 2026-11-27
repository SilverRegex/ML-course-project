"""Verify matched physical examples and independently score unchanged raw development requests."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];RUN=ROOT/'runtime/flight_dilation'
sys.path.insert(0,str(ROOT/'scripts'))
from analyze_leading import (KEYS,align_predictions,load_truth,paired_game_bootstrap,
                             pooled_rmse,squared_errors)


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def verify_fits():
    audit=json.loads((HERE/'audit.json').read_bytes()); main_receipts=[]; fits={}
    for arm in ('real','dilated'):
        out=RUN/arm;record=json.loads((out/'result.json').read_bytes());fits[arm]=record
        for name,expected in record['dependencies'].items():
            if sha(ROOT/name)!=expected:raise ValueError(f'Fit source changed {name}')
        if (sha(out/'model.pt')!=record['model_sha256'] or sha(out/'predictions.parquet')!=record['prediction_sha256']
                or record['eligible_play_digest']!=audit['eligible_play_digest'] or record['updates']!=588 or record['arm']!=arm):
            raise ValueError(f'Incomplete {arm} fit or pool mismatch')
        shared=[]
        for observed,expected in zip(record['training'],audit['scheduled'],strict=True):
            for k in ('epoch','extra_design','supplemental_draws','unique_supplemental_plays'):
                if observed[k]!=expected[k]:raise ValueError(f'Draw schedule mismatch on {k}')
            if observed['extra_rows']!=expected[f'{arm}_rows']:raise ValueError('Incorrect supplemental supervision mask')
            shared.append({k:v for k,v in observed.items() if k!='extra_rows'})
        main_receipts.append(shared)
    if main_receipts[0]!=main_receipts[1]:raise ValueError('Physical play or augmentation schedule differs between arms')
    for name in ('source_sha256','eligible','changes','normalization_sha256','cache_sha256','original_target_hashes','dependencies'):
        if fits['real'][name]!=fits['dilated'][name]:raise ValueError(f'Unmatched arms on {name}')
    return fits


def compare():
    fits=verify_fits();truth,provenance=load_truth(ROOT/'data/cache/leading_reference/data.pkl')
    if set(truth.week)!={17,18} or len(truth)!=62758 or truth.game_id.nunique()!=32:raise ValueError('Unexpected validation universe')
    archive=ROOT/'runtime/discovery_slices/champion_temporal_huber/evaluation/final_predictions.parquet'
    if sha(archive)!='77b1aaec7ef4a8a741517faaf5acd4093fa3b0b7b38f5a4de244953bf6941bae':raise ValueError('Checkpoint forecast archive differs')
    trk=truth.groupby(KEYS[:3],sort=False).frame_id;horizons=trk.transform('max').to_numpy()
    if not np.array_equal(horizons,trk.transform('size')):raise ValueError('Gapped validation request')
    is_def=truth.player_role.eq('Defensive Coverage').to_numpy();step=truth.frame_id.to_numpy()
    selections={'all':np.ones(len(truth),bool),'long_flights':horizons>=15,'defenders':is_def,'late_defenders':is_def&(step>10),
                'receivers':truth.player_role.eq('Targeted Receiver').to_numpy(),'week17':truth.week.eq(17).to_numpy(),'week18':truth.week.eq(18).to_numpy()}
    err={}
    for arm,path in [('champion',archive),*((a,RUN/a/'predictions.parquet') for a in fits)]:
        _,resid,_=align_predictions(truth,pd.read_parquet(path),arm);err[arm]=squared_errors(resid)
        if arm in fits and abs(pooled_rmse(err[arm])-fits[arm]['rmse'])>1e-12:raise ValueError('Raw score disagrees with reload result')
    game_ss=pd.DataFrame(err).assign(game_id=truth.game_id,rows=1).groupby('game_id').sum();game_ss.to_csv(HERE/'games.csv',float_format='%.17g')
    results={}
    for which,mask in selections.items():
        games=truth.game_id.to_numpy()[mask]; pairs={}
        for a,b in [('dilated','real'),('dilated','champion'),('real','champion')]:
            val=paired_game_bootstrap(err[a][mask],err[b][mask],games,resamples=2000,seed=0)
            gains=pd.Series(err[b][mask]-err[a][mask]).groupby(games).sum()
            pairs[a+'_vs_'+b]={**val,'games_won':int((gains>0).sum()),'games_lost':int((gains<0).sum())}
        results[which]=dict(rows=int(mask.sum()),rmse_yards={a:pooled_rmse(e[mask]) for a,e in err.items()},pairs=pairs)
    primary=results['all'];pair=primary['pairs']['dilated_vs_real'];hit=primary['rmse_yards']['dilated']<=.45
    record=dict(rows=len(truth),plays=truth[KEYS[:2]].drop_duplicates().shape[0],games=truth.game_id.nunique(),scores=results,
                target_045_reached=bool(hit),follow_up=bool(pair['ci95_low_yards']>0 and primary['pairs']['dilated_vs_champion']['improvement_yards']>0),
                exposure={arm:{'updates':rec['updates'],'trainable_parameters':rec['trainable_parameters'],'parameters':rec['total_parameters'],
                    'main_play_exposures':3*12544,'main_player_frames':sum(x['main_rows'] for x in rec['training']),
                    'supplemental_play_exposures':sum(x['supplemental_draws'] for x in rec['training']),
                    'supplemental_player_frames':sum(x['extra_rows'] for x in rec['training']),'seconds_from_optimizer_setup_through_replay':rec['seconds']} for arm,rec in fits.items()},
                raw_target_files=provenance['raw_target_files'],champion_prediction_sha256=sha(archive),
                fit_receipts_sha256={a:sha(RUN/a/'result.json') for a in fits},protocol_sha256=sha(HERE/'protocol.md'),
                audit_sha256=sha(HERE/'audit.json'),scoring_source_sha256=sha(Path(__file__)),game_sums_sha256=sha(HERE/'games.csv'))
    (HERE/'result.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n');print(json.dumps(primary,indent=2),flush=True)


if __name__=='__main__':compare()
