"""Reload the two fixed EMA decoder heads; score original development coordinates."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

from prepare import HERE, PROTOCOL, ROOT, RUNTIME, manifest, origins, require, setup, sha
from paired import plays_for
sys.path.insert(0,str(HERE.parent/'defender_control_variate'))
from score import predict
from analyze_leading import KEYS, normalize_keys, paired_game_bootstrap, pooled_rmse, squared_errors
from diagnostics_routing import SNAPSHOT, SNAPSHOT_HASH, checked_bytes, read_truth


def main():
    setup();start=time.monotonic();cpu=time.process_time();record=manifest();ck=origins.load_checkpoint(origins.CHECKPOINT)
    prep=json.loads((RUNTIME/'preparation.json').read_bytes());fits={};models={}
    for name in ['constant','learned']:
        folder=RUNTIME/name
        fit=json.loads((folder/'fit.json').read_bytes());path=folder/'final_ema.pt'
        require(sha(path)==fit['checkpoint_sha256'] and fit['protocol_sha256']==PROTOCOL and
                fit['training_state_sha256']==prep['training_state_sha256'] and sha(folder/'weight_trace.json')==fit['weight_trace_sha256'],
                'Fitted EMA or training history identity mismatch')
        state=torch.load(path,weights_only=True,map_location='cpu')
        require(state['arm']==name and state['protocol_sha256']==PROTOCOL and state['updates']==fit['updates'] and
                state['source_sha256']==origins.CHECKPOINT_SHA and set(state['decoder_state'])==set(fit['changed_tensors']),
                'Invalid fixed decoder state')
        model=origins.ChampionModel().eval().requires_grad_(False)
        model.load_state_dict({**ck['state_dict'],**state['decoder_state']},strict=True);models[name]=model;fits[name]=fit
    for key in ['updates','changed_tensors','trainable_parameters','group_rows']:
        require(fits['constant'][key]==fits['learned'][key], 'Unmatched fit budget or exposure')
    for a,b in zip(fits['constant']['epochs'],fits['learned']['epochs'],strict=True):
        require(all(a[k]==b[k] for k in ['inner_order_sha256','outer_order_sha256','feedback_rows','group_rows']),
                'Unmatched inner/outer exposures')
    require(all(v==1 for v in fits['constant']['exposure_weighted_mean_weights']), 'Constant baseline changed')
    plays,encoder=plays_for('validation',record,ck)
    require(len(plays)==1559 and {p.week for p in plays}=={17,18},'Unexpected development split')
    frame=normalize_keys(predict(models,encoder,plays),'fixed decoder replay')
    truth,raw_hashes=read_truth(json.loads(checked_bytes(SNAPSHOT,SNAPSHOT_HASH)))
    meta=KEYS+['week','player_role','play_direction']
    require(len(truth)==62758 and truth.game_id.nunique()==32 and frame[meta].equals(truth[meta]),'Raw keys/role/labels alignment failed')
    require(sha(origins.REPLAY)==origins.REPLAY_SHA,'Baseline forecast changed')
    baseline=normalize_keys(pd.read_parquet(origins.REPLAY),'frozen original')
    require(baseline[KEYS].equals(truth[KEYS]) and np.array_equal(baseline[['x','y']],truth[['x','y']]),'Base rows or labels differ')
    frame[['source_x','source_y']]=baseline[['pred_x','pred_y']].to_numpy()
    frame[['x','y']]=truth[['x','y']].to_numpy()
    errors={k:squared_errors(frame[[k+'_x',k+'_y']].to_numpy()-truth[['x','y']].to_numpy()) for k in ['learned','constant','source']}
    scores={k:{a:pooled_rmse(err[sel]) for a,err in errors.items()} for k,sel in
            [('all',np.ones(len(frame),bool)),('week17',truth.week.eq(17)),('week18',truth.week.eq(18)),
             ('late_defender',truth.frame_id.gt(10)&truth.player_role.eq('Defensive Coverage')),('receiver',truth.player_role.eq('Targeted Receiver'))]}
    games=pd.DataFrame(dict(game_id=truth.game_id,week=truth.week,n=1,**errors)).groupby(['game_id','week']).sum()
    pairs={}
    for a,b in [('learned','constant'),('learned','source'),('constant','source')]:
        diff=games[b]-games[a];pairs[a+'_vs_'+b]=dict(paired_game_bootstrap(errors[a],errors[b],truth.game_id,resamples=2000,seed=0),
                                                   wins=int((diff>0).sum()),ties=int((diff==0).sum()),losses=int((diff<0).sum()))
    dest=RUNTIME/'evaluation';dest.mkdir(exist_ok=False)
    games.to_csv(dest/'games.csv',float_format='%.17g');frame.to_parquet(dest/'forecasts.parquet',index=False)
    report=dict(protocol_sha256=PROTOCOL,source_checkpoint_sha256=origins.CHECKPOINT_SHA,split=json.loads((RUNTIME/'split.json').read_bytes()),
                preparation=prep,fits=fits,scores=scores,paired_gains=pairs,development_rows=len(frame),development_games=32,
                practical_gain_yards=.005,practical_gain_vs_constant=pairs['learned_vs_constant']['improvement_yards']>=.005,
                meets_confirmation_screen=pairs['learned_vs_constant']['ci95_low_yards']>0 and scores['all']['learned']<scores['all']['source'],
                forecasts_sha256=sha(dest/'forecasts.parquet'),games_sha256=sha(dest/'games.csv'),
                raw_sha256=raw_hashes,common_source_forecast_sha256=origins.REPLAY_SHA,
                replay_sha256=sha(Path(__file__)),replay_wall_seconds=time.monotonic()-start,replay_cpu_seconds=time.process_time()-cpu)
    (dest/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(json.dumps(dict(scores=scores,paired=pairs)),flush=True)


if __name__=='__main__':main()
