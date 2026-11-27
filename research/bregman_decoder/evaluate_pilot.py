"""Score the sealed release forecasts against original weekly data, clustered by game."""
import argparse
import json
from importlib.metadata import version
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from fit import HERE, PROTOCOL, ROOT, RUNTIME, cpu, require, sha, verified, write_json
from analyze_leading import KEYS, align_predictions, paired_game_bootstrap, pooled_rmse, squared_errors
from diagnostics_routing import HUBER, SNAPSHOT, SNAPSHOT_HASH, checked_bytes, read_truth


def score(fit_dir, release, output):
    cpu();verified(HERE/'protocol.md',PROTOCOL)
    receipt=json.loads((release/'sealed.json').read_bytes());verified(release/'forecasts.parquet',receipt['forecasts_sha256'])
    fit=json.loads(verified(fit_dir/'fit.json',receipt['fit_sha256']).read_bytes());require(receipt['protocol_sha256']==fit['protocol_sha256']==PROTOCOL and len(receipt['blocked_reads'])==5,'Invalid sealed replay')
    sanity=json.loads(verified(fit_dir/'sanity.json',fit['sanity_sha256']).read_bytes());f=pd.read_parquet(release/'forecasts.parquet')
    snapshot=json.loads(checked_bytes(SNAPSHOT,SNAPSHOT_HASH));raw,hashes=read_truth(snapshot)
    cols=KEYS+['player_role','play_direction','week'];require(f[cols].equals(raw[cols]) and len(f)==62758,'Raw labels, requests or roles disagree')
    native=ROOT/'runtime/discovery_slices'/HUBER/'evaluation/final_predictions.parquet'
    archived,_,label_delta=align_predictions(raw,pd.read_parquet(verified(native,snapshot['jobs'][HUBER]['prediction_sha256'])),'original champion')
    delta=float(np.abs(f[['native_x','native_y']].to_numpy()-archived).max());require(delta<2e-4 and label_delta==0.,'Original champion replay differs')
    truth=raw[['x','y']].to_numpy();means={a:f[[a+'_x',a+'_y']].to_numpy() for a in ['mse','bregman','native']}
    errors={a:squared_errors(xy-truth) for a,xy in means.items()};require(abs(pooled_rmse(errors['native'])-snapshot['jobs'][HUBER]['fixed_pass_rmse_yards'])<2e-6,'Original score mismatch')
    d=raw.player_role.eq('Defensive Coverage').to_numpy();late=raw.frame_id.gt(10).to_numpy()
    masks=dict(all=np.ones(len(raw),bool),defenders=d,receivers=~d,after_one_second=late,first_second=~late,
               late_defenders=d&late,early_defenders=d&~late,late_receivers=~d&late,early_receivers=~d&~late)
    scores={k:dict(rows=int(m.sum()),rmse_yards={a:pooled_rmse(v[m]) for a,v in errors.items()}) for k,m in masks.items()}
    game=pd.DataFrame({'game_id':raw.game_id,'rows':1,**errors}).groupby('game_id').sum();pairs={}
    for a,b in [('bregman','mse'),('bregman','native'),('mse','native')]:
        ci=paired_game_bootstrap(errors[a],errors[b],raw.game_id,resamples=2000,seed=0);gain=game[b]-game[a]
        pairs[a+'_vs_'+b]=dict(ci,wins=int(gain.gt(0).sum()),ties=int(gain.eq(0).sum()),losses=int(gain.lt(0).sum()))
    output.mkdir(parents=True,exist_ok=False);game.rename(columns={k:k+'_sse' for k in errors}).to_csv(output/'games.csv',float_format='%.17g')
    record=dict(protocol_sha256=PROTOCOL,training=fit,gradient_diagnostics=sanity,release_receipt=receipt,raw_sha256=hashes,
                scores=scores,paired_game_gains=pairs,native_replay_max_abs_delta_yards=delta,dev=dict(rows=len(raw),plays=len(raw[KEYS[:2]].drop_duplicates()),games=len(game)),
                goal_yards=.45,practical_gain_yards=.005,score_script_sha256=sha(Path(__file__)),game_totals_sha256=sha(output/'games.csv'),
                extra_dependencies={p:sha(ROOT/p) for p in ['research/episodic_release_adapter/predict.py','research/origin_innovation/extract.py',
                                 'research/defender_control_variate/score.py','research/role_priority/diagnostics_routing.py','scripts/analyze_leading.py','src/nfl_reference_predict.py']},
                software={k:version(k) for k in ['torch','numpy','pandas','pyarrow']},python=sys.version.split()[0])
    write_json(output/'result.json',record);print(json.dumps(dict(all=scores['all'],late_defenders=scores['late_defenders'],paired=pairs)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fit',type=Path,default=RUNTIME/'fit');p.add_argument('--release',type=Path,default=RUNTIME/'release');p.add_argument('--output',type=Path,default=RUNTIME/'evaluation');a=p.parse_args();score(a.fit,a.release,a.output)
