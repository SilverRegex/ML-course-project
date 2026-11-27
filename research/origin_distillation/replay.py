"""Reload both EMA champions twice, predict from release alone, then score the saved keys."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
from importlib.metadata import version

import numpy as np
import pandas as pd
import torch

from paired import ARMS, HERE, KEYS, PROTOCOL, ROOT, RUNTIME, manifest, origins, plays_for, require
sys.path.insert(0,str(ROOT/'research/defender_control_variate'))
from score import predict
from analyze_leading import align_predictions, normalize_keys, paired_game_bootstrap, pooled_rmse, squared_errors
from diagnostics_routing import HUBER, SNAPSHOT, SNAPSHOT_HASH, checked_bytes, read_truth


def release_replay(plays,encoder,fit,fit_dir):
    models={}
    for arm in ARMS:
        path=fit_dir/(arm+'.pt');saved=torch.load(path,map_location='cpu',weights_only=True)
        require(origins.file_hash(path)==fit['arms'][arm]['checkpoint_sha256'] and saved['protocol_sha256']==PROTOCOL
                and saved['source_sha256']==origins.CHECKPOINT_SHA and saved['training_arm']==arm and saved['updates']==588,'Wrong final EMA')
        model=origins.ChampionModel().eval().requires_grad_(False);model.load_state_dict(saved['state_dict'],strict=True)
        models[arm]=model
    return normalize_keys(predict(models,encoder,plays),'release-only paired predictions')


def score(frame):
    snapshot=json.loads(checked_bytes(SNAPSHOT,SNAPSHOT_HASH));truth,raw_hashes=read_truth(snapshot)
    cols=KEYS+['week','player_role','play_direction']
    require(frame[cols].equals(truth[cols]),'Raw weekly requests, role or direction mismatch')
    native=origins.REPLAY
    require(origins.file_hash(native)==origins.REPLAY_SHA==snapshot['jobs'][HUBER]['prediction_sha256'],'Wrong original champion')
    direct,_,max_label=align_predictions(truth,pd.read_parquet(native),'source')
    require(max_label==0,'Source labels differ from raw labels')
    y=truth[['x','y']].to_numpy();pred={'champion':direct,**{a:frame[[a+'_x',a+'_y']].to_numpy() for a in ARMS}}
    errors={a:squared_errors(x-y) for a,x in pred.items()}
    require(abs(pooled_rmse(errors['champion'])-.47903334227097266)<1e-12,'Wrong native score')
    d=truth.player_role.eq('Defensive Coverage').to_numpy();late=truth.frame_id.gt(10).to_numpy()
    masks=dict(all=np.ones(len(truth),bool),defenders=d,receivers=~d,first_second=~late,after_one_second=late,
               defenders_first_second=d&~late,defenders_after_one_second=d&late,receivers_first_second=~d&~late,receivers_after_one_second=~d&late)
    scores={k:dict(rows=int(m.sum()),rmse_yards={a:pooled_rmse(v[m]) for a,v in errors.items()}) for k,m in masks.items()}
    game=pd.DataFrame({'game_id':truth.game_id,'rows':1,**errors}).groupby('game_id').sum();pairs={}
    for a,c in ((ARMS[1],ARMS[0]),(ARMS[0],'champion'),(ARMS[1],'champion')):
        ci=paired_game_bootstrap(errors[a],errors[c],truth.game_id,resamples=2000,seed=0);delta=game[c]-game[a]
        pairs[a+'_vs_'+c]=dict(ci,wins=int((delta>0).sum()),ties=int((delta==0).sum()),losses=int((delta<0).sum()))
    return scores,pairs,raw_hashes,game.rename(columns={a:a+'_sse' for a in errors})


def main(fit_dir,output):
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU only')
    output.mkdir(parents=True,exist_ok=False);record=manifest();fit=json.loads((fit_dir/'fit.json').read_bytes())
    require(fit['protocol_sha256']==PROTOCOL and all(origins.file_hash(ROOT/k)==v for k,v in fit['code_sha256'].items()),'Fit source identity differs')
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);start=time.monotonic()
    plays,encoder=plays_for('validation',record,origins.load_checkpoint(origins.CHECKPOINT))
    require({p.week for p in plays}=={17,18} and len(plays)==1559,'Development roster mismatch')
    prep=time.monotonic()-start;seconds=[]
    path=output/'forecasts.parquet'
    for i in range(2):
        t=time.monotonic();frame=release_replay(plays,encoder,fit,fit_dir);seconds.append(time.monotonic()-t)
        if i==0:frame.to_parquet(path,index=False)
        else:pd.testing.assert_frame_equal(pd.read_parquet(path),frame,check_exact=True)
        print(f'Finished release-only replay {i+1}/2 in {seconds[-1]:.1f}s, {len(frame)} rows',flush=True)
    scores,pairs,hashes,games=score(pd.read_parquet(path));games.to_csv(output/'games.csv',float_format='%.17g')
    r=dict(protocol_sha256=PROTOCOL,training=fit,scores=scores,paired_game_gains=pairs,dev=dict(plays=len(plays),games=len(games),rows=len(frame)),
           target_rmse_yards=.45,bitwise_reload_replays=True,development_preparation_seconds=prep,two_arm_replay_seconds=seconds,
           raw_sha256=hashes,champion_prediction_sha256=origins.REPLAY_SHA,forecast_sha256=origins.file_hash(path),
           games_sha256=origins.file_hash(output/'games.csv'),replay_source_sha256=origins.file_hash(Path(__file__)),
           release_predict_source_sha256=origins.file_hash(ROOT/'research/defender_control_variate/score.py'),
           score_source_sha256={k:origins.file_hash(ROOT/k) for k in ['scripts/analyze_leading.py','research/role_priority/diagnostics_routing.py']},
           dependencies={k:version(k) for k in ['torch','numpy','pandas','pyarrow']},python=sys.version.split()[0])
    (output/'result.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n');print(json.dumps({'scores':scores['all'],'paired':pairs}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fit',type=Path,default=RUNTIME/'fit');p.add_argument('--output',type=Path,default=RUNTIME/'evaluation')
    a=p.parse_args();main(a.fit,a.output)
