"""Replay plain champion states from releases before loading raw development labels."""
import argparse
import io
import json
import os
from importlib.metadata import version
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

from train import CK, CONTROL, HERE, OBS, PROTOCOL, ROOT, RUNTIME, SOURCE, ChampionModel, load_inputs, norm, receipt, require, sha, write_json
sys.path.insert(0,str(ROOT/'research/origin_innovation'))
from extract import KEYS, SourceEncoder, make_plays, observation_fields
from analyze_leading import align_predictions, normalize_keys, paired_game_bootstrap, pooled_rmse, squared_errors
from diagnostics_routing import HUBER, SNAPSHOT, SNAPSHOT_HASH, checked_bytes, read_truth


@torch.inference_mode()
def predict(models,encoder,plays):
    records = []
    for start in range(0,len(plays),64):
        chunk = plays[start:start+64]
        inputs = encoder.inputs(chunk)
        require(set(inputs)==set(OBS),'Unexpected release-time model input')
        normalized = {n:model(inputs)['mean'].numpy() for n,model in models.items()}
        for idx,play in enumerate(chunk):
            n,h = len(play.ids),play.horizon
            side = -1. if play.direction=='left' else 1.
            row = dict(game_id=play.game,play_id=play.play,nfl_id=np.repeat(play.ids,h),frame_id=np.tile(np.arange(1,h+1),n),
                       week=play.week,player_role=np.repeat(play.roles,h),play_direction=play.direction)
            for name,values in normalized.items():
                xy = (play.prefix_xy[:,-1:, :] + side*(values[idx,:n,:h].astype(float)*encoder.std+encoder.mean)).reshape(-1,2)
                row[name+'_x'],row[name+'_y'] = xy.T
            records.append(pd.DataFrame(row))
    return pd.concat(records,ignore_index=True)


def replay(fit_dir,fit,output):
    ck = torch.load(SOURCE,map_location='cpu',weights_only=True)
    cache,contract = load_inputs(ROOT/'data/cache/leading_reference',ck['conditions'],norm)
    roster = cache['validation']
    only_obs = {key:observation_fields(cache['data'][key]) for key in roster.game_play_id}
    del cache
    encoder = SourceEncoder(contract)
    models = {}
    paths = {'adjusted':fit_dir/'adjusted.pt','control':CONTROL/'model.pt' if fit['exact_control'] else fit_dir/'control.pt'}
    for name,path in paths.items():
        require(sha(path)==fit[name+'_sha256'],'Wrong final state: '+name)
        payload = torch.load(path,map_location='cpu',weights_only=True)
        require(payload['source_sha256']==CK and payload['normalization']==contract,'Wrong checkpoint normalization/identity')
        model = ChampionModel().eval().requires_grad_(False)
        model.load_state_dict(payload['state_dict'],strict=True)
        models[name] = model
    manifest = {v['path']:v['sha256'] for v in ck['conditions']['cache_manifest']['dataset_files']}
    parts = []
    for w,group in roster.groupby('week'):
        path = f'data/raw/train/input_2023_w{w:02d}.csv'
        payload = checked_bytes(path,manifest[path])
        raw = pd.read_csv(io.BytesIO(payload),usecols=KEYS+['player_to_predict','player_role','play_direction','num_frames_output','x','y'])
        parts.append(predict(models,encoder,make_plays(raw,group,only_obs,w)))
    predictions = normalize_keys(pd.concat(parts,ignore_index=True),'release forecasts')
    require(len(predictions)==62758 and np.isfinite(predictions[['adjusted_x','adjusted_y','control_x','control_y']]).all().all(), 'Forecast coverage or finiteness')
    predictions.to_parquet(output/'forecasts.parquet',index=False)
    print('Release-only forecasts saved before raw scoring',sha(output/'forecasts.parquet'),flush=True)


def score(fit_dir,output):
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU only')
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True)
    output.mkdir(parents=True,exist_ok=False)
    ref = receipt()
    fit = json.loads((fit_dir/'fit.json').read_bytes())
    require(fit['protocol_sha256']==PROTOCOL and fit['script_sha256']==sha(HERE/'train.py') and fit['updates']==588,'Wrong fit')
    start = time.monotonic();replay(fit_dir,fit,output);elapsed = time.monotonic()-start
    f = pd.read_parquet(output/'forecasts.parquet')
    snapshot = json.loads(checked_bytes(SNAPSHOT,SNAPSHOT_HASH))
    truth,raw_hashes = read_truth(snapshot)
    require(f[KEYS+['week','player_role','play_direction']].equals(truth[KEYS+['week','player_role','play_direction']]), 'Raw forecast keys/roles mismatch')
    native = ROOT/'runtime/discovery_slices'/HUBER/'evaluation/final_predictions.parquet'
    require(sha(native)==snapshot['jobs'][HUBER]['prediction_sha256'],'Native predictions changed')
    base,_,label_delta = align_predictions(truth,pd.read_parquet(native),'champion')
    archived,_,delta = align_predictions(truth,pd.read_parquet(CONTROL/'predictions.parquet'),'archived true-release control')
    require(label_delta==delta==0,'Stored predictions have incorrect truth')
    reloaded_control = f[['control_x','control_y']].to_numpy()
    max_delta = float(np.abs(reloaded_control-archived).max())
    if fit['exact_control']:
        require(max_delta<=2e-4,'Independent control forecast does not match archive')
    forecasts = {'champion':base,'control':archived if fit['exact_control'] else reloaded_control,'adjusted':f[['adjusted_x','adjusted_y']].to_numpy()}
    actual = truth[['x','y']].to_numpy()
    errors = {n:squared_errors(xy-actual) for n,xy in forecasts.items()}
    require(abs(pooled_rmse(errors['champion'])-.47903334227097266)<1e-12 and abs(pooled_rmse(squared_errors(archived-actual))-ref['rmse_yards'])<1e-12,'Wrong source or control score')
    defender = truth.player_role.eq('Defensive Coverage').to_numpy()
    late = truth.frame_id.gt(10).to_numpy()
    masks = dict(all=np.ones(len(truth),bool),defenders=defender,receivers=~defender,first_second=~late,after_one_second=late,
                 defenders_first_second=defender&~late,defenders_after_one_second=defender&late,receivers_first_second=~defender&~late,receivers_after_one_second=~defender&late)
    scores = {s:dict(rows=int(mask.sum()),rmse_yards={n:pooled_rmse(v[mask]) for n,v in errors.items()}) for s,mask in masks.items()}
    games = pd.DataFrame(dict(game_id=truth.game_id,rows=1,**errors)).groupby('game_id').sum()
    games.rename(columns={k:k+'_sse' for k in errors}).to_csv(output/'games.csv',float_format='%.17g')
    pairs = {}
    for candidate,other in (('adjusted','control'),('adjusted','champion'),('control','champion')):
        interval = paired_game_bootstrap(errors[candidate],errors[other],truth.game_id,resamples=2000,seed=0)
        gain = games[other]-games[candidate]
        pairs[candidate+'_vs_'+other] = dict(interval,wins=int(gain.gt(0).sum()),ties=int(gain.eq(0).sum()),losses=int(gain.lt(0).sum()))
    result = dict(training=fit,scores=scores,paired_game_gains=pairs,raw_sha256=raw_hashes,dev=dict(rows=len(f),games=len(games),plays=len(f[KEYS[:2]].drop_duplicates())),
                  dev_release_only_replay_seconds_including_data_loading=elapsed,control_replay_max_delta_yards=max_delta,
                  control_forecasts_reused=fit['exact_control'],target_yards=.45,forecast_sha256=sha(output/'forecasts.parquet'),
                  control_archive_prediction_sha256=ref['prediction_sha256'],champion_prediction_sha256=sha(native),games_sha256=sha(output/'games.csv'),
                  script_sha256=sha(Path(__file__)),release_encoder_sha256=sha(ROOT/'research/origin_innovation/extract.py'),
                  software={n:version(n) for n in ('torch','numpy','pandas','pyarrow')},python=sys.version.split()[0])
    write_json(output/'result.json',result)
    print(json.dumps(dict(scores=scores['all'],paired=pairs)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fit',type=Path,default=RUNTIME/'fit');p.add_argument('--output',type=Path,default=RUNTIME/'evaluation')
    a=p.parse_args();score(a.fit,a.output)
