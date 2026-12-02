"""Verify final means from raw observations and compare the two registered seed pairs."""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from campaign import HERE, OPS, RELEASE, ROOT, SHA, launcher, read, require, write
sys.path.insert(0, str(RELEASE / 'src'))
import evaluate_discovery_final as raw_eval
from train_neural import set_seed
from analyze_leading import equal_blend, paired_game_bootstrap, pooled_rmse, squared_errors
from nfl_active_roster import ActiveRosterChampion
from cpu_gate import KEYS, raw_inputs, raw_replay, release_data


def observed_metadata(scenes, validation):
    players=[]
    for game, play_id, play in scenes:
        players.append(pd.DataFrame(dict(game_id=game,play_id=play_id,nfl_id=play.ids[:play.targets],player_role=play.roles[:play.targets])))
    players=pd.concat(players,ignore_index=True).merge(validation[['game_id','play_id','week']],on=KEYS[:2],validate='many_to_one')
    require(not players.duplicated(KEYS[:3]).any() and set(players.player_role)=={'Defensive Coverage','Targeted Receiver'},'Ambiguous roles')
    return players


def independently_predict(checkpoint, scenes, inputs):
    payload=torch.load(checkpoint,map_location='cpu',weights_only=True)
    conditions=payload['conditions']
    require(conditions['git_commit']==SHA and payload['model_kind']=='ema' and payload['epoch']==120,'Wrong final forecast source')
    for path in ('src/nfl_active_roster.py','src/nfl_champion.py'):
        require(conditions['source_sha256'][path]==launcher.digest(RELEASE/path),'Model bytes changed')
    set_seed(conditions['arguments']['seed'])
    model=ActiveRosterChampion(hidden_dim=payload['hidden_dim'],**payload['controls']).eval()
    model.load_state_dict(payload['state_dict'],strict=True)
    norm=conditions['normalization']
    mean,std=([norm[name][k] for k in ('dx','dy')] for name in ('target_mean','target_std'))
    batches=[]
    for start in range(0,len(scenes),64):
        selection=slice(start,start+64)
        batches.append(raw_replay(model,scenes[selection],{k:v[selection] for k,v in inputs.items()},mean,std))
    return pd.concat(batches,ignore_index=True).sort_values(KEYS,ignore_index=True)


def scores(frame, predictions, truth):
    errors={k:squared_errors(v-truth) for k,v in predictions.items()}
    scopes={'all':np.ones(len(frame),dtype=bool),'week17':frame.week==17,'week18':frame.week==18,
            'receiver':frame.player_role=='Targeted Receiver','defender':frame.player_role=='Defensive Coverage',
            'defender_after_1s':(frame.player_role=='Defensive Coverage')&(frame.frame_id>10)}
    results={}; tables=[]
    for scope,mask in scopes.items():
        groups=pd.DataFrame({'game_id':frame.game_id[mask].to_numpy(),'rows':1,**{k:v[mask] for k,v in errors.items()}}).groupby('game_id').sum()
        tables.append(groups.reset_index().assign(scope=scope))
        pairs={}
        for variant in ('seed0','seed1','pair'):
            a,b='packed_'+variant,'padded_'+variant
            pairs[variant]=dict(**paired_game_bootstrap(errors[a][mask],errors[b][mask],frame.game_id[mask],resamples=2000,seed=0),
                                games_won=int((groups[a]<groups[b]).sum()))
        results[scope]=dict(rows=int(mask.sum()),rmse_yards={k:pooled_rmse(v[mask]) for k,v in errors.items()},packed_gain_yards=pairs)
    return results,pd.concat(tables,ignore_index=True)


def compare():
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','Run comparison on CPU')
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    reports=read(HERE/'full_acceptance.json')
    validation,_=release_data.roster('validation')
    manifest=read(ROOT/'data/cache/leading_reference/manifest.json')
    norm=read(RELEASE/'research/discovery_20261127_normalization.json')
    scenes,inputs=raw_inputs(validation,manifest['dataset_files'],norm)
    players=observed_metadata(scenes,validation)
    coordinates={}; checks={}; keys=None
    for layout in ('padded','packed'):
        for seed in (0,1):
            name=f'{layout}_seed{seed}'
            job='active_roster_'+name
            run=OPS/'full/runs'/job
            accepted=reports[job]['evaluation']
            require(accepted['seed']==seed and accepted['controls']=={'layout':layout} and accepted['training_commit']==SHA and accepted['epoch']==120 and accepted['raw_target_rows']==62758,'Wrong member identity')
            replay=run/'evaluation/final_predictions.parquet'
            require(launcher.digest(replay)==accepted['prediction_sha256'] and launcher.digest(run/'final.pt')==accepted['checkpoint_sha256'],'Unsealed replay')
            expected=pd.read_parquet(replay,columns=KEYS+['pred_x','pred_y']).sort_values(KEYS,ignore_index=True)
            regenerated=independently_predict(run/'final.pt',scenes,inputs)
            require(expected[KEYS].equals(regenerated[KEYS]),'Original observation keys differ')
            if keys is None:
                keys=expected[KEYS].copy()
            require(len(keys)==62758 and not keys.duplicated().any() and keys.equals(expected[KEYS]),'Member roster mismatch')
            coords=expected[['pred_x','pred_y']].to_numpy(dtype=np.float64)
            delta=float(np.abs(coords-regenerated[['pred_x','pred_y']].to_numpy()).max())
            require(delta<2e-4,'Raw-input coordinate discrepancy exceeds tolerance')
            coordinates[name]=coords
            checks[name]=dict(max_abs_raw_input_coordinate_difference_yards=delta,checkpoint_sha256=accepted['checkpoint_sha256'],
                              replay_sha256=accepted['prediction_sha256'],raw_input_coordinates_sha256=hashlib.sha256(regenerated[['pred_x','pred_y']].to_numpy(dtype='<f8').tobytes()).hexdigest())
        coordinates[layout+'_pair']=equal_blend(coordinates[layout+'_seed0'],coordinates[layout+'_seed1'])
    meta=keys.merge(players,on=KEYS[:3],how='left',validate='many_to_one')
    require(meta[KEYS].equals(keys) and not meta.isna().any().any() and meta.game_id.nunique()==32,'Invalid original player metadata')
    for name,value in coordinates.items():
        meta[[name+'_x',name+'_y']]=value
    # Write and hash every point prediction before loading original weekly outcomes for the comparison.
    out=HERE/'comparison'
    out.mkdir(exist_ok=False)
    path=out/'forecasts.parquet';meta.to_parquet(path,index=False)
    write(out/'seal.json',dict(forecasts_sha256=launcher.digest(path),acceptance_sha256=launcher.digest(HERE/'full_acceptance.json'),members=checks))
    truth,hashes=raw_eval.read_raw(ROOT/'data/raw/train',validation,manifest['dataset_files'],False)
    require(meta[KEYS+['week']].equals(truth[KEYS+['week']]),'Original outcome roster differs')
    summaries,games=scores(meta,coordinates,truth[['x','y']].to_numpy())
    for name in checks:
        require(abs(summaries['all']['rmse_yards'][name]-reports['active_roster_'+name]['evaluation']['replay_rmse_yards'])<1e-12,'Replayed score differs')
    games.to_csv(out/'games.csv',index=False,float_format='%.17g')
    write(out/'result.json',dict(scores=summaries,goal_yards=.45,packed_gap_to_goal_yards=summaries['all']['rmse_yards']['packed_pair']-.45,
         raw_targets_sha256=hashes,seal_sha256=launcher.digest(out/'seal.json'),game_sums_sha256=launcher.digest(out/'games.csv'),
         scorer_sha256=launcher.digest(Path(__file__)),raw_input_sources={p:launcher.digest(ROOT/p) for p in ('research/active_roster_encoder/cpu_gate.py',
         'research/role_corridor_energy/release_data.py','research/role_corridor_serving/predictor.py')}))
    print(json.dumps(summaries['all'],indent=2))


if __name__=='__main__':
    compare()
