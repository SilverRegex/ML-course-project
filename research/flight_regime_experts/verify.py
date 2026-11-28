"""Independently check native serving, all raw request keys, game totals and intervals."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as functional

from replay import ARMS, HERE, ROOT, check, dump, fits, rd, read, sha
from research.objective_transport.gateway import EqualMeanPredictor
from research.seed_objective_ensemble.replay import request


@torch.inference_mode()
def verify(root):
    check(root.resolve().is_relative_to(HERE),'Outputs must remain local'); torch.set_num_threads(2)
    model=EqualMeanPredictor(); fits(root); checkpoint={arm:torch.load(root/arm/'experts.pt',map_location='cpu',weights_only=True)['weights'] for arm in ARMS}
    result=read(root/'scored/result.json'); seal=read(root/'replay/seal.json'); keys=rd.KEYS
    check(sha(root/'replay/forecasts.parquet')==seal['forecast_sha256'] and sha(root/'scored/games.csv')==result['games_sha256'] and
          sha(root/'replay/seal.json')==result['seal_sha256'] and sha(HERE/'score.py')==result['score_sha256'],'Changed inputs')
    table=pd.read_parquet(root/'replay/forecasts.parquet').set_index(keys,verify_integrity=True).sort_index()
    checks={name:0. for name in ['role_energy','original',*ARMS]}; rng=np.random.default_rng(20261128)
    raw_parts=[]; selected_plays=selected_rows=0
    for week in (17,18):
        history_path=f'data/raw/train/input_2023_w{week}.csv'; target_path=f'data/raw/train/output_2023_w{week}.csv'
        for rel in (history_path,target_path): check(sha(ROOT/rel)==result['raw_sha256'][rel],'Changed raw weekly data')
        history=pd.read_csv(ROOT/history_path,usecols=rd.serving.HISTORY); target=pd.read_csv(ROOT/target_path,float_precision='round_trip')
        requested=history.loc[history.player_to_predict,keys[:3]+['num_frames_output','player_role']].drop_duplicates()
        raw_parts.append(target.merge(requested,on=keys[:3],validate='many_to_one').assign(week=week))
        metadata=requested[keys[:2]+['num_frames_output']].drop_duplicates().sort_values(keys[:2]); lookup=history.groupby(keys[:2]).indices
        for _,plays in metadata.groupby(['game_id',metadata.num_frames_output.gt(15)]):
            row=plays.iloc[0]; game,play_id=map(int,(row.game_id,row.play_id)); obs=history.iloc[lookup[game,play_id]]
            req,obs=request(game,play_id,obs,rng); play=rd.serving.parse_play(req,obs); inputs=rd.serving.encode(play,model.norm)
            saved=table.loc[pd.MultiIndex.from_frame(req[keys])]; points={'role_energy':model.integrated.predict(req,obs).to_numpy()}
            for arm in ('original',*ARMS):
                def transform(module,arguments,states):
                    weights=checkpoint[arm]; branch=[]
                    for index in (0,1):
                        name=f'experts.{index}.'
                        hidden=functional.conv1d(states,weights[name+'0.weight'],weights[name+'0.bias'],padding=1)
                        branch.append(functional.conv1d(functional.silu(hidden),weights[name+'2.weight'],weights[name+'2.bias']))
                    ratio=1/(1+np.exp(-(play.horizon-15)/3)) if arm=='routed' else .5
                    return states+branch[0]*(1-ratio)+branch[1]*ratio
                hook=model.gaussian.head.model.register_forward_hook(transform) if arm!='original' else None
                try: displacement=model.gaussian(inputs)['mean'][0,:play.targets,:play.horizon].double().numpy()
                finally:
                    if hook: hook.remove()
                physical=play.release[:play.targets,None]+(-1 if play.left else 1)*(displacement*model.integrated.corridor.std+model.integrated.corridor.mean)
                points[arm]=physical.reshape(-1,2)[play.take]
            for name,value in points.items():
                checks[name]=max(checks[name],float(np.max(np.abs(value-saved[[name+'_x',name+'_y']].to_numpy()))))
            selected_plays+=1; selected_rows+=len(req)
    check(selected_plays==64 and max(checks.values())<=.0002,'Independent one-play reloaded inference differs')
    raw=pd.concat(raw_parts).set_index(keys,verify_integrity=True).sort_index(); check(raw.index.equals(table.index) and
        np.array_equal(raw.week,table.week) and np.array_equal(raw.num_frames_output,table.horizon),'Wrong raw requests or horizon')
    player_frames=raw.index.get_level_values('frame_id').to_numpy(); games=raw.index.get_level_values('game_id').to_numpy()
    defender=(raw.player_role=='Defensive Coverage').to_numpy(); masks=dict(all=np.ones(len(raw),bool),week17=raw.week==17,
        week18=raw.week==18,receivers=~defender,defenders=defender,late_defenders=defender&(player_frames>10),
        short_flight=raw.num_frames_output<=15,long_flight=raw.num_frames_output>15)
    saved_games=pd.read_csv(root/'scored/games.csv'); labels=raw[['x','y']].to_numpy(); score_count=intervals=0; errors=[]; game_errors=[]
    for scope,mask in masks.items():
        stats=result['scores'][scope]; ids,inverse,count=np.unique(games[mask],return_inverse=True,return_counts=True)
        per_game=saved_games.loc[saved_games.scope==scope].set_index('game_id').loc[ids]; totals={}
        check(stats['rows']==int(mask.sum()) and np.array_equal(count,per_game.rows),'Wrong subset')
        draws=np.random.default_rng(0).choice(len(ids),(2000,len(ids))); denominator=2*count[draws].sum(axis=1)
        for name,value in stats['rmse_yards'].items():
            residual=table[[name+'_x',name+'_y']].to_numpy()[mask]-labels[mask]
            totals[name]=np.array([np.sum(np.square(residual[inverse==index])) for index in range(len(ids))]);score_count+=1
            errors.append(abs(value-np.sqrt(totals[name].sum()/(2*count.sum()))));game_errors.append(np.max(np.abs(per_game[name]-totals[name])))
        for pair,stored in stats['paired'].items():
            first,second=pair.split('_vs_'); compare=lambda sums:np.sqrt(sums[draws].sum(axis=1)/denominator)
            limits=np.percentile(compare(totals[second])-compare(totals[first]),[2.5,97.5]); intervals+=1
            errors.extend(abs(limits-[stored['ci95_low_yards'],stored['ci95_high_yards']]))
            errors.append(abs((np.sqrt(totals[second].sum())-np.sqrt(totals[first].sum()))/np.sqrt(2*count.sum())-stored['improvement_yards']))
            check(stored['wins']==int((totals[first]<totals[second]).sum()),'Wrong game wins')
    check(max(errors)<1e-12 and max(game_errors)<1e-8,'Mismatched score or intervals')
    receipt=dict(result_sha256=sha(root/'scored/result.json'),verify_sha256=sha(Path(__file__)),keys=len(raw),verified_scores=score_count,
                 verified_intervals=intervals,max_score_error_yards=max(errors),max_game_sse_error_yards2=max(game_errors),
                 shuffled_serving_rows=selected_rows,shuffled_serving_plays=selected_plays,cpu_max_abs_yards=checks)
    path=root/'verification.json'
    if path.exists(): check(read(path)==receipt,'Changed verification receipt')
    else: dump(path,receipt)
    print(receipt,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path);verify(parser.parse_args().root)
