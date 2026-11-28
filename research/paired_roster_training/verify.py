"""Independent one-play CPU inference and game-level resampling, without using any packed inputs."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch.nn import functional

from prepare import HERE,ROOT,KEY,load_models,rd,check,dump,sha,read
from research.context_suffix.run import gaussian

ARMS=('motion_norm','full_gram')


@torch.inference_mode()
def predict(root,week,group,files,heads):
    torch.set_num_threads(1);model,norm=gaussian();corridor,energy=load_models(0);gates={arm:rd.serving.load_pinned(root/arm/'head.pt',heads[arm]) for arm in ARMS}
    obs=rd.raw_table('input',week,group,files);chunks=[]
    for (game,play_id),frame in obs.groupby(KEY[:2],sort=False):
        targets=frame.loc[frame.player_to_predict].drop_duplicates('nfl_id');count=len(targets);horizon=int(targets.num_frames_output.iloc[0]);steps=np.arange(1,horizon+1)
        request=pd.DataFrame(dict(game_id=game,play_id=play_id,nfl_id=np.repeat(targets.nfl_id,horizon).to_numpy(),frame_id=np.tile(steps,count))).iloc[::-1].reset_index(drop=True)
        play=rd.serving.parse_play(request,frame);sign=-1 if play.left else 1;record,=rd.integrated_batch(corridor,[(game,play_id,play)],week)
        mean=model(rd.serving.encode(play,norm))['mean'][0,:count,:horizon].double().numpy();fixed=play.release[:count,None,:]+sign*(mean*corridor.std+corridor.mean)
        offset,logits,_=energy(torch.from_numpy(record.features)[None],torch.full((1,count),horizon));prior=logits[0].double().softmax(-1).numpy()
        role=record.native+sign*np.einsum('k,knhd->nhd',prior,offset[0].double().numpy());points=dict(gaussian=fixed,untouched=role)
        ticks=[min(5,horizon)-1,min(12,horizon)-1,horizon-1];feature=np.hstack((record.features,(play.roles[:count]=='Targeted Receiver')[:,None],
            (sign*(fixed[:,ticks]-role[:,ticks])).reshape(count,6))).astype('float32');u=steps/horizon
        for arm,gate in gates.items():
            weight=gate['state'];z=(torch.from_numpy(feature)-gate['mean'])/gate['scale'];hidden=functional.silu(z@weight['net.0.weight'].T+weight['net.0.bias'])
            velocity=(hidden@weight['net.2.weight'].T+weight['net.2.bias']).tanh().numpy().astype('float64').reshape(count,3,2)
            blended=velocity[:,0,None]*(1-u[:,None])**2+velocity[:,1,None]*(2*u*(1-u))[:,None]+velocity[:,2,None]*u[:,None]**2
            points[arm]=role+sign*(steps[:,None]/10)*blended
        for name in ('untouched',*ARMS):points['pair_'+name]=(fixed+points[name])/2
        for name,point in points.items():request[[name+'_x',name+'_y']]=point.reshape(-1,2)[play.take]
        chunks.append(request.assign(week=week,role=np.repeat(play.roles[:count],horizon)[play.take],players=count))
    return pd.concat(chunks,ignore_index=True)


def verify(root):
    check(os.environ['CUDA_VISIBLE_DEVICES']=='','No GPU replay');start=time.monotonic();score=read(root/'score/result.json');seal=read(root/'seal.json');torch.set_num_threads(1)
    check(sha(HERE/'protocol.md')==score['protocol']==seal['protocol'] and sha(root/'seal.json')==score['seal'] and sha(root/'score/games.csv')==score['games_sha256'] and
        sha(root/'forecasts.parquet')==seal['forecasts'],'Changed sealed result');roster,files=rd.roster('validation');chunks=[]
    with ProcessPoolExecutor(16,mp_context=multiprocessing.get_context('fork')) as pool:
        jobs=[pool.submit(predict,root,int(week),group.iloc[shard::8],files,seal['heads']) for week,group in roster.groupby('week') for shard in range(8)]
        for job in as_completed(jobs):chunks.append(job.result());print(f'{len(chunks)}/16 shards, {sum(map(len,chunks))} raw request rows',flush=True)
    forecast=pd.concat(chunks,ignore_index=True).sort_values(KEY,ignore_index=True);sealed=pd.read_parquet(root/'forecasts.parquet');labels=[]
    for week in (17,18):
        path=f'data/raw/train/output_2023_w{week}.csv';check(sha(ROOT/path)==files[path]==score['raw_sha256'][path],'Different raw labels')
        labels.append(pd.read_csv(ROOT/path,usecols=KEY+['x','y'],float_precision='round_trip'))
    truth=pd.concat(labels,ignore_index=True).sort_values(KEY,ignore_index=True);check(truth[KEY].equals(forecast[KEY]) and sealed[KEY].equals(forecast[KEY]) and
        not forecast.duplicated(KEY).any() and (len(truth),truth.groupby(KEY[:2]).ngroups,truth.game_id.nunique())==(62758,1559,32),'Invalid key coverage')
    labels=truth[['x','y']].to_numpy();diff={};errors={};names=score['scores']['all']['rmse_yards'].keys()
    for name in names:
        xy=[name+'_x',name+'_y'];actual=forecast[xy].to_numpy();diff[name]=float(abs(actual-sealed[xy].to_numpy()).max());errors[name]=np.square(actual-labels).sum(1)
    check(max(diff.values())<.0002,'Independent full-key one-play inference differs');errors=pd.DataFrame(errors);games=pd.read_csv(root/'score/games.csv');ngames=0;ninterval=0;dm=0.;dg=0.;di=0.
    masks=dict(all=np.ones(len(truth),bool),week17=forecast.week==17,week18=forecast.week==18,receivers=forecast.role=='Targeted Receiver',defenders=forecast.role=='Defensive Coverage',
        late_defenders=(forecast.role=='Defensive Coverage')&(forecast.frame_id>10),single_request=forecast.players==1,multi_request=forecast.players>1)
    for scope,ok in masks.items():
        expected=score['scores'][scope];check(expected['rows']==int(ok.sum()),'Wrong scope')
        if not ok.any():continue
        game=errors[ok].assign(game=truth.game_id[ok],rows=1).groupby('game').sum();archived=games[games.scope==scope].set_index('game_id');check(np.array_equal(game.index,archived.index) and
            np.array_equal(game.rows,archived.rows) and len(game)==expected['games'],'Wrong game aggregation');ngames+=len(game)
        draws=np.random.default_rng(0).choice(len(game),(2000,len(game)),replace=True);denominator=2*game.rows.to_numpy()[draws].sum(1);resampled={}
        for name in names:
            actual=game[name].to_numpy();counts=game.rows.to_numpy();dg=max(dg,float(np.abs(np.sqrt(actual/(2*counts))-np.sqrt(archived[name].to_numpy()/(2*counts))).max()))
            dm=max(dm,abs(np.sqrt(actual.sum()/(2*counts.sum()))-expected['rmse_yards'][name]));resampled[name]=np.sqrt(actual[draws].sum(1)/denominator)
        for key,stats in expected['paired'].items():
            candidate,reference=key.split('_vs_');quantiles=np.percentile(resampled[reference]-resampled[candidate],[2.5,97.5]);di=max(di,float(abs(quantiles-[stats['ci95_low_yards'],stats['ci95_high_yards']]).max()))
            check(int((game[candidate]<game[reference]).sum())==stats['wins'],'Different game wins');ninterval+=1
    check(max(di,dg,dm)<.000002,'Independent RMSE or interval differs');result=dict(protocol=seal['protocol'],source=sha(HERE/'verify.py'),score=sha(root/'score/result.json'),
        rows=len(forecast),plays=1559,games=32,role_seed=0,forecast_count=len(names),intervals=ninterval,scope_game_groups=ngames,max_xy_yards=diff,
        max_game_rmse_delta_yards=dg,max_pooled_rmse_delta_yards=dm,max_interval_endpoint_delta_yards=di,elapsed_s=time.monotonic()-start)
    dump(root/'verification.json',result);print(result,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path);verify(parser.parse_args().root)
