"""Replay raw one-play requests on CPU without the packed tensors or fitted forward method."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import multiprocessing
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as functional

from score import ARMS, KEY, NAMES, PROTO, ROOT, rd, read, xy
from research.objective_transport.gateway import EqualMeanPredictor


def correction(weights, decoder, token, valid, arm):
    project = lambda name, inputs: functional.linear(inputs,weights[name+'.weight'],weights[name+'.bias'])
    if arm == 'repeat_final':
        token = torch.repeat_interleave(token[:, -1:], 6, dim=1)
    token = functional.layer_norm(token,(640,)); query_state = functional.layer_norm(decoder,(32,))
    lag = weights['lag']; keys = project('key',token)*(1+.25*lag)+lag; values=project('value',token)*(1+.25*lag)+lag
    readout = functional.scaled_dot_product_attention(project('query',query_state)[:,None], keys[:,None],
                values[:,None], attn_mask=valid[None,None,None])[:,0]
    return project('correction',functional.silu(project('hidden',torch.cat((query_state,readout),-1))))


@torch.inference_mode()
def replay_chunk(root, week, roster, hashes, weights):
    torch.set_num_threads(1)
    pair = EqualMeanPredictor(); parent = pair.gaussian
    load = {arm:rd.serving.load_pinned(root/arm/'adapter.pt',weights[arm])['state_dict'] for arm in ARMS}
    raw = rd.raw_table('input',week,roster,hashes); rows = []; short = 0
    for (game, play_id), obs in raw.groupby(KEY[:2],sort=False):
        meta = obs[obs.player_to_predict].drop_duplicates('nfl_id'); ids = meta.nfl_id.to_numpy()
        horizon = int(meta.num_frames_output.iloc[0]); count=len(ids)
        req = pd.DataFrame(dict(game_id=game,play_id=play_id,nfl_id=np.repeat(ids,horizon),
                                frame_id=np.tile(np.arange(1,horizon+1),count))).iloc[::-1].reset_index(drop=True)
        play=rd.serving.parse_play(req,obs); inputs=rd.serving.encode(play,pair.norm)
        token=parent.sequence_stem(inputs['dynamic'][0].transpose(1,2)); static=parent.feature_stem(inputs['static'][0,:, :,None])
        merged=parent.merge_layer(torch.cat((token[:,:,-1:],static),1))[...,0][None]
        context=parent.encoder(merged,key_padding_mask=~inputs['player_mask'])[0,:count]
        state=parent.head.model(parent.pred_sequence_layer(context[...,None]).reshape(count,32,48))
        normalized=parent.head.head_mu(state).transpose(1,2)[:,:horizon].double().numpy()
        location=play.release[:count,None]; sign=-1 if play.left else 1
        displacement=normalized*pair.integrated.corridor.std+pair.integrated.corridor.mean
        base=location+sign*displacement; earliest_valid=inputs['history_mask'][0,-6:]; short+=int(not earliest_valid.all())
        points={'parent':base.reshape(-1,2)[play.take], 'role_energy':pair.integrated.predict(req,obs).to_numpy()}
        for arm in ARMS:
            delta=correction(load[arm],state.transpose(1,2),token[:count].transpose(1,2),earliest_valid,arm)[:,:horizon].double().numpy()
            points[arm]=(location+sign*(displacement+delta)).reshape(-1,2)[play.take]
        for arm in ('parent',*ARMS):
            points['blend_'+arm]=(points[arm]+points['role_energy'])/2
        for name in NAMES:
            req[[name+'_x',name+'_y']]=points[name]
        rows.append(req)
    return pd.concat(rows,ignore_index=True), short


def verify(root):
    rd.require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','Use isolated CPU replay')
    started=time.monotonic(); seal=read(root/'seal.json'); score=read(root/'score/result.json')
    rd.require(seal['protocol_sha256']==PROTO and score['seal_sha256']==rd.sha(root/'seal.json') and
               rd.sha(root/'score/games.csv')==score['games_sha256'],'Seal or game sums changed')
    roster, hashes=rd.roster('validation'); weights={arm:seal['models'][arm]['weights_sha256'] for arm in ARMS}
    replay=[]; short=0
    with ProcessPoolExecutor(12,mp_context=multiprocessing.get_context('fork')) as pool:
        jobs=[pool.submit(replay_chunk,root,week,grp.iloc[shard::6],hashes,weights)
              for week,grp in roster.groupby('week') for shard in range(6)]
        for job in as_completed(jobs):
            points, partial=job.result(); replay.append(points); short+=partial
            print(f'{len(replay)}/12 raw replay chunks, {sum(len(part) for part in replay)} rows',flush=True)
    result=pd.concat(replay,ignore_index=True).sort_values(KEY,ignore_index=True)
    checked=root/'forecasts.parquet'; rd.require(rd.sha(checked)==seal['forecasts_sha256'],'Sealed outputs changed')
    frozen=pd.read_parquet(checked); rd.require(result[KEY].equals(frozen[KEY]) and not result.duplicated(KEY).any(),'Replay request lost')
    max_abs={name:float(np.abs(xy(result,name)-xy(frozen,name)).max()) for name in NAMES}
    rd.require(max(max_abs.values())<.0002,'Replayed forecasts outside coordinate tolerance')
    truth_rows=[]
    for week in (17,18):
        name=f'data/raw/train/output_2023_w{week}.csv';rd.require(rd.sha(ROOT/name)==hashes[name],'Raw future changed')
        truth_rows.append(pd.read_csv(ROOT/name,usecols=KEY+['x','y'],float_precision='round_trip'))
    truth=pd.concat(truth_rows,ignore_index=True).sort_values(KEY,ignore_index=True)
    rd.require(result[KEY].equals(truth[KEY]),'Replay request differs from complete weekly outputs')
    label=truth[['x','y']].to_numpy(); errors={name:np.square(xy(result,name)-label).sum(axis=1) for name in NAMES}
    grouped=pd.DataFrame({'game_id':truth.game_id, 'rows':1, **errors}).groupby('game_id').sum()
    original=pd.read_csv(root/'score/games.csv').query("scope == 'all'").set_index('game_id')
    rd.require(len(result)==62758 and len(grouped)==32 and grouped.index.equals(original.index) and
               np.array_equal(grouped.rows,original.rows),'Game roster differs')
    by_game=(grouped[list(NAMES)].div(2*grouped.rows,axis=0))**.5
    previous=(original[list(NAMES)].div(2*original.rows,axis=0))**.5
    game_delta=float(np.abs(by_game.to_numpy()-previous.to_numpy()).max());rd.require(game_delta<.000002,'Game RMSE differs')
    values={name:float(np.sqrt(val.sum()/(2*len(truth)))) for name,val in errors.items()}
    rd.require(all(abs(score['scopes']['all']['rmse_yards'][name]-rmse)<.000002 for name,rmse in values.items()), 'Pooled RMSE differs')
    draws=np.random.default_rng(0).choice(len(grouped),size=(2000,len(grouped)),replace=True)
    denom=2*grouped.rows.to_numpy()[draws].sum(1); intervals={}
    for ref in ('blend_parent','blend_repeat_final'):
        cand='blend_six_tokens'; pair=cand+'_vs_'+ref
        gains=(grouped[ref].to_numpy()[draws].sum(1)/denom)**.5-(grouped[cand].to_numpy()[draws].sum(1)/denom)**.5
        low,high=map(float,np.percentile(gains,(2.5,97.5)));wins=int((grouped[cand]<grouped[ref]).sum())
        original_pair=score['scopes']['all']['paired'][pair]
        rd.require(wins==original_pair['wins'] and max(abs(low-original_pair['ci95_low_yards']),
                   abs(high-original_pair['ci95_high_yards']))<.000002,'Independent paired games differ')
        intervals[pair]=dict(low=low,high=high,wins=wins)
    receipt=dict(protocol_sha256=PROTO, verifier_sha256=rd.sha(Path(__file__)), score_sha256=rd.sha(root/'score/result.json'),
                 weights=weights, rows=len(result), games=len(grouped), plays=roster.shape[0], short_history_plays=short,
                 max_coordinate_delta_yards=max_abs,max_game_rmse_delta_yards=game_delta,rmse_yards=values,
                 primary_paired=intervals,elapsed_s=time.monotonic()-started)
    rd.write_json(root/'verification.json',receipt); print(receipt,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path)
    verify(parser.parse_args().root)
