"""Per-play CPU replay of all seeds from original observations and serialized weights."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse
import itertools
import multiprocessing
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as functional

from prepare import KEY, ROOT, PROTO, check, dump, load_models, read, rd, sha
from research.context_suffix.run import gaussian

ARMS=('direct','distilled');MIX=('native',*ARMS)


@torch.inference_mode()
def infer(root,week,group,files,heads):
    torch.set_num_threads(1);source,norm=gaussian();models=[load_models(seed) for seed in range(3)]
    gates={(seed,arm):rd.serving.load_pinned(root/arm/f'seed_{seed}/head.pt',heads[seed,arm])['state_dict'] for seed,arm in heads}
    raw=rd.raw_table('input',week,group,files);frames=[]
    for (game,play_id),obs in raw.groupby(KEY[:2],sort=False):
        targets=obs[obs.player_to_predict].drop_duplicates('nfl_id');count=len(targets);duration=int(targets.num_frames_output.iloc[0]);frames1=np.arange(1,duration+1)
        req=pd.DataFrame(dict(game_id=game,play_id=play_id,nfl_id=np.repeat(targets.nfl_id.to_numpy(),duration),frame_id=np.tile(frames1,count))).iloc[::-1].reset_index(drop=True)
        play=rd.serving.parse_play(req,obs);sign=-1 if play.left else 1;inputs=rd.serving.encode(play,norm)
        value=source(inputs)['mean'][0,:count,:duration].double().numpy();corridor=models[0][0]
        partner=play.release[:count,None]+sign*(value*corridor.std+corridor.mean);points={'gaussian':partner}
        for seed,(corridor,energy) in enumerate(models):
            release,=rd.integrated_batch(corridor,[(game,play_id,play)],week)
            atoms,logits,_=energy(torch.from_numpy(release.features)[None],torch.full((1,count),duration));atoms=sign*atoms[0].double().numpy();prior=logits.double().log_softmax(-1)
            logprob=prior.expand(count,-1);indices=[min(5,duration)-1,min(12,duration)-1,duration-1]
            feature=np.concatenate([release.features,logprob.numpy(),(play.roles[:count]=='Targeted Receiver')[:,None],
                                   (sign*(partner[:,indices]-release.native[:,indices])).reshape(count,-1)],axis=1).astype(np.float32)
            for arm in MIX:
                weights=logprob
                if arm!='native':
                    state=gates[seed,arm];z=(torch.from_numpy(feature)-state['center'])/state['scale']
                    hidden=functional.silu(z@state['net.0.weight'].T+state['net.0.bias'])
                    weights=weights+(hidden@state['net.2.weight'].T+state['net.2.bias']).double()
                point=release.native+np.einsum('nk,knhd->nhd',weights.softmax(-1).numpy(),atoms)
                points[f'seed_{seed}_{arm}']=point
        for name,pred in points.items():req[[name+'_x',name+'_y']]=pred.reshape(-1,2)[play.take]
        req['role']=np.repeat(play.roles[:count],duration)[play.take];req['week']=week;frames.append(req)
    return pd.concat(frames,ignore_index=True)


def verify(root):
    check(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU only');started=time.monotonic();score=read(root/'score/result.json');seal=read(root/'seal.json')
    check(score['protocol']==PROTO and score['seal_sha256']==sha(root/'seal.json') and score['games_sha256']==sha(root/'score/games.csv')
          and seal['forecasts']==sha(root/'combined.parquet'),'Source or scores changed')
    roster,files=rd.roster('validation');heads={(seed,arm):seal['parents'][f'seed_{seed}'][arm]['head'] for seed in range(3) for arm in ARMS};chunks=[]
    with ProcessPoolExecutor(16,mp_context=multiprocessing.get_context('fork')) as pool:
        jobs=[pool.submit(infer,root,week,grp.iloc[shard::8],files,heads) for week,grp in roster.groupby('week') for shard in range(8)]
        for job in as_completed(jobs):
            chunks.append(job.result());print(f'{len(chunks)}/16 chunks, {sum(map(len,chunks))} rows',flush=True)
    frame=pd.concat(chunks,ignore_index=True).sort_values(KEY,ignore_index=True);orig=pd.read_parquet(root/'combined.parquet');labels=[]
    for week in (17,18):
        path=f'data/raw/train/output_2023_w{week}.csv';check(sha(ROOT/path)==files[path],'Raw labels changed')
        labels.append(pd.read_csv(ROOT/path,usecols=KEY+['x','y'],float_precision='round_trip'))
    truth=pd.concat(labels,ignore_index=True).sort_values(KEY,ignore_index=True);check(frame[KEY].equals(orig[KEY]) and frame[KEY].equals(truth[KEY]) and
        not frame.duplicated(KEY).any() and len(frame)==62758 and frame.groupby(KEY[:2]).ngroups==1559 and frame.game_id.nunique()==32,'Wrong full key set')
    def get(table,name):return table[[name+'_x',name+'_y']].to_numpy()
    for arm in MIX:
        frame[['three_seed_mean_'+arm+'_x','three_seed_mean_'+arm+'_y']]=np.stack([get(frame,f'seed_{seed}_{arm}') for seed in range(3)]).mean(0)
        for group in score['scores']:frame[[group+'_pair_'+arm+'_x',group+'_pair_'+arm+'_y']]=.5*(get(frame,group+'_'+arm)+get(frame,'gaussian'))
    names=[name[:-2] for name in orig.columns if name.endswith('_x')];deltas={name:float(np.abs(get(orig,name)-get(frame,name)).max()) for name in names}
    check(max(deltas.values())<.0002,'Full raw one-play replay not reproducible')
    y=truth[['x','y']].to_numpy();games=pd.read_csv(root/'score/games.csv');checked=0;max_interval=0.;max_rmse=0.;max_game=0.
    for group,scored in score['scores'].items():
        err=pd.DataFrame({key:((get(frame,key if key=='gaussian' else group+'_'+key)-y)**2).sum(1) for key in scored['all']['rmse_yards']})
        masks=dict(all=np.ones(len(frame),bool),week17=frame.week==17,week18=frame.week==18,receivers=frame.role=='Targeted Receiver',
                   defenders=frame.role=='Defensive Coverage',late_defenders=(frame.role=='Defensive Coverage')&(frame.frame_id>10))
        for scope,mask in masks.items():
            ss=err[mask].assign(game=frame.game_id[mask],rows=1).groupby('game').sum();refgames=games[(games.source==group)&(games.scope==scope)].set_index('game_id')
            check(np.array_equal(ss.index,refgames.index) and np.array_equal(ss.rows,refgames.rows),'Different game grouping')
            denom=2*ss.rows.sum(); names=err.columns.tolist();gscore=np.sqrt(ss[names].div(2*ss.rows,axis=0));baseline=np.sqrt(refgames[names].div(2*refgames.rows,axis=0))
            max_game=max(max_game,float(np.abs(gscore.to_numpy()-baseline.to_numpy()).max()))
            draws=np.random.default_rng(0).choice(len(ss),size=(2000,len(ss)),replace=True);denoms=2*ss.rows.to_numpy()[draws].sum(1)
            for key,ref in scored[scope]['rmse_yards'].items():max_rmse=max(max_rmse,abs(np.sqrt(ss[key].sum()/denom)-ref))
            for pair,expected in scored[scope]['paired'].items():
                candidate,reference=pair.split('_vs_');delta=np.sqrt(ss[reference].to_numpy()[draws].sum(1)/denoms)-np.sqrt(ss[candidate].to_numpy()[draws].sum(1)/denoms)
                quantile=np.percentile(delta,[2.5,97.5]);max_interval=max(max_interval,float(np.abs(quantile-[expected['ci95_low_yards'],expected['ci95_high_yards']]).max()))
                check(int((ss[candidate]<ss[reference]).sum())==expected['wins'],'Game wins changed');checked+=1
    check(checked==144 and max(max_game,max_rmse,max_interval)<.000002,'RMSE or interval differs')
    receipt=dict(source=sha(Path(__file__)),protocol=PROTO,score_sha256=sha(root/'score/result.json'),elapsed_s=time.monotonic()-started,
                 rows=len(frame),plays=1559,games=32,forecast_columns=len(deltas),max_coordinate_delta_yards=deltas,
                 max_game_rmse_delta_yards=max_game,max_pooled_rmse_delta_yards=max_rmse,max_interval_delta_yards=max_interval,verified_intervals=checked)
    dump(root/'verification.json',receipt);print(receipt,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path);verify(parser.parse_args().root)
