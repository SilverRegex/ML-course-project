"""Post-seal verification using a separate interpolation implementation and direct raw game bootstrap."""
import argparse
import json
import os
import pickle
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from score import HERE,ROOT,KEYS,PRIMARY,digest,read,controls,points,xy


def role(seed):
    folder=HERE/f'runs/full_cuda_{seed}';base=HERE/f'release/seed{seed}'
    sys.path[:0]=[str(base/'src'),str(base/'scripts')];import train_leading as trainer
    import fit_leading_normalization as normalizer
    torch.set_num_threads(2);trainer.set_seed(seed)
    cache_path=ROOT/'data/cache/leading_reference/data.pkl';assert digest(cache_path)==normalizer.PINNED_CACHE_SHA256
    with cache_path.open('rb') as stream:cache=pickle.load(stream)
    ref,cfg=trainer._load_reference(normalizer.SOURCE);ck=torch.load(folder/'final.pt',map_location='cpu',weights_only=True)
    assert digest(folder/'final.pt')==read(folder/'complete.json')['final_sha256']
    norm=ck['conditions']['normalization'];ref=normalizer.apply_normalization(ref,norm)
    class Replay(trainer.LeadingPlayDataset):
        def __getitem__(self,index):
            row=super().__getitem__(index);game=self.data[self.frame.game_play_id.iloc[index]]
            history=game['i_data'][:,-39:,:2].astype(float);players,frames=history.shape[:2];slots=min(20,frames)
            rec,=np.flatnonzero(game['i_info_df'].player_role=='Targeted Receiver');grid=np.linspace(0,frames-1,slots);xt=np.arange(frames)
            sample=np.zeros((players,slots,2));
            for player in range(players):
                for axis in (0,1):sample[player,:,axis]=np.interp(grid,xt,history[player,:,axis])
            offsets=np.concatenate([game['ball_land_xy']-sample,sample[rec]-sample],axis=-1)
            scaled=(offsets-self.source.feat_mean[4:8])/self.source.feat_std[4:8]
            long=torch.zeros(22,20,4);long[:players,-slots:]=torch.from_numpy(scaled);row['dynamic'][...,4:8]=long;return row
    dataset=Replay(ref,cfg,cache['validation'],cache['data']);loader=torch.utils.data.DataLoader(dataset,batch_size=64,collate_fn=trainer.leading_collate,num_workers=2)
    model=trainer.make_model(ck['model'],ck['hidden_dim'],**ck['controls']);model.load_state_dict(ck['state_dict'],strict=True)
    rmse,table=trainer.evaluate(model,loader,dataset,torch.device('cpu'));table=table.astype({key:'int64' for key in KEYS}).sort_values(KEYS,ignore_index=True)
    rel=HERE/f'heads/seed{seed}/release';sealed=points(rel/'points.parquet',read(rel/'seal.json')['points']);assert table[KEYS].equals(sealed[KEYS])
    delta=float(np.abs(xy(table,'pred')-xy(sealed,'role')).max());expected=read(HERE/'scored/result.json')['full']['pooled'][f'role{seed}']['long_clock']
    assert delta<.0002 and abs(rmse-expected)<.000002
    return dict(seed=seed,rows=len(table),max_coordinate_delta=delta,source_rmse=rmse,raw_rmse=expected)


def primary():
    keys,native,gzero,gone=controls();table=keys.copy();manifest={row['path']:row['sha256'] for row in read(ROOT/'data/source_manifest.json')['verified_files']}
    outputs=[]
    for week in (17,18):
        name=f'data/raw/train/output_2023_w{week}.csv';assert digest(ROOT/name)==manifest[name]
        outputs.append(pd.read_csv(ROOT/name,usecols=KEYS+['x','y'],float_precision='round_trip'))
    truth=pd.concat(outputs).sort_values(KEYS,ignore_index=True);assert keys[KEYS].equals(truth[KEYS]);target=truth[['x','y']].to_numpy()
    new=[]
    for seed in (0,1):
        folder=HERE/f'heads/seed{seed}/release';point=points(folder/'points.parquet',read(folder/'seal.json')['points']);assert keys.equals(point[KEYS+['week']]);new.append(xy(point,'energy'))
    for name,roles in [('new',new),('native',[native['energy0'],native['energy1']])]:
        forecast=np.stack([*roles,gzero,gone]).mean(0);table[name]=np.square(forecast-target).sum(1)
    game=table.assign(rows=1).groupby('game_id')[['new','native','rows']].sum();values=game[['new','native']].to_numpy();counts=game.rows.to_numpy()
    rng=np.random.default_rng(0);draws=rng.choice(len(game),size=(2000,len(game)),replace=True);boot=np.sqrt(values[draws].sum(axis=1)/(2*counts[draws].sum(axis=1,keepdims=True)))
    interval=np.quantile(boot[:,1]-boot[:,0],[.025,.975]);pooled=np.sqrt(values.sum(0)/(2*counts.sum()));registered=read(HERE/'scored/result.json')['full']['pooled'][PRIMARY]
    recorded=np.array([registered[key] for key in ['long_clock','native','ci95_low_yards','ci95_high_yards']]);gap=float(np.max(np.abs(recorded-np.r_[pooled,interval])))
    assert gap<1e-11 and len(game)==32 and counts.sum()==62758
    return dict(games=len(game),rows=int(counts.sum()),rmse=pooled.tolist(),gain_ci=interval.tolist(),max_report_difference=gap)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('kind',choices=('0','1','primary'));kind=parser.parse_args().kind
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and (HERE/'scored/result.json').exists() and all((HERE/f'heads/seed{seed}/release/seal.json').exists() for seed in (0,1))
    result=primary() if kind=='primary' else role(int(kind));(HERE/f'scored/independent_{kind}.json').write_text(json.dumps(result,indent=2)+'\n');print(result,flush=True)
