"""Fit two release-only corrections, lock forecasts, and score against raw weekly CSVs."""
import gc
import hashlib
import importlib.metadata
import json
import os
import platform
import resource
import time
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from torch import nn
from features import ROOT, EXTRACT, RAW, KEY, PLAY, load_split, make_features, require, sha

HERE = Path(__file__).resolve().parent
OUT = ROOT / 'runtime/flight_corridor'
ARMS = ['static','moving']
PROTOCOL = '7fb0c2d1733716ac6d843b996a2873f36fa59142ca5d5eeffaf43ad3964f67a1'
MANIFEST = '827e5006dcfe18f3bbcf87be9d5400348dc351722a22762c1d5dee22f40364ef'
CHECKPOINT = ROOT / 'runtime/role_priority/champion_huber_final.pt'
ARCHIVE = ROOT / 'runtime/discovery_slices/champion_temporal_huber/evaluation/final_predictions.parquet'


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False)+'\n')


def labels(s, name, manifest):
    path = EXTRACT / f'{name}_labels.parquet'
    require(sha(path)==manifest['artifacts'][path.name], 'Extraction labels changed')
    table = pd.read_parquet(path).sort_values(KEY).reset_index(drop=True)
    require(table[KEY].equals(s.rows[KEY]) and not table.duplicated(KEY).any(), 'Extraction label keys differ')
    raw = []
    for week,plays in s.rows.groupby('week'):
        p = RAW / f'output_2023_w{week:02d}.csv'
        require(sha(p)==manifest['raw_sha256'][p.name],'Raw label hash mismatch')
        frame = pd.read_csv(p,usecols=KEY+['x','y'])
        if name=='train':
            frame = frame.merge(plays[PLAY].drop_duplicates(),on=PLAY,how='inner',validate='many_to_one')
        frame['week']=week
        raw.append(frame)
    raw = pd.concat(raw).sort_values(KEY).reset_index(drop=True)
    y=raw[['x','y']].to_numpy()
    require(raw[KEY+['week']].equals(s.rows[KEY+['week']]) and np.array_equal(y,table[['x','y']].to_numpy()) and np.isfinite(y).all(), 'Raw truth / key mismatch')
    return y


class Correction(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.hidden=nn.Linear(d,32)
        self.coeff=nn.Linear(32,2)
        nn.init.zeros_(self.coeff.weight); nn.init.zeros_(self.coeff.bias)

    def forward(self,x,basis):
        vel=1.5*self.coeff(nn.functional.silu(self.hidden(x))).tanh()
        return torch.bmm(basis,vel)


def fit(s, y, arm):
    start=time.monotonic()
    x=torch.from_numpy(make_features(s,arm=='moving'))
    feature_seconds=time.monotonic()-start
    torch.random.default_generator.manual_seed(731)
    model=Correction(x.shape[-1]); opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    stream=np.random.default_rng(731)
    target=np.zeros((len(x),s.mask.shape[1],2),'float32')
    base=s.rows[['pred_x','pred_y']].to_numpy()
    target[s.track,s.step-1]=(y-base)*s.axes[s.track]
    target=torch.from_numpy(target); mask=torch.from_numpy(s.mask); basis=torch.from_numpy(s.basis)
    updates=0; order_digest=hashlib.sha256(); started=time.monotonic(); losses=[]
    for epoch in range(12):
        order=stream.permutation(len(x)); order_digest.update(order.astype('<i8').tobytes()); sse=0.; n=0
        for start in range(0,len(order),256):
            ids=order[start:start+256]; active=mask[ids]
            err=(model(x[ids],basis[ids])-target[ids])[active]
            loss=err.square().mean(); opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True); opt.step()
            sse+=float(loss.detach())*err.numel(); n+=err.numel(); updates+=1
        require(n==2*len(y),'Wrong number of trained coordinates')
        losses.append(sse/n)
        print(f'{arm}: pass {epoch+1}/12, cumulative updates {updates}, training coordinate MSE {sse/n:.6f}',flush=True)
    fit_seconds=time.monotonic()-started
    state=OUT / f'{arm}.pt'; torch.save({'state_dict':model.state_dict(),'inputs':x.shape[-1],'arm':arm,'protocol_sha256':PROTOCOL},state)
    return {'feature_seconds':feature_seconds,'fit_seconds':fit_seconds,'parameters':sum(p.numel() for p in model.parameters()),'inputs':x.shape[-1],'updates':updates,'state_sha256':sha(state),'permutation_sha256':order_digest.hexdigest(),'training_coordinate_mse_by_epoch':losses}


@torch.inference_mode()
def predict(s,arm):
    start=time.monotonic(); state=torch.load(OUT/f'{arm}.pt',weights_only=True,map_location='cpu')
    require(state['arm']==arm and state['protocol_sha256']==PROTOCOL,'Wrong arm checkpoint')
    x=torch.from_numpy(make_features(s,arm=='moving')); feature_seconds=time.monotonic()-start
    model=Correction(x.shape[-1]).eval(); model.load_state_dict(state['state_dict'])
    start=time.monotonic(); correction=model(x,torch.from_numpy(s.basis)).numpy()[s.track,s.step-1]*s.axes[s.track]
    require(np.isfinite(correction).all(),'Nonfinite forecast')
    return s.rows[['pred_x','pred_y']].to_numpy()+correction, {'feature_and_reload_seconds':feature_seconds,'readout_seconds':time.monotonic()-start}


def compare(s, preds, y):
    f=s.rows; g,gi=np.unique(f.game_id,return_inverse=True)
    draws=np.random.default_rng(0).integers(0,len(g),size=(2000,len(g)))
    masks={'all':np.ones(len(f),bool),'week17':f.week==17,'week18':f.week==18,'defender':~f.player_role.eq('Targeted Receiver'),'receiver':f.player_role.eq('Targeted Receiver'),'first_second':f.frame_id<=10,'after_one_second':f.frame_id>10,'long_flight':f.horizon>=15}
    errors={k:((p-y)**2).sum(1) for k,p in preds.items()}; scores={k:{n:float(np.sqrt(e[m].mean()/2)) for n,m in masks.items()} for k,e in errors.items()}
    games=pd.DataFrame({'game_id':g,'coordinates':2*np.bincount(gi)})
    for n,e in errors.items(): games[n+'_sse']=np.bincount(gi,weights=e)
    games.to_csv(HERE/'games.csv',index=False)
    paired={}; counts=games.coordinates.to_numpy()
    for a,b in [('moving','static'),('moving','champion'),('static','champion')]:
        e1=games[a+'_sse'].to_numpy(); e2=games[b+'_sse'].to_numpy(); den=counts[draws].sum(1)
        improvement=np.sqrt(e2[draws].sum(1)/den)-np.sqrt(e1[draws].sum(1)/den)
        paired[f'{a}_vs_{b}']={'gain_yards':scores[b]['all']-scores[a]['all'],'ci95_yards':np.quantile(improvement,[.025,.975]).tolist(),'wins':int((e1<e2).sum()),'games':len(g)}
    return scores,paired,{n:int(np.sum(m)) for n,m in masks.items()}


def run():
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','Use explicit CPU-only env')
    torch.set_num_threads(2); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    require(sha(HERE/'protocol.md')==PROTOCOL and sha(EXTRACT/'manifest.json')==MANIFEST,'Protocol/input manifest changed')
    manifest=json.loads((EXTRACT/'manifest.json').read_text())
    require(sha(CHECKPOINT)==manifest['checkpoint_sha256'] and sha(ARCHIVE)==manifest['direct_replay']['archived_predictions_sha256'],'Champion state/archive changed')
    started=time.monotonic(); cpu_start=time.process_time(); print('Protocol pinned. Checking original release inputs and training keys.',flush=True)
    train=load_split('train',manifest); y=labels(train,'train',manifest); games=set(train.rows.game_id); ntrain=len(train.horizons)
    print(f'Training labels aligned with raw CSVs: {len(y)} rows, {ntrain} tracks',flush=True)
    fit_meta={n:fit(train,y,n) for n in ARMS}; require(fit_meta['static']['permutation_sha256']==fit_meta['moving']['permutation_sha256'],'Batch order differs')
    del train,y; gc.collect(); print('Both checkpoints saved. Building and locking development predictions.',flush=True)
    dev=load_split('dev',manifest); require(not games.intersection(dev.rows.game_id),'Game overlap')
    preds={'champion':dev.rows[['pred_x','pred_y']].to_numpy()}; timings={}
    for n in ARMS:
        preds[n],timings[n]=predict(dev,n)
        repeat,_=predict(dev,n); require(np.array_equal(repeat,preds[n]), 'State replay differs')
    table=dev.rows[KEY+['week','horizon','player_role']].copy()
    for n,p in preds.items(): table[[n+'_x',n+'_y']]=p
    dest=OUT/'predictions.parquet'; table.to_parquet(dest,index=False); saved=pd.read_parquet(dest)
    require(saved.equals(table),'Forecast disk replay differs')
    y=labels(dev,'dev',manifest)
    archive=pd.read_parquet(ARCHIVE).sort_values(KEY).reset_index(drop=True)
    require(archive[KEY].equals(dev.rows[KEY]) and np.array_equal(archive[['x','y']].to_numpy(),y),'Archive keys/truth differ')
    replay_error=float(np.max(np.abs(archive[['pred_x','pred_y']].to_numpy()-preds['champion'])))
    require(replay_error<=2e-4,'Direct replay mismatch')
    scores,paired,slices=compare(dev,preds,y); require(abs(scores['champion']['all']-manifest['direct_replay']['rmse_yards'])<1e-12,'RMSE replay mismatch')
    sources=[HERE/'run.py',HERE/'features.py',HERE/'protocol.md',ROOT/'research/origin_innovation/extract.py',ROOT/'src/nfl_geometric.py',ROOT/'src/nfl_selective.py',ROOT/'docs/geometric_next_round.md',ROOT/'research/flight_transitions/protocol.md',ROOT/'research/flight_dilation/protocol.md']
    result={'finished_utc':datetime.now(timezone.utc).isoformat(),'protocol_sha256':PROTOCOL,'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sources},'extraction_manifest_sha256':MANIFEST,'champion_provenance':manifest,'raw_rows_verified':{'train':498849,'dev':len(y)},'training_tracks':ntrain,'dev_tracks':len(dev.horizons),'training':fit_meta,'reloaded_inference':timings,'scores':scores,'paired':paired,'slice_rows':slices,'promotion':paired['moving_vs_static']['ci95_yards'][0]>0 and paired['moving_vs_champion']['gain_yards']>=.005,'at_or_below_0.45':scores['moving']['all']<=.45,'raw_dev_archive_max_abs_yards':replay_error,'reloaded_predictions_bitwise_exact':True,'predictions_sha256':sha(dest),'games_sha256':sha(HERE/'games.csv'),'threads':torch.get_num_threads(),'release_csv_workers':4,'cpu_arch':platform.machine(),'dependencies':{n:importlib.metadata.version(n) for n in ['torch','numpy','pandas','scipy','pyarrow']},'elapsed_seconds':time.monotonic()-started,'process_cpu_seconds':time.process_time()-cpu_start,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    dump(HERE/'result.json',result);print(json.dumps({'scores':{k:v['all'] for k,v in scores.items()},'paired':paired}),flush=True)
    require(sum(p.stat().st_size for d in [HERE,OUT] for p in d.rglob('*') if p.is_file())<100_000_000,'Storage exceeded')


if __name__=='__main__':
    run()
