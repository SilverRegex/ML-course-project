"""Preregistered CPU comparison. Save release-only forecasts before scoring."""
from datetime import datetime, timezone
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import resource
import time

import numpy as np
import pandas as pd
import torch

from bridge import (ROOT, EXTRACT, KEY, ConditionalBridge, EndpointLaw, load_split, original_xy,
                    predict_release, release_inputs, require, sha, signed_residual)
from run import labels, CHECKPOINT, ARCHIVE  # Existing raw weekly CSV and extraction checks.

HERE = Path(__file__).resolve().parent
OUT = ROOT / 'runtime/endpoint_bridge_teacher'
PROTOCOL = 'd25c0017f7da6e3b29261776930d4dc8d122496fdb7465e132c162b1f374117c'
MANIFEST = '827e5006dcfe18f3bbcf87be9d5400348dc351722a22762c1d5dee22f40364ef'


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


def fit(name, cls, x, ids, loss_fn, seed):
    torch.random.default_generator.manual_seed(seed)
    model = cls(); rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    started = time.monotonic(); steps = 0; digest = hashlib.sha256(); first = None
    for epoch in range(12):
        order = rng.permutation(ids); digest.update(order.astype('<i8').tobytes())
        total, count = 0., 0
        for i in range(0,len(order),256):
            batch = order[i:i+256]
            loss, size = loss_fn(model,batch)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step(); steps += 1; total += loss.detach().item()*size; count += size
        if epoch==0: first = total/count
        if (epoch+1)%4==0:
            print(f'{name} pass {epoch+1}/12, {steps} updates, objective {total/count:.6f}',flush=True)
    state = OUT / (name+'.pt'); torch.save(model.state_dict(),state)
    return model.eval(), dict(fit_seconds=time.monotonic()-started, parameters=sum(p.numel() for p in model.parameters()),
                              updates=steps, tracks=len(ids), units_per_pass=count, first_pass_loss=first, last_pass_loss=total/count,
                              order_sha256=digest.hexdigest(),state_sha256=sha(state))


def training(train, truth):
    x,u = release_inputs(train); r = signed_residual(train, truth)
    ids = np.arange(len(x)); e = r[ids,train.horizons-1]; interior = (u<1.)
    games = train.rows.drop_duplicates(KEY[:3]).game_id.to_numpy(); unique=np.unique(games)
    folds = np.random.default_rng(149).permutation(unique)
    fold_games = [folds[i::4] for i in range(4)]
    point_e = torch.full_like(e,torch.nan); records={}
    def endpoint_loss(model, batch):
        return model.objective(x[batch],e[batch]),len(batch)
    for fold, held in enumerate(fold_games):
        valid = np.isin(games,held); name=f'endpoint_fold_{fold}'
        m,records[name] = fit(name,EndpointLaw,x,ids[~valid],endpoint_loss,149)
        with torch.no_grad(): point_e[valid]=m(x[valid])[0]
        records[name]['held_out_games']=held.tolist()
    require(torch.isfinite(point_e).all().item(),'Invalid cross-fitted means')
    _,records['endpoint'] = fit('endpoint',EndpointLaw,x,ids,endpoint_loss,149)
    for name,condition in [('point',point_e),('teacher',e)]:
        def bridge_loss(model,batch):
            prediction=model(x[batch],u[batch],condition[batch]); error=(prediction-r[batch])[interior[batch]]
            return error.square().mean(),error.numel()
        _,records[name]=fit(name,ConditionalBridge,x,ids,bridge_loss,733)
        require(records[name]['units_per_pass']==2*(len(truth)-len(x)), 'Interior coverage differs')
    require(records['point']['order_sha256']==records['teacher']['order_sha256'], 'Unmatched batches')
    return records


def models():
    result=[]
    for n,cls in [('endpoint',EndpointLaw),('point',ConditionalBridge),('teacher',ConditionalBridge)]:
        model=cls();model.load_state_dict(torch.load(OUT/(n+'.pt'), map_location='cpu',weights_only=True));result.append(model.eval())
    return result


def score(s,preds,y):
    f=s.rows; game,gi=np.unique(f.game_id,return_inverse=True); masks={'all':np.ones(len(f),bool),'week17':f.week==17,'week18':f.week==18,'receiver':f.player_role=='Targeted Receiver','defender':f.player_role=='Defensive Coverage','interior':s.step<s.horizons[s.track],'terminal':s.step==s.horizons[s.track]}
    gs=pd.DataFrame({'game_id':game,'coordinates':2*np.bincount(gi)}); scores={}
    for name,p in preds.items():
        sq=(p-y)**2; scores[name]={k:float(np.sqrt(sq[m].mean())) for k,m in masks.items()}
        gs[name+'_sse']=np.bincount(gi,weights=sq.sum(1))
    gs.to_csv(HERE/'games.csv',index=False)
    draws=np.random.default_rng(0).integers(len(game),size=(2000,len(game))); denom=gs.coordinates.to_numpy()[draws].sum(1); paired={}
    for candidate,ref in [('marginal','point'),('marginal','teacher_mean'),('marginal','champion'),('point','champion'),('teacher_mean','point'),('teacher_mean','champion')]:
        comp=gs[ref+'_sse'].to_numpy(); cand=gs[candidate+'_sse'].to_numpy()
        gain=np.sqrt(comp[draws].sum(1)/denom)-np.sqrt(cand[draws].sum(1)/denom)
        paired[candidate+'_vs_'+ref]=dict(gain_yards=scores[ref]['all']-scores[candidate]['all'],interval95_yards=np.quantile(gain,[.025,.975]).tolist(),games_won=int(np.sum(cand<comp)))
    return scores,paired,{k:int(np.sum(m)) for k,m in masks.items()}


def main():
    started=time.monotonic();cpu=time.process_time(); started_utc=datetime.now(timezone.utc).isoformat()
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','Expected CPU-only invocation')
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    require(sha(HERE/'protocol.md')==PROTOCOL and sha(EXTRACT/'manifest.json')==MANIFEST,'Protocol or extraction mismatch')
    source=json.loads((EXTRACT/'manifest.json').read_text())
    require(sha(CHECKPOINT)==source['checkpoint_sha256'] and sha(ARCHIVE)==source['direct_replay']['archived_predictions_sha256'],'Base model mismatch')
    train=load_split('train',source); truth=labels(train,'train',source); train_games=set(train.rows.game_id)
    print(f'Training on {len(truth)} rows and {len(train.horizons)} endpoints across {len(train_games)} games',flush=True)
    records=training(train,truth); del train,truth; gc.collect()
    dev=load_split('dev',source);require(not train_games.intersection(dev.rows.game_id),'Development game leakage')
    pred_start=time.monotonic(); law,point,teacher=models(); preds,mean,chol=predict_release(dev,law,point,teacher)
    pred_seconds=time.monotonic()-pred_start
    preds['champion']=dev.rows[['pred_x','pred_y']].to_numpy()
    frame=dev.rows[KEY+['week','horizon','player_role']].copy()
    for n,p in preds.items():frame[[n+'_x',n+'_y']]=p
    locked=OUT/'predictions.parquet';frame.to_parquet(locked,index=False); locked_hash=sha(locked)
    require(pd.read_parquet(locked).equals(frame),'Serialization mismatch')
    print(f'Locked release-only predictions {locked_hash}. Opening development truth.',flush=True)
    y=labels(dev,'dev',source); archived=pd.read_parquet(ARCHIVE).sort_values(KEY).reset_index(drop=True)
    require(archived[KEY].equals(frame[KEY]) and np.array_equal(archived[['x','y']].to_numpy(),y),'Raw archive mismatch')
    maxdiff=float(np.abs(archived[['pred_x','pred_y']].to_numpy()-preds['champion']).max());require(maxdiff<2e-4,'Champion replay mismatch')
    scores,paired,counts=score(dev,preds,y)
    require(abs(scores['champion']['all']-source['direct_replay']['rmse_yards'])<1e-12,'Wrong frozen baseline')
    with torch.inference_mode():
        x,u=release_inputs(dev); e=signed_residual(dev,y)[np.arange(len(x)),dev.horizons-1]; interior=dev.step<dev.horizons[dev.track]
        oracle=original_xy(dev,teacher(x,u,e))[interior]
        privileged=dict(rows=int(interior.sum()),strict_interior_rmse_yards=float(np.sqrt(np.mean((oracle-y[interior])**2))),release_only_interior={n:ss['interior'] for n,ss in scores.items()})
        white=torch.linalg.solve_triangular(chol,(e-mean).unsqueeze(-1),upper=False).square().sum((1,2))
        calibration=dict(tracks=len(x),mean_squared_mahalanobis=float(white.mean()),nominal_95pct_ellipse_coverage=float((white<=5.9914645471).double().mean()))
    require(sha(locked)==locked_hash,'Predictions changed after scoring')
    sources=[HERE/'bridge.py',HERE/'pilot.py',HERE/'protocol.md',ROOT/'src/nfl_discovery_paths.py',ROOT/'src/nfl_path_models.py',ROOT/'research/flight_corridor/features.py',ROOT/'research/flight_corridor/run.py',ROOT/'research/origin_innovation/extract.py']
    result=dict(started_utc=started_utc,completed_utc=datetime.now(timezone.utc).isoformat(),protocol_sha256=PROTOCOL,source_sha256={str(p.relative_to(ROOT)):sha(p) for p in sources},extraction_manifest_sha256=MANIFEST,extraction=source,fit=records,dev_rows=counts,pooled_rmse_yards=scores,paired_game_bootstrap=paired,oracle_interpretation_only=privileged,endpoint_calibration=calibration,promotion=paired['marginal_vs_champion']['gain_yards']>=.005 and paired['marginal_vs_point']['interval95_yards'][0]>0,meets_045=scores['marginal']['all']<=.45,prediction_sha256=locked_hash,game_sse_sha256=sha(HERE/'games.csv'),archive_max_coordinate_difference=maxdiff,cost=dict(torch_threads=2,release_csv_read_threads=4,elapsed_seconds=time.monotonic()-started,process_cpu_seconds=time.process_time()-cpu,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,combined_dev_release_predict_seconds=pred_seconds),dependencies={n:importlib.metadata.version(n) for n in ['numpy','pandas','pyarrow','torch','scipy']})
    dump(HERE/'result.json',result);print(json.dumps({'pooled':{n:s['all'] for n,s in scores.items()},'paired':paired,'oracle':privileged,'calibration':calibration}),flush=True)


if __name__=='__main__':main()
