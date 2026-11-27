"""Fixed-budget paired fit and raw-key evaluation of two joint endpoint maps."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import gc
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np
import pandas as pd
import torch
from spatial import HERE, ROOT, OUT, MapCNN, plane, raster, prior_logits, grid_from_training, atoms, cells, curve, sha

sys.path[:0]=[str(ROOT/'research/origin_innovation'),str(ROOT/'scripts'),str(ROOT/'src')]
from extract import SourceEncoder, make_plays, observation_fields, load_checkpoint, CHECKPOINT, CACHE, RAW, REPLAY, REPLAY_SHA
from nfl_champion import ChampionModel
from evaluate_discovery_final import load_inputs, read_raw, KEYS
import fit_leading_normalization as norm
from analyze_leading import squared_errors, pooled_rmse, paired_game_bootstrap

EXTRACT=ROOT/'runtime/origin_innovation/extraction'
PROTOCOL='8beea00fbf63fa0b201df8581906961bbee4ea1ef79cf1465b9746b0a2f55425'
MANIFEST='827e5006dcfe18f3bbcf87be9d5400348dc351722a22762c1d5dee22f40364ef'
ARMS=('joint_log','mean_mse')


def dump(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


def plays_for(cache,split,manifest):
    def week_inputs(item):
        w, roster=item; path=RAW/f'input_2023_w{w:02d}.csv'; assert sha(path)==manifest['raw_sha256'][path.name]
        history=pd.read_csv(path,usecols=KEYS+['player_to_predict','player_role','play_direction','num_frames_output','x','y'])
        return make_plays(history,roster,{k:observation_fields(cache['data'][k]) for k in roster.game_play_id},int(w))
    with ThreadPoolExecutor(4) as pool:
        per_week=list(pool.map(week_inputs,cache[split].groupby('week',sort=True)))
    return [p for part in per_week for p in part]


@dataclass
class Tracks:
    frame: pd.DataFrame
    endpoints: pd.DataFrame
    axes: np.ndarray
    sign: np.ndarray
    release: np.ndarray
    champ_disp: np.ndarray
    counts: np.ndarray
    h: np.ndarray


def tracks_for(plays,name,manifest):
    path=EXTRACT/f'{name}_features.parquet';assert sha(path)==manifest['artifacts'][path.name]
    f=pd.read_parquet(path,columns=KEYS+['week','horizon','player_role','play_direction','release_x','release_y','pred_x','pred_y']).sort_values(KEYS).reset_index(drop=True)
    assert len(f)==manifest['coverage'][name]['rows'] and not f.duplicated(KEYS).any()
    end=f.loc[f.frame_id==f.horizon].set_index(KEYS[:3]);counts=np.array([len(p.ids) for p in plays]); index=pd.MultiIndex.from_tuples([(p.game,p.play,int(pid)) for p in plays for pid in p.ids],names=KEYS[:3]);assert index.is_unique and end.index.is_unique and len(index)==len(end)
    end=end.loc[index].reset_index(); h=np.repeat([p.horizon for p in plays],counts);sign=np.repeat([-1. if p.direction=='left' else 1. for p in plays],counts)
    release=np.concatenate([p.prefix_xy[:,-1] for p in plays]);assert np.array_equal(end[['release_x','release_y']],release) and np.array_equal(end.horizon,h)
    assert np.array_equal(end.player_role,np.concatenate([p.roles for p in plays]))
    axes=np.concatenate([plane(p) for p in plays]);disp=(end[['pred_x','pred_y']].to_numpy()-release)*sign[:,None]
    return Tracks(f,end,axes,sign,release,disp,counts,h)


def endpoint_truth(tracks,raw):
    r=raw.merge(tracks.endpoints[KEYS[:3]+['horizon']],on=KEYS[:3],how='inner',validate='many_to_one'); r=r.loc[r.frame_id==r.horizon].set_index(KEYS[:3]); end=r.loc[pd.MultiIndex.from_frame(tracks.endpoints[KEYS[:3]])][['x','y']].to_numpy()
    assert len(r)==len(end)==len(tracks.h)
    return np.einsum('nij,nj->ni',tracks.axes,(end-tracks.release)*tracks.sign[:,None])


def prepare(plays,tracks,grid):
    start=time.monotonic(); n=len(tracks.h); rasters=np.empty((n,13,15,15),'float32'); extras=np.empty((n,9),'float32'); ends=np.empty((n,2)); off=0
    for j,p in enumerate(plays):
        ix=slice(off,off+len(p.ids)); im,x,e,_=raster(p,tracks.champ_disp[ix],grid); rasters[ix],extras[ix],ends[ix]=im,x,e;off=ix.stop
        expected=float(p.history.shape[0])*(1+(p.history.shape[1]>3));np.testing.assert_allclose(im[:,:8].sum((1,2,3)),expected,rtol=1e-5)
        if (j+1)%4000==0: print(f'Rasterized {j+1}/{len(plays)} complete play histories',flush=True)
    assert off==n and np.isfinite(rasters).all() and np.isfinite(extras).all()
    return (torch.from_numpy(rasters),torch.from_numpy(extras),torch.from_numpy(prior_logits(ends,tracks.h,grid))),time.monotonic()-start


def fit(arm,inputs,grid,truth):
    torch.random.default_generator.manual_seed(823); model=MapCNN(grid); opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    seed_hash=hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest(); ids,w=cells(truth,grid); ids=torch.from_numpy(ids);weights=torch.tensor(w,dtype=torch.float32);y=torch.tensor(truth,dtype=torch.float32)
    count=0;hist=[];orderhash=hashlib.sha256();start=time.monotonic(); cpu=time.process_time()
    for epoch in range(6):
        order=np.random.default_rng(823+epoch).permutation(len(y));orderhash.update(order.astype('<i8').tobytes());total=0.
        for k in range(0,len(y),256):
            ix=order[k:k+256]; logp,mean=model(*(b[ix] for b in inputs));loss=-(weights[ix]*logp.gather(1,ids[ix])).sum(1).mean() if arm=='joint_log' else (mean-y[ix]).square().mean()
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True);opt.step();count+=1;total+=loss.detach().item()*len(ix)
        hist.append(total/len(y));print(f'{arm} pass {epoch+1}/6, {count} updates, objective {hist[-1]:.7f}',flush=True)
    dest=OUT/f'{arm}.pt';torch.save(dict(state=model.state_dict(),grid=grid.tolist(),arm=arm,protocol=PROTOCOL),dest)
    return dict(parameters=sum(p.numel() for p in model.parameters()),initial_sha256=seed_hash,order_sha256=orderhash.hexdigest(),state_sha256=sha(dest),updates=count,loss_by_pass=hist,wall_seconds=time.monotonic()-start,cpu_seconds=time.process_time()-cpu)


def get_models(grid,records):
    models={}
    for n in ARMS:
        p=OUT/f'{n}.pt';assert sha(p)==records[n]['state_sha256']; state=torch.load(p,map_location='cpu',weights_only=True);assert state['protocol']==PROTOCOL and state['arm']==n and np.array_equal(state['grid'],grid)
        m=MapCNN(grid);m.load_state_dict(state['state']);models[n]=m.eval()
    return models


@torch.inference_mode()
def champion_paths(plays,encoder,champ):
    batch=encoder.inputs(plays); pred=champ(batch)['mean'].numpy(); paths=[]
    for i,p in enumerate(plays):
        disp=pred[i,:len(p.ids),:p.horizon].astype('float64')*encoder.std+encoder.mean
        paths.append(np.concatenate((np.zeros((len(p.ids),1,2)),disp),axis=1))
    return paths


@torch.inference_mode()
def predict(inputs,grid,models,tr):
    f=tr.frame.copy(); f=f.rename(columns={'pred_x':'champion_x','pred_y':'champion_y'})
    lookup=pd.MultiIndex.from_frame(tr.endpoints[KEYS[:3]]); idx=lookup.get_indexer(pd.MultiIndex.from_frame(f[KEYS[:3]]));assert np.all(idx>=0)
    u=f.frame_id.to_numpy()/tr.h[idx]; smooth=(3*u*u-2*u**3)[:,None]; maps={}; times={}
    for name,model in models.items():
        start=time.perf_counter();probs=[];means=[]
        for i in range(0,len(tr.h),256):
            p,m=model(*(x[i:i+256] for x in inputs));probs.append(p.exp().numpy());means.append(m.numpy())
        prob=np.concatenate(probs);mean=np.concatenate(means);maps[name]=prob
        assert np.isfinite(prob).all() and (prob>=0).all();np.testing.assert_allclose(prob.sum(1),1.,atol=1e-6)
        np.testing.assert_allclose(prob.astype('float64')@atoms(grid),mean,atol=2e-5,rtol=2e-6)
        endpoint=np.einsum('nij,ni->nj',tr.axes,mean); corr=((endpoint-tr.champ_disp)*tr.sign[:,None])[idx]; f[[name+'_x',name+'_y']]=f[['champion_x','champion_y']].to_numpy()+smooth*corr
        times[name]=time.perf_counter()-start
    return f,maps,times


@torch.inference_mode()
def benchmark(plays,encoder,champ,models,grid):
    def end_to_end(arm):
        paths=champion_paths(plays,encoder,champ); output=[]
        if arm=='champion':
            return [p.prefix_xy[:,-1:,]+d[:,1:]*(1 if p.direction=='right' else -1) for p,d in zip(plays,paths)]
        ras=[]; extras=[];priors=[];bases=[]
        for play,path in zip(plays,paths):
            im,x,local,basis=raster(play,path[:,-1],grid); ras.append(im); extras.append(x);bases.append(basis);priors.append(prior_logits(local,np.full(len(x),play.horizon),grid))
        _,mean=models[arm](*(torch.from_numpy(np.concatenate(a)) for a in [ras,extras,priors]));offset=0
        for p,path,basis in zip(plays,paths,bases):
            e=np.einsum('nij,ni->nj',basis,mean[offset:offset+len(p.ids)].numpy());offset+=len(e)
            result=np.stack([curve(d,ep,np.arange(1,p.horizon+1)) for d,ep in zip(path,e)]); output.append(p.prefix_xy[:,-1:]+result*(-1 if p.direction=='left' else 1))
        return output
    names=['champion',*ARMS];samples={n:[] for n in names}
    for rep in range(8):
        for n in names[rep%3:]+names[:rep%3]:
            start=time.perf_counter();end_to_end(n);elapsed=(time.perf_counter()-start)*1000
            if rep:samples[n].append(elapsed)
    return dict(plays=len(plays),requested_tracks=sum(len(p.ids) for p in plays),requested_rows=sum(p.horizon*len(p.ids) for p in plays),threads=torch.get_num_threads(),warmups=1,calls=7,median_p95_ms={n:np.percentile(s,[50,95]).tolist() for n,s in samples.items()})


def geometry_audit(truth,grid):
    ids,w=cells(truth,grid); decoded=(atoms(grid)[ids]*w[...,None]).sum(1);sq=(decoded-truth)**2; outer=(np.abs(truth)>grid[:,-1]).any(1);inner=(np.abs(truth)>grid[:,-2]).any(1)
    np.testing.assert_allclose(decoded,np.clip(truth,grid[:,0],grid[:,-1]),atol=1e-12)
    return dict(endpoints=len(truth),outside_inner_fraction=float(inner.mean()),outside_outer_fraction=float(outer.mean()),outside_outer_count=int(outer.sum()),reconstruction_rmse_yards=float(np.sqrt(sq.mean())),clipped_mse_contribution=float(sq[outer].sum()/sq.size))


def evaluate(frame,maps,tr,raw,grid):
    assert len(frame)==62758 and frame[KEYS+['week']].equals(raw[KEYS+['week']]); y=raw[['x','y']].to_numpy(); tail=endpoint_truth(tr,raw);ids,w=cells(tail,grid); rows=np.arange(len(tail))[:,None]
    map_scores={}
    for n,p in maps.items():
        prob=p.astype('float64').reshape(-1,15,15); independent=(prob.sum(2)[:,:,None]*prob.sum(1)[:,None,:]).reshape(-1,225)
        def cross_entropy(a):return float(-(w*np.log(a[rows,ids].clip(1e-300))).sum(1).mean())
        map_scores[n]=dict(joint_nats=cross_entropy(p),product_of_marginals_nats=cross_entropy(independent),max_mass_error=float(np.abs(p.sum(1)-1).max()))
    names=['champion',*ARMS];errors={n:squared_errors(frame[[n+'_x',n+'_y']].to_numpy()-y) for n in names};end=frame.frame_id==frame.horizon
    scopes={'all':np.ones(len(y),bool),'endpoint':end,'week17':frame.week==17,'week18':frame.week==18,'horizon_1_8':frame.horizon<=8,'horizon_9_16':frame.horizon.between(9,16),'horizon_17_48':frame.horizon>=17}
    scores={};intervals={};cols={'game_id':frame.game_id,'rows':np.ones(len(y),int),'endpoints':end.astype(int)}
    for n,e in errors.items():cols[n+'_sse']=e;cols[n+'_end_sse']=e*end
    pd.DataFrame(cols).groupby('game_id').sum().to_csv(HERE/'games.csv',float_format='%.17g')
    for label,m in scopes.items():
        scores[label]={'rows':int(m.sum()),**{n:pooled_rmse(e[m]) for n,e in errors.items()}}
        if label in ('all','endpoint'):
            results={}
            for n,ref in [('joint_log','mean_mse'),('joint_log','champion'),('mean_mse','champion')]:
                stats=paired_game_bootstrap(errors[n][m],errors[ref][m],frame.game_id[m],resamples=2000,seed=0)
                stats['games_won']=int((pd.Series((errors[ref]-errors[n])[m]).groupby(frame.game_id[m].to_numpy()).sum()>0).sum());results[n+'_vs_'+ref]=stats
            intervals[label]=results
    return scores,intervals,map_scores,geometry_audit(tail,grid)


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and sha(HERE/'protocol.md')==PROTOCOL and sha(EXTRACT/'manifest.json')==MANIFEST
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);start=time.monotonic();cpu=time.process_time();manifest=json.loads((EXTRACT/'manifest.json').read_text());ck=load_checkpoint(CHECKPOINT);cache,contract=load_inputs(CACHE,ck['conditions'],norm);files=cache['dataset_files']
    train=plays_for(cache,'training',manifest);tr=tracks_for(train,'train',manifest);raw_train,raw_train_hashes=read_raw(RAW,cache['training'],files,True);assert tr.frame[KEYS+['week']].equals(raw_train[KEYS+['week']]);y=endpoint_truth(tr,raw_train);grid=grid_from_training(y);audit_train=geometry_audit(y,grid)
    print(f'Grid fitted to {len(y)} training endpoints; preparing all-player rasters.',flush=True);inp,rt=prepare(train,tr,grid); fitting={n:fit(n,inp,grid,y) for n in ARMS}
    assert all(fitting[ARMS[0]][k]==fitting[ARMS[1]][k] for k in ['initial_sha256','order_sha256','updates','parameters']);del train,tr,raw_train,y,inp;gc.collect()
    dev_started=time.monotonic();dev=plays_for(cache,'validation',manifest);tr=tracks_for(dev,'dev',manifest);dev_inputs,d_rt=prepare(dev,tr,grid);models=get_models(grid,fitting);frame,maps,per_head=predict(dev_inputs,grid,models,tr)
    dest=OUT/'predictions.parquet'; frame.to_parquet(dest,index=False); track_table=tr.endpoints[KEYS[:3]+['week','horizon','release_x','release_y']].copy();track_table['canonical_sign']=tr.sign
    for k,val in zip(('forward_x','forward_y','lateral_x','lateral_y'),tr.axes.reshape(-1,4).T):track_table[k]=val
    track_table.to_parquet(OUT/'map_keys.parquet',index=False);np.savez_compressed(OUT/'maps.npz',grid=grid,**maps);locked={n:sha(OUT/n) for n in ['predictions.parquet','map_keys.parquet','maps.npz']};dev_elapsed=time.monotonic()-dev_started
    print(f'Locked all {len(frame)} forecasts and {len(tr.h)} endpoint maps per arm before development truth.',flush=True)
    raw,raw_dev_hashes=read_raw(RAW,cache['validation'],files,False);assert sha(REPLAY)==REPLAY_SHA;archive=pd.read_parquet(REPLAY).sort_values(KEYS).reset_index(drop=True);assert archive[KEYS].equals(raw[KEYS]) and np.array_equal(archive[['x','y']],raw[['x','y']]);champ_diff=float(np.abs(archive[['pred_x','pred_y']].to_numpy()-frame[['champion_x','champion_y']].to_numpy()).max());assert champ_diff<2e-4
    scores,paired,map_scores,audit=evaluate(frame,maps,tr,raw,grid);print('Scoring complete. Benchmarking complete champion and raster pipeline.',flush=True)
    champ=ChampionModel().eval().requires_grad_(False);champ.load_state_dict(ck['state_dict']);encoder=SourceEncoder(contract);latency=benchmark(dev[:32],encoder,champ,models,grid)
    source_paths=[HERE/'protocol.md',HERE/'pilot.py',HERE/'spatial.py',ROOT/'research/origin_innovation/extract.py',ROOT/'scripts/analyze_leading.py',ROOT/'scripts/evaluate_discovery_final.py',ROOT/'scripts/fit_leading_normalization.py',ROOT/'src/nfl_champion.py',norm.SOURCE];stats=paired['all']
    dump(HERE/'result.json',dict(protocol_sha256=PROTOCOL,training_grid=grid.tolist(),train_grid_audit=audit_train,dev_grid_audit=audit,fit=fitting,scores=scores,paired_intervals=paired,map_scores=map_scores,end_to_end_latency=latency,cost=dict(wall_seconds=time.monotonic()-start,cpu_seconds=time.process_time()-cpu,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,train_raster_seconds=rt,dev_raster_seconds=d_rt,dev_cached_champion_pipeline_seconds=dev_elapsed,head_path_seconds=per_head,torch_threads=torch.get_num_threads()),predeclared_promotion=stats['joint_log_vs_mean_mse']['ci95_low_yards']>0 and stats['joint_log_vs_champion']['improvement_yards']>=.005,meets_045=scores['all']['joint_log']<=.45,dev_archive_max_difference_yards=champ_diff,locked_artifacts=locked,source_sha256={str(p.relative_to(ROOT)):sha(p) for p in source_paths},game_sse_sha256=sha(HERE/'games.csv'),origin_extraction_manifest_sha256=MANIFEST,parent_checkpoint_sha256=sha(CHECKPOINT),archive_sha256=REPLAY_SHA,normalization_sha256=contract['contract_sha256'],origin_manifest=manifest,raw_train_truth_sha256=raw_train_hashes,raw_dev_truth_sha256=raw_dev_hashes))
    print(json.dumps({'scores':scores,'paired':paired['all'],'map_scores':map_scores}),flush=True)


if __name__=='__main__':main()
