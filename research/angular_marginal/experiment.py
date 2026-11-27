"""Average restored role displacements, keeping the trained readouts in the field chart."""
import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]; sys.path.insert(0,str(ROOT))
from research.role_corridor_energy import release_data as rd
from research.role_energy_serving.predictor import RoleEnergyPredictor, ENERGY_SHA

PROTO='20100610da68a6f8bbcb32887d88dddcd502c98b5d703362aa5872cb2ba21254'
ANGLES=tuple(range(0,360,45)); KEYS=rd.KEYS; OUT=ROOT/'runtime/angular_marginal'


def matrix(angle):
    a=np.deg2rad(angle); c,s=np.cos(a),np.sin(a)
    return np.array([[c,-s],[s,c]],dtype=np.float64)


def rotate(p,angle):
    """Only motion and ball are used by serving.encode. Other fields stay in the real field."""
    if angle==0:return p
    R=matrix(angle);m=p.motion.copy();center=m[:,-1,:2].astype('float64').mean(0)
    m[...,:2]=(m[...,:2].astype('float64')-center)@R.T+center
    m[...,4:]=(m[...,4:].astype('float64')+angle)%360.
    return replace(p,motion=m,ball=((p.ball-center)@R.T+center).astype('float32'))


def restored(p,mu,angle,scale,shift):
    disp=(mu[:p.targets,:p.horizon].astype('float64')*scale+shift)@matrix(angle)
    return p.release[:p.targets,None]+(-1 if p.left else 1)*disp


@torch.inference_mode()
def infer(net,chunk,week):
    cb=net.corridor; cap=[]; hook=cb.model.register_forward_hook(lambda _,args,value:cap.append(value['mean'].numpy()))
    try: releases=rd.integrated_batch(cb,chunk,week)
    finally:hook.remove()
    rd.require(len(cap)==1,'Expected one native backbone call')
    length=torch.zeros(len(chunk),max(p.targets for _,_,p in chunk),dtype=torch.int64);features=torch.zeros(*length.shape,269)
    for i,r in enumerate(releases):
        p=r.inputs;length[i,:p.targets]=p.horizon;features[i,:p.targets]=torch.from_numpy(r.features)
    atoms,logits,_=net.energy(features,length);atoms=atoms.numpy();weights=logits.double().softmax(-1).numpy()
    correction=[];outputs=[]
    for i,r in enumerate(releases):
        p=r.inputs;n,h=p.targets,p.horizon
        offset=((-1 if p.left else 1)*atoms[i,:,:n,:h]).reshape(4,-1,2).transpose(1,0,2)
        native=r.native.reshape(-1,2)+np.einsum('k,rkd->rd',weights[i],offset)
        role=restored(p,cap[0][i],0,cb.std,cb.mean).reshape(-1,2);correction.append(native-role)
        outputs.append(pd.DataFrame(dict(game_id=r.game,play_id=r.play,nfl_id=np.repeat(p.ids[:n],h),frame_id=np.tile(np.arange(1,h+1),n),
                                     week=week,player_role=np.repeat(p.roles[:n],h),a0_x=native[:,0],a0_y=native[:,1])))
    for angle in ANGLES[1:]:
        enc=[rd.serving.encode(rotate(p,angle),cb.norm) for _,_,p in chunk]
        mu=cb.model({k:torch.cat([e[k] for e in enc]) for k in enc[0]})['mean'].numpy()
        for i,(_,_,p) in enumerate(chunk):
            xy=restored(p,mu[i],angle,cb.std,cb.mean).reshape(-1,2)+correction[i];outputs[i][[f'a{angle}_x',f'a{angle}_y']]=xy
    return pd.concat(outputs,ignore_index=True)


def predict(week,out):
    rd.require(week in (17,18) and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and len(os.sched_getaffinity(0))<=4,'CPU worker or week mismatch')
    torch.set_num_threads(len(os.sched_getaffinity(0)));torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    rd.require(rd.sha(HERE/'protocol.md')==PROTO,'Protocol changed');dest=out/f'week_{week}';dest.mkdir(parents=True,exist_ok=False)
    net=RoleEnergyPredictor(); f,hashes=rd.roster('validation');group=f[f.week==week];raw_path=ROOT/f'data/raw/train/input_2023_w{week}.csv'
    sys.path.insert(0,str(ROOT/'research/episodic_release_adapter'));from predict import seal
    source=rd.sha(Path(__file__));abi=seal([dest,raw_path,Path(sys.base_prefix),ROOT/'.venv-neural',Path('/usr/lib'),Path('/usr/share/zoneinfo'),Path('/sys/devices/system/cpu'),Path('/proc/cpuinfo')]);
    for forbidden in (ROOT/f'data/raw/train/output_2023_w{week}.csv',ROOT/'research/role_corridor_energy/means.parquet',ROOT/'data/cache/leading_reference/data.pkl'):
        try:
            with forbidden.open('rb') as f:f.read(1)
        except PermissionError:continue
        raise ValueError('Unexpected label/archive access')
    t=time.monotonic();raw=rd.raw_table('input',week,group,hashes);batch=[];pieces=[]
    for item in rd.observed_plays(raw,group):
        batch.append(item)
        if len(batch)==64:pieces.append(infer(net,batch,week));batch=[]
    if batch:pieces.append(infer(net,batch,week))
    table=pd.concat(pieces,ignore_index=True).sort_values(KEYS,ignore_index=True)
    rd.require(table.groupby(KEYS[:2]).ngroups==len(group) and not table.duplicated(KEYS).any() and np.isfinite(table.filter(regex=r'^a\d+_[xy]$')).all().all(),'Incomplete or invalid forecast')
    table.to_parquet(dest/'views.parquet',index=False);rd.write_json(dest/'seal.json',dict(week=week,protocol=PROTO,source=source,weights=[rd.serving.ROLE_SHA,rd.serving.HEAD_SHA,ENERGY_SHA],
             rows=len(table),plays=len(group),raw_input_sha256=hashes[str(raw_path.relative_to(ROOT))],forecast_sha256=rd.sha(dest/'views.parquet'),landlock=abi,views=list(ANGLES),seconds=time.monotonic()-t))
    print(f'Sealed {len(group)} plays, {len(table)} rows, eight fixed views in {time.monotonic()-t:.1f}s',flush=True)


def score(out,dest):
    from research.role_priority.diagnostics_routing import read_truth, SNAPSHOT, SNAPSHOT_HASH, checked_bytes
    from analyze_leading import squared_errors,pooled_rmse,paired_game_bootstrap
    frames=[];seals=[]
    for w in (17,18):
        p=out/f'week_{w}';s=json.loads((p/'seal.json').read_bytes());rd.require(s['protocol']==rd.sha(HERE/'protocol.md')==PROTO and s['source']==rd.sha(Path(__file__)) and s['week']==w and s['views']==list(ANGLES) and s['forecast_sha256']==rd.sha(p/'views.parquet'),'Invalid forecast seal');frames.append(pd.read_parquet(p/'views.parquet'));seals.append(s)
    f=pd.concat(frames).sort_values(KEYS,ignore_index=True);truth,hashes=read_truth(json.loads(checked_bytes(SNAPSHOT,SNAPSHOT_HASH)));meta=KEYS+['week','player_role']
    rd.require(f[meta].equals(truth[meta]) and len(f)==62758,'Raw keys, roles or weeks differ');rd.require(all(hashes[f'data/raw/train/input_2023_w{s["week"]}.csv']==s['raw_input_sha256'] for s in seals),'Input file differs')
    archive=ROOT/'research/role_corridor_energy/means.parquet';rd.require(rd.sha(archive)=='30f8507cfcdc3ac2294c6a6881787efab5704d298e99d43146237f9f7adfe41b','Wrong comparison parent');old=pd.read_parquet(archive)
    rd.require(f[KEYS].equals(old[KEYS]),'Archived key mismatch');v=np.stack([f[[f'a{a}_x',f'a{a}_y']].to_numpy() for a in ANGLES]);y=truth[['x','y']].to_numpy();delta=float(abs(v[0]-old[['player_energy_x','player_energy_y']].to_numpy()).max());m=v.mean(0)
    pts=dict(native=v[0],rotated_90=v[2],uniform=m,primary=.5*(m+v[0]));err={k:squared_errors(x-y) for k,x in pts.items()}
    rd.require(delta<=.0002 and abs(pooled_rmse(err['native'])-.4729602025336786)<=.000002,'Native parity outside tolerance');parts=[];scores={}
    masks=dict(all=np.ones(len(f),bool),week17=f.week.eq(17),week18=f.week.eq(18),late_defenders=f.frame_id.gt(10)&f.player_role.eq('Defensive Coverage'),receivers=f.player_role.eq('Targeted Receiver'))
    for scope,mask in masks.items():
        gid=f.game_id[mask];g=pd.DataFrame(dict(game_id=gid,rows=1,**{k:e[mask] for k,e in err.items()})).groupby('game_id').sum();parts.append(g.reset_index().assign(scope=scope))
        scores[scope]=dict(rows=int(mask.sum()),rmse={k:pooled_rmse(e[mask]) for k,e in err.items()},gain_over_native={k:dict(**paired_game_bootstrap(e[mask],err['native'][mask],gid,2000,0),games_won=int((g[k]<g.native).sum())) for k,e in err.items() if k!='native'})
    audit={}
    for name,w in [('uniform',np.ones(8)/8),('primary',np.array([9,1,1,1,1,1,1,1])/16)]:
        level=float(w@np.mean((v-y)**2,axis=(1,2)));spread=float(w@np.mean((v-pts[name])**2,axis=(1,2)));actual=float(err[name].mean()/2);rd.require(abs(level-spread-actual)<1e-12,'Averaging identity failed');audit[name]=dict(mean_member_mse=level,spread_mse=spread,excess_member_mse_over_native=level-err['native'].mean()/2,ensemble_mse=actual)
    dest.mkdir(parents=True,exist_ok=False);pd.concat(parts).to_csv(dest/'games.csv',index=False,float_format='%.17g');gain=scores['all']['gain_over_native']['primary'];result=dict(protocol=PROTO,seals=seals,source_sha256=rd.sha(Path(__file__)),raw_sha256=hashes,baseline_max_coordinate_delta_yards=delta,
       scores=scores,mse_identity=audit,primary_reaches_target=scores['all']['rmse']['primary']<=.45,promoted=gain['improvement_yards']>=.005 and gain['ci95_low_yards']>0,games_sha256=rd.sha(dest/'games.csv'))
    rd.write_json(dest/'result.json',result);print(json.dumps(scores['all'],indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',choices=['predict','score']);ap.add_argument('--week',type=int,choices=[17,18]);ap.add_argument('--run',type=Path,default=OUT);ap.add_argument('--output',type=Path,default=HERE/'fixed_final');a=ap.parse_args()
    if a.action=='predict':predict(a.week,a.run)
    else:score(a.run,a.output)
