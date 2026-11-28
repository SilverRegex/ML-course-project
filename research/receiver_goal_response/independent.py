"""Rebuild the three input conditions in batches, without the transformed-CSV predictor."""
import argparse
import json
from dataclasses import replace
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT))
from research.context_suffix import run as common
from research.role_energy_serving.predictor import RoleEnergyPredictor
from research.energy_seed_mean import evaluate as stat
from research.seed_objective_ensemble.replay import seal
from research.receiver_goal_response.score import REFERENCE

KEY=stat.KEYS; rd=common.rd


@torch.inference_mode()
def forecasts(role, gaussian, norm, chunk, week):
    rs=rd.integrated_batch(role.corridor,chunk,week);plays=[r.inputs for r in rs];size=len(rs);width=max(p.targets for p in plays)
    x=torch.zeros(size,width,269);h=torch.zeros(size,width,dtype=torch.long)
    for j,r in enumerate(rs):x[j,:r.inputs.targets]=torch.from_numpy(r.features);h[j,:r.inputs.targets]=r.inputs.horizon
    atoms,logits,_=role.energy(x,h);offset=(atoms.double()*logits.double().softmax(-1)[:,:,None,None,None]).sum(1).numpy()
    g=gaussian(common.stacked(plays,norm,[0]*size))['mean'].double().numpy();out=[]
    for j,r in enumerate(rs):
        p=r.inputs;n=p.targets;t=p.horizon;sign=-1 if p.left else 1
        gi=p.release[:n,None,:]+sign*(g[j,:n,:t]*role.corridor.std+role.corridor.mean)
        out.append((gi+r.native+sign*offset[j,:n,:t])*.5)
    return out


def generate(dest):
    role=RoleEnergyPredictor();g,norm=common.gaussian(); roster,hashes=rd.roster('validation');dest.mkdir(parents=True,exist_ok=False)
    inputs=[ROOT/f'data/raw/train/input_2023_w{w}.csv' for w in (17,18)];code=stat.sha(Path(__file__));abi=seal([*inputs,dest,Path(sys.base_prefix),ROOT/'.venv-neural',Path('/usr/lib'),Path('/usr/share/zoneinfo'),Path('/sys/devices/system/cpu'),Path('/proc/cpuinfo')]);stat.check(abi>0,'No release read guard'); frames=[]
    for path in (ROOT/'data/raw/train/output_2023_w17.csv',ROOT/'runtime/objective_transport/forecasts.parquet'):
        try:path.read_bytes()
        except PermissionError:continue
        raise ValueError('Guard failed')
    for week,group in roster.groupby('week'):
        raw=rd.raw_table('input',week,group,hashes);items=list(rd.observed_plays(raw,group))
        for start in range(0,len(items),32):
            chunk=items[start:start+32];base=forecasts(role,g,norm,chunk,week);alts=[]
            for s in (1,-1):
                shifted=[]
                for (game,play,p),b in zip(chunk,base,strict=True):
                    rec,=np.flatnonzero(p.roles[:p.targets]=='Targeted Receiver');v=b[rec,-1]-p.landing;length=np.hypot(*v);goal=p.landing+s*v/max(1.,length/4.);ball=(rd.serving.FIELD-goal if p.left else goal).astype('float32');shifted.append((game,play,replace(p,landing=goal,ball=ball)))
                alts.append(forecasts(role,g,norm,shifted,week))
            for j,(game,play,p) in enumerate(chunk):
                n,t=p.targets,p.horizon;real=p.roles[:n]=='Targeted Receiver'; plus=np.where(real[:,None,None],base[j],alts[0][j]);minus=np.where(real[:,None,None],base[j],alts[1][j]);df=pd.DataFrame(dict(game_id=game,play_id=play,nfl_id=np.repeat(p.ids[:n],t),frame_id=np.tile(np.arange(1,t+1),n),week=week))
                for name,coords in [('native',base[j]),('plus',plus),('minus',minus),('symmetric',(plus+minus)/2)]:df[[name+'_x',name+'_y']]=coords.reshape(-1,2)
                frames.append(df)
        print('Finished independent predictions for week',week,flush=True)
    f=pd.concat(frames).sort_values(KEY,ignore_index=True);p=dest/'points.parquet';stat.check(len(f)==62758 and not f.duplicated(KEY).any(),'Incomplete independent replay');f.to_parquet(p,index=False);stat.dump(dest/'seal.json',dict(raw=[hashes[str(i.relative_to(ROOT))] for i in inputs],code=code,points=stat.sha(p),landlock=abi,rows=len(f)))


def verify(dest, primary):
    sealrec=stat.read(dest/'seal.json');fp=dest/'points.parquet';stat.check(stat.sha(fp)==sealrec['points'] and sealrec['code']==stat.sha(Path(__file__)),'Bad second replay');f=pd.read_parquet(fp);r=stat.read(primary/'fixed_final/result.json');parts=[]
    for s in r['seals']:
        p=primary/f"w{s['week']}_{s['part']}"/'points.parquet';stat.check(stat.sha(p)==s['points'],'Changed primary predictions');parts.append(pd.read_parquet(p))
    ref=pd.concat(parts).sort_values(KEY,ignore_index=True);truth,raw=stat.read_truth(json.loads(stat.checked_bytes(stat.SNAPSHOT,stat.SNAPSHOT_HASH)));stat.check(ref[KEY].equals(f[KEY]) and f[KEY].equals(truth[KEY]) and len(f)==62758 and f.game_id.nunique()==32 and len(f[KEY[:2]].drop_duplicates())==1559,'Raw key mismatch');y=truth[['x','y']].to_numpy();result={};err={}
    for n in ('native','plus','minus','symmetric'):
        z=stat.xy(f,n);v=(stat.xy(ref,'plus')+stat.xy(ref,'minus'))/2 if n=='symmetric' else stat.xy(ref,n);delta=float(np.max(abs(z-v)));err[n]=np.square(z-y).sum(1);rmse=float(np.sqrt(err[n].mean()/2));dscore=abs(rmse-r['scopes']['all']['rmse'][n]);stat.check(delta<=.0002 and dscore<.000002,'Independent forecast disagrees: '+n);result[n]=dict(max_coordinate_delta=delta,rmse=rmse,score_delta=dscore)
    s=stat.paired_game_bootstrap(err['symmetric'],err['native'],f.game_id,2000,0);g=pd.DataFrame(dict(game=f.game_id,a=err['native'],b=err['symmetric'])).groupby('game').sum();s['wins']=int((g.a>g.b).sum());stat.dump(dest/'verification.json',dict(seal=sealrec,raw=raw,primary=stat.sha(primary/'fixed_final/result.json'),views=result,symmetric_vs_native_posthoc_interval=s,rows=len(f),games=len(g),plays=1559));print(result,s)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('stage',choices=('predict','verify'));ap.add_argument('dest',type=Path);ap.add_argument('--primary',type=Path);a=ap.parse_args();stat.check(os.getenv('CUDA_VISIBLE_DEVICES')=='','Require CPU');torch.set_num_threads(4);torch.set_num_interop_threads(1)
    if a.stage=='predict':generate(a.dest)
    else:verify(a.dest,a.primary)
