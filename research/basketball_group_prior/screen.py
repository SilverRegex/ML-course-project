"""Measure transfer of frozen basketball interactions on game-excluded NFL errors."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT))
from research.basketball_group_prior.prepare import PKG,SOURCE,REC,prepare
from research.role_corridor_energy import release_data as rd
from research.in_game_motion.screen import TEACHER,TEACHER_PATH,folds
from research.energy_seed_mean import evaluate as metrics

PROTO='0346fc58859c2387e8ea2be5ea747df7ca44955132f48d92ab6e597340a83eb0';HALVES='524ac805c4500a59a7da9ab79c4562ea7ef22d36db39973190b08af78fad0a62';KEY=rd.KEYS;check,read,dump,sha=metrics.check,metrics.read,metrics.dump,metrics.sha


def models():
    adapter=prepare();sys.path.insert(0,str(PKG.parent));from gn_nba_adapt.GroupNet_nba import PastEncoder
    path=SOURCE/'saved_models/nba/pretrain.p';check(torch.serialization.get_unsafe_globals_in_checkpoint(path)==['argparse.Namespace'],'Unexpected checkpoint type')
    with torch.serialization.safe_globals([argparse.Namespace]):ck=torch.load(path,map_location='cpu',weights_only=True)
    cfg=ck['model_cfg'];check((cfg.past_length,cfg.future_length,cfg.hidden_dim,cfg.zdim,cfg.hyper_scales,cfg.learn_prior)==(5,10,64,32,[5,11],False),'Wrong published configuration');s={k.removeprefix('past_encoder.'):v for k,v in ck['model_dict'].items() if k.startswith('past_encoder.')};torch.manual_seed(2718);rand=PastEncoder(cfg).cpu().eval().requires_grad_(False);nba=PastEncoder(cfg).cpu().eval().requires_grad_(False);nba.load_state_dict(s,strict=True);check(all(v.isfinite().all() for v in s.values()),'Nonfinite NBA encoder')
    return (rand,nba),dict(adapter=adapter,source_commit=REC['commit'],checkpoint=REC['files']['saved_models/nba/pretrain.p']['sha256'],source_epoch=int(ck['epoch']),full_tensor_count=len(ck['model_dict']),encoder_tensor_count=len(s),encoder_parameters=sum(p.numel() for p in nba.parameters()))


def assemble(p):
    n=len(p.ids);r,=np.flatnonzero(p.roles=='Targeted Receiver');q,=np.flatnonzero(p.roles=='Passer');hist=p.motion.shape[1];off=p.roles!='Defensive Coverage';disp=p.motion[:,-1,:2].astype(float);dist=np.linalg.norm(disp-disp[r],axis=1);order=np.lexsort((p.ids,dist));slots=None
    if hist>=17 and off.sum()>=5 and (~off).sum()>=5:
        attack=order[off[order]&(order!=r)][:4];defense=order[~off[order]][:5];sel=np.r_[r,attack,defense,q];check(len(np.unique(sel[:10]))==10 and len(sel)==11,'Invalid 5+5+proxy layout');frames=np.asarray([-17,-13,-9,-5,-1]);scene=(p.motion[sel[:,None],frames[None,:],:2].astype(float)-disp[r])*.9144+[14.,7.5];slots=(scene.astype('float32'),sel[:10]);check(np.isfinite(scene).all(),'Invalid converted coordinates')
    step=min(4,hist-1);velocity=(disp-p.motion[:,-1-step,:2])/(step*.1);k=p.targets;raw=np.column_stack((np.full(k,p.horizon/10),velocity[:k],np.broadcast_to(velocity[r],(k,2)),disp[r]-disp[:k],p.ball-disp[:k]));return slots,raw


def encode(network,xyz):
    z=torch.as_tensor(xyz);delta=z[:,:,1:]-z[:,:,:-1];inp=torch.cat((z,torch.cat((delta[:,:,:1],delta),2)),dim=-1).reshape(-1,5,4);return network(inp,len(z),11).reshape(len(z),11,256)


@torch.inference_mode()
def extract(run):
    run.mkdir(parents=True,exist_ok=False);nets,source=models();projection=torch.tensor(np.random.default_rng(632).normal(0,1/16,(256,16)),dtype=torch.float32);roster,hashes=rd.roster('training');frames=[];input_ids={}
    for week,group in roster.groupby('week'):
        check(1<=week<=16,'Development is excluded from this screen');raw=rd.raw_table('input',week,group,hashes);input_ids[int(week)]=hashes[f'data/raw/train/input_2023_w{week:02d}.csv'];items=list(rd.observed_plays(raw,group));covered=0
        for start in range(0,len(items),16):
            chunk=items[start:start+16];pack=[assemble(p) for _,_,p in chunk];eligible=[j for j,(s,_) in enumerate(pack) if s is not None];lookup={j:i for i,j in enumerate(eligible)};features={}
            if eligible:
                xs=np.stack([pack[j][0][0] for j in eligible]);features={k:(encode(m,xs)@projection).numpy() for k,m in zip(('random','basketball'),nets)};covered+=len(eligible)
            for j,(game,play,p) in enumerate(chunk):
                n=p.targets;slots,base=pack[j];ids=p.ids[:n];a=pd.DataFrame(dict(game_id=game,play_id=play,nfl_id=ids,week=week,h=p.horizon,role=p.roles[:n],sign=-1 if p.left else 1,rx=p.release[:n,0],ry=p.release[:n,1]));ix=np.full(n,-1,dtype=int)
                if slots is not None:
                    for m,actor in enumerate(slots[1]):
                        if actor<n:ix[actor]=m
                a['eligible']=ix>=0
                for col in range(base.shape[1]):a['g'+str(col)]=base[:,col]
                for name in ('random','basketball'):
                    z=np.zeros((n,16),dtype=np.float32);mask=ix>=0
                    if mask.any():z[mask]=features[name][lookup[j],ix[mask]]
                    for col in range(16): a[name+str(col)]=z[:,col]
                frames.append(a)
        print('Week',week,'eligible scenes',covered,'/',len(group),flush=True)
    table=pd.concat(frames,ignore_index=True).sort_values(KEY[:3],ignore_index=True);check(len(table)==40981 and not table.duplicated(KEY[:3]).any() and table.groupby(KEY[:2]).ngroups==12544 and table.h.sum()==498849,'Incomplete release feature roster');p=run/'features.parquet';table.to_parquet(p,index=False);dump(run/'seal.json',dict(features=sha(p),source=source,protocol=PROTO,code=sha(Path(__file__)),inputs=input_ids,tracks=len(table),eligible_tracks=int(table.eligible.sum()),plays=12544,eligible_plays=table.loc[table.eligible,KEY[:2]].drop_duplicates().shape[0]))


def ridge(x,train,test,mass,moment):
    mu=x[train].mean(0);sd=np.maximum(.001,x[train].std(0));z=np.column_stack((np.ones(len(x)),(x-mu)/sd));v=z[train];gram=v.T@(mass[train,None]*v);pen=.1*np.diag(gram).mean();gram+=np.diag(np.r_[0.,np.full(x.shape[1],pen)]);return z[test]@np.linalg.solve(gram,v.T@moment[train])


def score(run):
    sr=read(run/'seal.json');p=run/'features.parquet';check(sha(p)==sr['features'] and sr['code']==sha(Path(__file__)) and sr['protocol']==PROTO and sha(TEACHER_PATH)==TEACHER,'Unverified feature or teacher artifact');meta=pd.read_parquet(p);manifest,roster=folds.inputs();truth=folds.raw_rows(roster,manifest,folds.RAW,coordinates=True);t=pd.read_parquet(TEACHER_PATH).sort_values(KEY,ignore_index=True);check(truth[KEY].equals(t[KEY]),'Wrong held predictions');h=meta.h.to_numpy();starts=np.r_[0,h.cumsum()[:-1]];idx=np.repeat(np.arange(len(h)),h);check(np.array_equal(meta[KEY[:3]].to_numpy()[idx],t[KEY[:3]]) and np.array_equal(t.frame_id,np.arange(len(t))-starts[idx]+1),'Misaligned player trajectories');b=t[['pred_x','pred_y']].to_numpy();y=truth[['x','y']].to_numpy();sign=meta.sign.to_numpy();end_delta=(b[starts+h-1]-meta[['rx','ry']].to_numpy())*sign[:,None];geometry=np.column_stack((meta[['g'+str(j) for j in range(9)]],end_delta)); xs={'geometry':geometry,**{n:np.column_stack((geometry,meta[[n+str(j) for j in range(16)]])) for n in ('random','basketball')}};seconds=t.frame_id.to_numpy()/10;phi=seconds**2/(1+seconds);res=(y-b)*sign[idx,None];weight=np.add.reduceat(phi**2,starts);rhs=np.add.reduceat(phi[:,None]*res,starts,axis=0);coef={k:np.zeros((len(h),2)) for k in xs};seen=np.zeros(len(h),int);allow=meta.eligible.to_numpy();gids=meta.game_id.to_numpy();d=meta.role.eq('Defensive Coverage').to_numpy();halfpath=ROOT/'research/in_game_motion/fixed_final/result.json';check(sha(halfpath)==HALVES,'Wrong split');halves=read(halfpath)['folds'];foldplan=read(ROOT/'research/crossfit_champion/game_folds.json');check(read(ROOT/'research/crossfit_champion/production_merge.json')['assignment_sha256']==folds.hash_json(foldplan),'Wrong teacher split')
    for case in halves:
        parent,= [f for f in foldplan['folds'] if f['fold']==case['teacher_fold']];g0,g1=set(case['fit']),set(case['score']);check(len(g0)==len(g1)==40 and not g0&g1 and g0|g1==set(parent['held_out_games']) and not set(parent['training_games'])&(g0|g1) and set(t[t.fold==case['teacher_fold']].game_id)==g0|g1,'Overlapping game sets');fit=np.isin(gids,list(g0));test=np.isin(gids,list(g1));seen[test]+=1
        for defense in (False,True):
            tr=fit&allow&(d==defense);te=test&allow&(d==defense);check(tr.sum()>64 and te.any(),'Insufficient common support')
            for k,x in xs.items():coef[k][te]=ridge(x,tr,te,weight,rhs)
    check(np.all(seen==1),'Incomplete cross-fit');pts={'teacher':b,**{k:b+phi[:,None]*v[idx]*sign[idx,None] for k,v in coef.items()}};check(all(np.array_equal(v[~allow[idx]],b[~allow[idx]]) for v in pts.values()),'Ineligible forecasts changed');e={k:np.square(v-y).sum(1) for k,v in pts.items()};stats={};tables=[]
    for label,mask in dict(all=np.ones(len(y),bool),eligible=allow[idx],receivers=~d[idx],defenders=d[idx],late_defenders=d[idx]&(seconds>1)).items():
        game=t.game_id[mask];ss=pd.DataFrame(dict(game=game.to_numpy(),rows=1,**{k:v[mask] for k,v in e.items()})).groupby('game').sum();tables.append(ss.reset_index().assign(scope=label));stats[label]=dict(rows=int(mask.sum()),rmse={k:metrics.pooled_rmse(v[mask]) for k,v in e.items()},gains={k:dict(**metrics.paired_game_bootstrap(e['basketball'][mask],e[k][mask],game,2000,0),games_won=int((ss.basketball<ss[k]).sum())) for k in ('teacher','geometry','random')})
    check(abs(stats['all']['rmse']['teacher']-.499173)<6e-7,'Original held teacher score differs');out=run/'result';out.mkdir(exist_ok=False);f=t[KEY+['fold']].copy();f['eligible']=allow[idx];
    for k,v in pts.items():f[[k+'_x',k+'_y']]=v
    path=out/'held.parquet';f.to_parquet(path,index=False);pd.concat(tables).to_csv(out/'games.csv',index=False,float_format='%.17g');z=stats['all']['gains'];dump(out/'result.json',dict(protocol=PROTO,seal=sr,parents=TEACHER,halves=HALVES,rows=len(t),games=t.game_id.nunique(),scores=stats,game_sums=sha(out/'games.csv'),predictions=sha(path),advance=z['teacher']['improvement_yards']>=.003 and min(z[k]['ci95_low_yards'] for k in ('random','geometry'))>0));print(json.dumps(stats['all'],indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',choices=('extract','score'));ap.add_argument('run',type=Path);a=ap.parse_args();check(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and sha(HERE/'protocol.md')==PROTO,'Require frozen CPU screen');torch.set_num_threads(min(4,len(os.sched_getaffinity(0))));torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    (extract if a.action=='extract' else score)(a.run)
