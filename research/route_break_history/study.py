"""Train, seal, and score two otherwise identical historical scene adapters."""
import argparse
from collections import Counter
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

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT))
from research.route_break_history.model import end_indices,HistoryUpdate
from research.comoving_release.study import batched
from research.context_suffix import run as common
from research.role_corridor_energy import release_data as rd
from research.energy_seed_mean import evaluate as score_utils

PROTO='8d9922bd2908fdcbb8b237951add059d2db801f8c957ca2593334e331016a6be';REF='a295a3b87514472cefb42855a58a21281d817b34a15865930f0cc1bf23731f60';KEY=rd.KEYS;ARMS=('fixed','event');sha=rd.sha;check=rd.require;dump=rd.write_json
def read(p):return json.loads(p.read_bytes())
def pins():
    expect={'research/role_corridor_energy/release_data.py':'ab759d1aed4ee4533a2af983032c34e7fb84346fc043fa65e79152a8945ff8d1','research/context_suffix/run.py':'d545953729d0afd200faf3c420c84ed8980539041c285d7045cff8bef5fb7c0e','research/role_corridor_serving/predictor.py':'645c1fca0e13cb9851623432c76f6fad38e940e1fd44b3874ddddc81740203c5'}
    check(sha(HERE/'protocol.md')==PROTO and all(sha(ROOT/n)==v for n,v in expect.items()),'Changed frozen source');return dict(protocol=PROTO,backbone=common.GAUSSIAN_SHA,study=sha(Path(__file__)),adapter=sha(HERE/'model.py'),upstream=expect,batcher=sha(ROOT/'research/comoving_release/study.py'))


@torch.no_grad()
def tokens(model,norm,scenes):
    plays=[s[2] for s in scenes];native=common.stacked(plays,norm,[0]*len(plays));active=native['player_mask'];req=native['requested_player_mask'];now=common.frozen_features(model,native);old={k:now.clone() for k in ARMS}
    ends=[end_indices(p.motion,int(np.flatnonzero(p.roles=='Targeted Receiver').item())) for p in plays];idx=np.array([j for j,v in enumerate(ends) if v is not None],dtype='int64');ok=torch.zeros(len(plays),dtype=torch.bool);ok[idx]=True
    if len(idx):
        actual=native['static'][idx];src=dict(static=actual,player_mask=active[idx]);
        for a,name in enumerate(ARMS):
            # Replace the dynamic window only. Both historical views know the real release metadata.
            dyn=[]
            for j in idx:
                p=plays[j];end=ends[j][a];v=replace(p,motion=p.motion[:,max(0,end-19):end+1]);dyn.append(rd.serving.encode(v,norm)['dynamic'])
            src['dynamic']=torch.cat(dyn,0);old[name][idx]=common.frozen_features(model,src)
    return now,old,active,req,ok,ends


def training(source,norm):
    f,files=rd.roster('training');n=len(f);now=torch.empty(n,22,256);old={a:torch.empty_like(now) for a in ARMS};act=torch.zeros(n,22,dtype=torch.bool);req=torch.zeros_like(act);ok=torch.zeros(n,dtype=torch.bool);hs=torch.zeros(n,dtype=torch.long);y=torch.zeros(n,22,48,2);ends={n:Counter() for n in ARMS};i=0;keys=[];rawhash={}
    for w,g in f.groupby('week'):
        obs=rd.raw_table('input',w,g,files);truth=rd.raw_table('output',w,g,files).sort_values(KEY,ignore_index=True);rr=truth.groupby(KEY[:2],sort=False).indices;ids=truth.nfl_id.to_numpy();frames=truth.frame_id.to_numpy();xy=truth[['x','y']].to_numpy()
        for ss in batched(obs,g):
            cur,extra,av,rq,have,ticks=tokens(source,norm,ss);k=slice(i,i+len(ss));now[k]=cur;act[k]=av;req[k]=rq;ok[k]=have
            for name in ARMS:old[name][k]=extra[name]
            for j,(game,play,p) in enumerate(ss):
                h=p.horizon;nt=p.targets;ix=rr[game,play];keys.append((int(game),int(play)));hs[i+j]=h;check(np.array_equal(ids[ix],np.repeat(p.ids[:nt],h)) and np.array_equal(frames[ix],np.tile(np.arange(1,h+1),nt)),'Wrong targets');y[i+j,:nt,:h]=torch.from_numpy((xy[ix].reshape(nt,h,2)-p.release[:nt,None])*(-1 if p.left else 1))
                if have[j]:
                    for a,idx in zip(ARMS,ticks[j],strict=True):ends[a][int(p.motion.shape[1]-1-idx)]+=1
            i+=len(ss)
        for t in ('input','output'):
            name=f'data/raw/train/{t}_2023_w{w:02}.csv';rawhash[name]=files[name]
        print('Prepared week',w,'of 16;',i,'plays',flush=True)
    mass=req.sum(1)*hs;check(keys==list(f.sort_values('week',kind='stable')[KEY[:2]].itertuples(index=False,name=None)) and len(keys)==12544 and int(mass.sum())==498849,'Changed fitting cohort');return (now,old,act,req,ok,hs,y),dict(plays=i,frames=int(mass.sum()),eligible_plays=int(ok.sum()),eligible_frames=int(mass[ok].sum()),end_lags={a:dict(v) for a,v in ends.items()},raw=rawhash,order_sha256=hashlib.sha256(np.asarray(keys,'<i8').tobytes()).hexdigest())


def fit(run):
    bound=pins();run.mkdir(parents=True,exist_ok=False);source,norm=common.gaussian();clock=torch.arange(48);mu,sd=common.physical(norm);start=time.monotonic();(current,older,act,req,ok,h,y),cohort=training(source,norm);receipts={}
    for a in ARMS:
        torch.manual_seed(37);head=HistoryUpdate();opt=torch.optim.AdamW(head.parameters(),lr=.0005,weight_decay=.0001);history=[];orderhash=hashlib.sha256();updates=0
        for ep in range(3):
            perm=np.random.default_rng(20261128+ep).permutation(len(h));orderhash.update(perm.tobytes());rows=0;sse=0.
            for ix in perm.reshape(-1,64):
                state=head(current[ix],older[a][ix],ok[ix],act[ix]);choose=req[ix];mask=clock<h[ix,None].expand(-1,22)[choose][:,None]
                if updates==0:check(torch.equal(state,current[ix]),'Nonzero initial correction')
                pred=common.predict_packed(source,state,act[ix],choose)*sd+mu;loss=(pred[mask]-y[ix][choose][mask]).square().mean();check(torch.isfinite(loss),'Nonfinite training loss');opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),10.,error_if_nonfinite=True);opt.step();n=int(mask.sum());rows+=n;sse+=loss.detach().item()*n;updates+=1
            check(rows==498849,'Lost supervised frames');history.append(sse/rows);print(a,ep+1,'/3; updates',updates,'loss',history[-1],flush=True)
        ck=run/(a+'.pt');torch.save(dict(state=head.state_dict(),arm=a,source=common.GAUSSIAN_SHA,protocol=PROTO),ck);receipts[a]=dict(weights=sha(ck),parameters=sum(p.numel() for p in head.parameters()),order=orderhash.hexdigest(),mse=history,updates=updates)
    check(receipts['fixed']['order']==receipts['event']['order'] and all(r['updates']==588 for r in receipts.values()),'Unmatched exposures');dump(run/'fit.json',dict(pins=bound,cohort=cohort,arms=receipts,torch=str(torch.__version__),threads=torch.get_num_threads(),seconds=time.monotonic()-start))


@torch.inference_mode()
def forecast(run):
    r=read(run/'fit.json');check(r['pins']==pins(),'Sources changed');source,norm=common.gaussian();mu=np.array([norm['target_mean'][c] for c in ('dx','dy')]);sd=np.array([norm['target_std'][c] for c in ('dx','dy')]);heads={};rows=[]
    for a in ARMS:
        ck=rd.serving.load_pinned(run/(a+'.pt'),r['arms'][a]['weights']);check((ck['arm'],ck['source'],ck['protocol'])==(a,common.GAUSSIAN_SHA,PROTO),'Head identity mismatch');net=HistoryUpdate().eval();net.load_state_dict(ck['state']);heads[a]=net
    f,files=rd.roster('validation')
    for w,g in f.groupby('week'):
        for ss in batched(rd.raw_table('input',w,g,files),g):
            cur,extra,act,rq,ok,ticks=tokens(source,norm,ss);zs={'original':cur,**{a:head(cur,extra[a],ok,act) for a,head in heads.items()}};pt={a:common.predict_packed(source,z,act,rq).double().numpy()*sd+mu for a,z in zs.items()};start=0
            for j,(game,play,p) in enumerate(ss):
                n,h=p.targets,p.horizon;z=dict(game_id=game,play_id=play,nfl_id=np.repeat(p.ids[:n],h),frame_id=np.tile(np.arange(1,h+1),n),week=w,eligible=bool(ok[j]),fixed_lag=(p.motion.shape[1]-1-ticks[j][0] if ok[j] else -1),event_lag=(p.motion.shape[1]-1-ticks[j][1] if ok[j] else -1));sl=slice(start,start+n);start+=n
                for a,v in pt.items():z[a+'_x'],z[a+'_y']=(p.release[:n,None]+(-1 if p.left else 1)*v[sl,:h]).reshape(-1,2).T
                rows.append(pd.DataFrame(z))
            check(start==int(rq.sum()),'Invalid packed players')
    tab=pd.concat(rows).sort_values(KEY,ignore_index=True);check(len(tab)==62758 and not tab.duplicated(KEY).any(),'Incorrect forecast keys');fp=run/'points.parquet';check(not fp.exists(),'Already sealed');tab.to_parquet(fp,index=False);dump(run/'seal.json',dict(fit_sha256=sha(run/'fit.json'),table_sha256=sha(fp),rows=len(tab)))


def score(run,out):
    fitrec=read(run/'fit.json');seal=read(run/'seal.json');p=run/'points.parquet';q=ROOT/'runtime/objective_transport/forecasts.parquet';check(fitrec['pins']==pins() and seal['fit_sha256']==sha(run/'fit.json') and seal['table_sha256']==sha(p) and sha(q)==REF,'Changed source');s=score_utils;f=pd.read_parquet(p);base=pd.read_parquet(q);truth,raw=s.read_truth(json.loads(s.checked_bytes(s.SNAPSHOT,s.SNAPSHOT_HASH)));check(f[KEY+['week']].equals(base[KEY+['week']]) and f[KEY].equals(truth[KEY]) and len(f)==62758 and f.game_id.nunique()==32 and len(f[KEY[:2]].drop_duplicates())==1559,'Unexpected scoring universe');y=truth[['x','y']].to_numpy();paths={a:s.xy(f,a) for a in ('original',*ARMS)};elig=f.eligible.to_numpy();check(all(np.array_equal(paths[a][~elig],paths['original'][~elig]) for a in ARMS),'Uncovered plays changed');delta=float(np.abs(paths['original']-s.xy(base,'gaussian')).max());paths.update({'blend_'+a:(p+s.xy(base,'integrated'))/2 for a,p in list(paths.items())});e={a:s.squared_errors(p-y) for a,p in paths.items()};check(delta<=2e-4 and abs(s.pooled_rmse(e['blend_original'])-.4706903013433474)<=2e-6,'Baseline raw parity failed');stats={};tables=[]
    for name,m in dict(all=np.ones(len(y),bool),eligible=elig,week17=f.week==17,week18=f.week==18,receivers=truth.player_role=='Targeted Receiver',late_defenders=(truth.player_role=='Defensive Coverage')&(f.frame_id>10)).items():
        groups=f.game_id[m];by=pd.DataFrame(dict(game=groups.to_numpy(),rows=1,**{a:v[m] for a,v in e.items()})).groupby('game').sum();tables.append(by.reset_index().assign(scope=name));pairs={}
        for pre in ('','blend_'):
            for ref in ('fixed','original'):
                a,b=pre+'event',pre+ref;pairs[a+'_vs_'+b]=dict(**s.paired_game_bootstrap(e[a][m],e[b][m],groups,2000,0),games_won=int((by[a]<by[b]).sum()))
        stats[name]=dict(rows=int(m.sum()),rmse={a:s.pooled_rmse(v[m]) for a,v in e.items()},pairs=pairs)
    out.mkdir(parents=True,exist_ok=False);pd.concat(tables).to_csv(out/'games.csv',index=False,float_format='%.17g');main=stats['all'];play=f.drop_duplicates(KEY[:2]);dump(out/'result.json',dict(fit=fitrec,seal=seal,reference=REF,raw=raw,max_parity_delta=delta,stats=stats,eligible_plays=int(play.eligible.sum()),eligible_rows=int(elig.sum()),end_lags={a:{str(k):int(v) for k,v in play.loc[play.eligible,a+'_lag'].value_counts().items()} for a in ARMS},practical_screen=main['pairs']['blend_event_vs_blend_original']['improvement_yards']>=.005 and main['pairs']['blend_event_vs_blend_fixed']['ci95_low_yards']>0,target_met=main['rmse']['blend_event']<=.45,games_sha=sha(out/'games.csv')));print(json.dumps(main,indent=2))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('phase',choices=['fit','forecast','score']);cli.add_argument('run',type=Path);cli.add_argument('--output',type=Path);a=cli.parse_args();check(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and len(os.sched_getaffinity(0))<=8,'Only local CPU');torch.set_num_threads(len(os.sched_getaffinity(0)));torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    if a.phase=='fit':fit(a.run)
    elif a.phase=='forecast':forecast(a.run)
    else:score(a.run,a.output)
