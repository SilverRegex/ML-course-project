"""Use four training-only flight frames to make game-excluded soft labels."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT))
from research.paired_trajectory_risk import study as prior
from research.in_game_motion.screen import TEACHER,TEACHER_PATH,folds
from research.energy_seed_mean import evaluate as metrics

PROTO='a929588329d14f2d30f6d52353f968e517b8e4420114f43efdda41ec86977883'
FOLD_HASH='a93ea6e07364c84bf9467e1031dcbca3880ec9779c293275068c5e4968d603d2'
KEY=prior.KEY;ARMS=('raw','release','prefix');check,sha,read,dump=metrics.check,metrics.sha,metrics.read,metrics.dump


def design(pred, release, sign, h, frame, starts, track, prefix2, prefix4, privileged):
    """No access to the true later target; prefix arrays are one vector per track."""
    k=track; t=frame*.1; duration=.1*h[k]; fourth=starts[k]+np.minimum(3,h[k]-1)
    delta=(pred-release)*sign[:,None]; lead=(pred-pred[fourth])*sign[:,None]
    x=np.column_stack((duration,t,t/duration,delta,lead));
    if privileged:x=np.column_stack((x,prefix2[k],prefix4[k],(prefix4[k]-prefix2[k])*(t-.4)[:,None],np.linalg.norm(prefix4[k],axis=1)))
    return x


def ridge(x,y,q):
    center=x.mean(0);scale=x.std(0).clip(.001);z=(x-center)/scale;c=y.mean(0)
    a=z.T@z+.01*len(z)*np.eye(z.shape[1]);coef=np.linalg.solve(a,z.T@(y-c));return c+(q-center)/scale@coef


def labels(w, keys, base):
    manifest,roster=folds.inputs();truth_table=folds.raw_rows(roster,manifest,folds.RAW,coordinates=True);fpath=ROOT/'research/crossfit_champion/game_folds.json'
    check(sha(TEACHER_PATH)==TEACHER and sha(fpath)==FOLD_HASH,'Game-excluded teacher identity mismatch');t=pd.read_parquet(TEACHER_PATH).set_index(KEY,verify_integrity=True);idx=pd.MultiIndex.from_frame(keys[KEY]);truth_table=truth_table.set_index(KEY,verify_integrity=True);check(len(t)==len(truth_table)==len(idx)==498849 and idx.is_unique and idx.isin(t.index).all() and idx.isin(truth_table.index).all(),'Training roster differs');t=t.loc[idx];truth=truth_table.loc[idx,['x','y']].to_numpy();pred=t[['pred_x','pred_y']].to_numpy()
    mp=ROOT/'runtime/origin_innovation/extraction/manifest.json';check(sha(mp)==prior.MAN,'Wrong release cache');fp=mp.parent/'train_features.parquet';check(sha(fp)==read(mp)['artifacts'][fp.name],'Changed release positions');meta=pd.read_parquet(fp,columns=KEY+['release_x','release_y','play_direction','player_role']).set_index(KEY,verify_integrity=True).loc[idx];rel=meta[['release_x','release_y']].to_numpy();check(np.array_equal(rel,rel[w.row_starts[:-1]][w.track]) and np.array_equal(np.where(meta.play_direction=='left',-1,1),w.sign[w.track]) and np.array_equal(meta.player_role=='Defensive Coverage',w.defender[w.track]),'Changed roles/directions/anchors')
    sign=w.sign[w.track];err=(truth-pred)*sign[:,None];track=w.track;frame=w.t;h=w.h;starts=w.row_starts[:-1];ok=h>=5;p2=np.zeros((len(h),2));p4=p2.copy();p2[ok]=err[starts[ok]+1];p4[ok]=err[starts[ok]+3];late=frame>4;x0=design(pred,rel,sign,h,frame,starts,track,p2,p4,False);x1=design(pred,rel,sign,h,frame,starts,track,p2,p4,True);gids=keys.game_id.to_numpy();parents=read(fpath)['folds']; fold=t.fold.to_numpy();band=np.digitize(frame,[11,21]);defs=w.defender[track];seen=np.zeros(len(truth),dtype=np.int8);soft={a:np.zeros_like(truth) for a in ('release','prefix')};records=[]
    for row in parents:
        games=sorted(row['held_out_games']);parent=row['fold'];check(len(games)==80 and not set(games)&set(row['training_games']) and np.array_equal(fold==parent,np.isin(gids,games)),'Game overlap with training backbone')
        for j in (0,1):
            fitgames,heldgames=games[j::2],games[1-j::2];fit=np.isin(gids,fitgames);held=np.isin(gids,heldgames);check(not (fit&held).any() and len(heldgames)==40,'Overlapping nuisance fits');n=0
            for d in (False,True):
                for z in (0,1,2):
                    subset=late&(defs==d)&(band==z);train=fit&subset;test=held&subset;check(train.sum()>20 and test.any(),'Empty conditioning group');seen[test]+=1;n+=int(test.sum())
                    for name,x in [('release',x0),('prefix',x1)]:soft[name][test]=ridge(x[train],err[train],x[test])
            records.append(dict(parent=parent,fit_games=fitgames,held_games=heldgames,late_rows=n))
    check(np.array_equal(seen,late.astype('int8')),'Held soft label coverage differs'); targets={};diag={}
    for a in ARMS:
        ref=truth.copy()
        if a!='raw':ref[late]=.5*truth[late]+.5*(pred[late]+soft[a][late]*sign[late,None]);diag[a]=float(np.sqrt(np.square(err[late]-soft[a][late]).mean()))
        check(np.array_equal(ref[~late],truth[~late]) and np.isfinite(ref).all(),'Invalid softened target');rescale=(ref-base)*sign[:,None];packed=torch.zeros(len(h),48,2,dtype=torch.float64);packed[track,frame-1]=torch.from_numpy(rescale);targets[a]=packed
    return targets,dict(teacher=TEACHER,folds=FOLD_HASH,early_rows=int((~late).sum()),late_rows=int(late.sum()),raw_huber_late_rmse=float(np.sqrt(np.square(err[late]).mean())),teacher_late_rmse=diag,regressions=records,train_key_sha256=folds.key_hash(keys))


def fit(run):
    run.mkdir(parents=True,exist_ok=False);w,keys,base,_,shards=prior.data('training');targets,record=labels(w,keys,base);dump(run/'teacher.json',record);print('Training-only teacher checks:',record['teacher_late_rmse'],flush=True)
    mu=w.x.double().mean(0).float();sd=w.x.double().std(0,correction=0).clamp_min(.001).float();h=torch.from_numpy(w.h);fits={}
    for a in ARMS:
        torch.manual_seed(37);m=prior.Head(mu,sd);opt=torch.optim.AdamW(m.parameters(),lr=.0005,weight_decay=.0001);digest=hashlib.sha256();epochs=[]
        for ep in range(6):
            ix=np.random.default_rng(20261128+ep).permutation(len(h));digest.update(ix.astype('<i8').tobytes());rows=0;steps=0
            for i in range(0,len(h),256):
                k=ix[i:i+256];mask=torch.arange(48)[None]<h[k,None];out=m(w.x[k],h[k]).double()[mask];loss=(out-targets[a][k][mask]).square().mean();check(torch.isfinite(loss),'Nonfinite student loss');opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),10.,error_if_nonfinite=True);opt.step();rows+=int(mask.sum()); steps+=1
            check(rows==498849 and steps==(len(h)+255)//256,'Dropped training targets');epochs.append(dict(steps=steps,rows=rows)); print(a,ep+1,'/6',flush=True)
        path=run/(a+'.pt');torch.save(dict(arm=a,protocol=PROTO,state=m.state_dict()),path);fits[a]=dict(sha256=sha(path),order=digest.hexdigest(),epochs=epochs,parameters=sum(p.numel() for p in m.parameters()))
    check(len({r['order'] for r in fits.values()})==1,'Unmatched ordering');dump(run/'fit.json',dict(protocol=PROTO,study=sha(Path(__file__)),teacher=sha(run/'teacher.json'),integrated=prior.INPUTS['training'],shards=shards,arms=fits))


@torch.inference_mode()
def predict(run):
    r=read(run/'fit.json');check(r['study']==sha(Path(__file__)) and r['protocol']==PROTO and r['teacher']==sha(run/'teacher.json'),'Training artifacts changed');w,f,i,g,_=prior.data('validation'); h=torch.from_numpy(w.h);mask=torch.arange(48)[None]<h[:,None];f=f.copy();f[['integrated_x','integrated_y']]=i;f[['gaussian_x','gaussian_y']]=g
    for a,s in r['arms'].items():
        p=run/(a+'.pt');check(sha(p)==s['sha256'],'Changed student');ck=torch.load(p,weights_only=True,map_location='cpu');check((ck['arm'],ck['protocol'])==(a,PROTO),'Wrong state');m=prior.Head(torch.zeros(292),torch.ones(292)).eval();m.load_state_dict(ck['state']);f[[a+'_x',a+'_y']]=i+w.sign[w.track,None]*m(w.x,h).double()[mask].numpy()
    f=f.sort_values(KEY,ignore_index=True);p=run/'points.parquet';check(not p.exists() and len(f)==62758 and not f.duplicated(KEY).any() and np.isfinite(f.to_numpy()).all(),'Invalid inference roster');f.to_parquet(p,index=False);dump(run/'seal.json',dict(points=sha(p),fit=sha(run/'fit.json')))


def score(run):
    rec=read(run/'seal.json');check(rec['points']==sha(run/'points.parquet') and rec['fit']==sha(run/'fit.json'),'Changed predictions');f=pd.read_parquet(run/'points.parquet');truth,raw=metrics.read_truth(json.loads(metrics.checked_bytes(metrics.SNAPSHOT,metrics.SNAPSHOT_HASH)));ref=ROOT/'runtime/objective_transport/forecasts.parquet';check(sha(ref)==prior.PREVIOUS,'Changed operating baseline');old=pd.read_parquet(ref);check(f[KEY].equals(truth[KEY]) and f[KEY].equals(old[KEY]) and len(f)==62758 and f.game_id.nunique()==32 and len(f[KEY[:2]].drop_duplicates())==1559,'Raw keys differ');y=truth[['x','y']].to_numpy();g=metrics.xy(f,'gaussian');ix=metrics.xy(f,'integrated');check(np.abs(ix-metrics.xy(old,'integrated')).max()<.0002 and np.abs(g-metrics.xy(old,'gaussian')).max()<.0002,'Wrong native members');points={a:metrics.xy(f,a) for a in (*ARMS,'integrated')};points.update({'pair_'+a:(v+g)/2 for a,v in list(points.items())});errs={a:np.square(z-y).sum(1) for a,z in points.items()};results={};tables=[]
    for name,mask in dict(all=np.ones(len(f),bool),week17=truth.week==17,week18=truth.week==18,receivers=truth.player_role=='Targeted Receiver',late_defenders=(truth.player_role=='Defensive Coverage')&(f.frame_id>10)).items():
        ids=f.game_id[mask];ss=pd.DataFrame(dict(game_id=ids.to_numpy(),rows=1,**{a:v[mask] for a,v in errs.items()})).groupby('game_id').sum();tables.append(ss.reset_index().assign(scope=name));results[name]=dict(rows=int(mask.sum()),rmse={a:metrics.pooled_rmse(v[mask]) for a,v in errs.items()},pairs={pre+'prefix_vs_'+pre+b:dict(**metrics.paired_game_bootstrap(errs[pre+'prefix'][mask],errs[pre+b][mask],ids,2000,0),wins=int((ss[pre+'prefix']<ss[pre+b]).sum())) for pre in ('','pair_') for b in ('raw','release','integrated')})
    pooled=results['all']['rmse'];check(abs(pooled['pair_integrated']-.4706903013433474)<2e-6,'Unmodified pooled baseline changed');dest=run/'fixed_final';dest.mkdir(exist_ok=False);pd.concat(tables).to_csv(dest/'games.csv',index=False,float_format='%.17g');dump(dest/'result.json',dict(protocol=PROTO,training=read(run/'fit.json'),teacher=read(run/'teacher.json'),seal=rec,scopes=results,raw=raw,games=sha(dest/'games.csv'),primary_meets_target=pooled['pair_prefix']<=.45));print(json.dumps(results['all'],indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('stage',choices=('fit','predict','score'));ap.add_argument('run',type=Path);a=ap.parse_args();check(os.getenv('CUDA_VISIBLE_DEVICES')=='' and sha(HERE/'protocol.md')==PROTO and sha(Path(prior.__file__))=='f869c80bd5c061f7b30fe04ea1d7ef9e6196c941b0c6959de0aa6d6fc401dc01','CPU/protocol/model changed');torch.set_num_threads(min(4,len(os.sched_getaffinity(0))));torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);{'fit':fit,'score':score,'predict':predict}[a.stage](a.run)
