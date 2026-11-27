"""Run the registered whole-game timing decision screen without fitting to development games."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

from solve import solve

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PARENT=ROOT/'research/route_timing'
sys.path.insert(0,str(PARENT))
import screen as parent

PINS={HERE/'protocol.md':'2b648146a14a1088d4167b8c5944b0663010a3dd21d40ecf38599177ada0442a',
      PARENT/'screen.py':'cf60d69a2ff0027f0e3c33d19640a6bfabd25e3afe53c2e795fa2c0fcbd86e59',
      PARENT/'warp.py':'81d784860f85b2df39735e763e6f0f307165b4276f4ff1e0bb3707db4007c530',
      PARENT/'training_result.json':'501bff77c448e4740c6332a4d088da81ae6029d49d217041387f5ad8c97165ae'}


def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def dump(p,val):
    with p.open('x') as f:json.dump(val,f,indent=2,allow_nan=False);f.write('\n')


def changes(c):
    for h in np.unique(c.h[c.eligible]):
        sel=np.flatnonzero(c.h[c.eligible]==h);tr=c.eligible[sel];xy=c.packed[tr,:h]
        d=np.stack([parent.retime(xy,k)-xy[:,10:] for k in parent.GRID],axis=1)
        yield sel,tr,h,d


def gram(c):
    g=np.empty((len(c.eligible),len(parent.GRID),len(parent.GRID)))
    for sel,tr,h,d in changes(c):
        m=d.reshape(len(tr),len(parent.GRID),-1);g[sel]=m@m.transpose(0,2,1)
    np.testing.assert_allclose(g.diagonal(axis1=1,axis2=2),c.norm,atol=1e-10,rtol=1e-12)
    return g


def decisions(train,targets,true_cross,g,fit,c,dev_g,query,seed):
    model=parent.fit_ridge(train.x[fit],targets[fit]);mu,sd,ic,beta=model
    cross=(((c.x[query]-mu)/sd)@beta+ic)*np.sqrt(c.norm[query])
    weights,diag=solve(dev_g[query],cross)
    constant,cd=solve(g[fit].sum(0,keepdims=True),true_cross[fit].sum(0,keepdims=True));hard=parent.choose(c.x[query],c.norm[query],model)
    shuffle=parent.shuffled(np.arange(len(weights)),c.h[c.eligible[query]],seed)
    return {'conditional':weights,'shuffled':weights[shuffle], 'hard':np.eye(len(parent.GRID))[hard],
            'unconditional':np.broadcast_to(constant,weights.shape)}, {'conditional':diag,'unconditional':cd}


def forecasts(c,weights):
    predictions={'identity':c.xy,**{name:c.xy.copy() for name in weights}}
    for sel,tr,h,d in changes(c):
        rows=c.starts[tr,None]+np.arange(10,h)
        for name,w in weights.items():predictions[name][rows]+=np.einsum('nk,nkhc->nhc',w[sel],d)
    untouched=~(c.defender[c.tr]&(c.step>10))
    if not all(np.array_equal(x[untouched],c.xy[untouched]) and np.isfinite(x).all() for x in predictions.values()):raise ValueError('Invalid forecast or fallback')
    return predictions


def seal(c,predictions,output,split):
    t=pd.DataFrame(c.keys[c.tr],columns=parent.TRACK);t['frame_id']=c.step
    if t.duplicated(parent.KEY).any():raise ValueError('Duplicate forecast key')
    for name,xy in predictions.items():t[[name+'_x',name+'_y']]=xy
    path=output/(split+'_forecasts.parquet');t.to_parquet(path,index=False,compression='zstd');sha=digest(path)
    dump(output/(split+'_seal.json'),{'rows':len(t),'sha256':sha,'arms':list(predictions)})
    reread=pd.read_parquet(path); pd.testing.assert_frame_equal(t,reread,check_exact=True)
    return sha


def score(c,y,xy,out,split):
    games=c.keys[c.tr,0];late=c.defender[c.tr]&(c.step>10);end=c.step==c.h[c.tr];errs={k:((v-y)**2).sum(1) for k,v in xy.items()};scores={};by_game=[]
    for name,mask in {'all':np.ones(len(y),bool),'late_defenders':late,'endpoints':end,'late_defender_endpoints':end&late}.items():
        g=pd.DataFrame(dict(game_id=games[mask],n=1,**{k:e[mask] for k,e in errs.items()})).groupby('game_id').sum();by_game.append(g.assign(subset=name).reset_index())
        idx=np.random.default_rng(0).integers(0,len(g),size=(2000,len(g)));den=2*g.n.to_numpy()[idx].sum(1);rmse={k:float(np.sqrt(e[mask].mean()/2)) for k,e in errs.items()};pairs={}
        for other in xy:
            if other=='conditional':continue
            gain=np.sqrt(g[other].to_numpy()[idx].sum(1)/den)-np.sqrt(g.conditional.to_numpy()[idx].sum(1)/den)
            pairs[other]={'gain':rmse[other]-rmse['conditional'],'ci':np.quantile(gain,[.025,.975]).tolist(),'wins':int((g[other]>g.conditional).sum())}
        scores[name]=dict(rows=int(mask.sum()),games=len(g),rmse=rmse,conditional_vs=pairs)
    pd.concat(by_game,ignore_index=True).to_csv(out/(split+'_games.csv'),index=False);return scores,errs


def main(output):
    output.mkdir(parents=True,exist_ok=False);start=time.monotonic(); parent.configure()
    if any(digest(p)!=h for p,h in PINS.items()):raise ValueError('Registered code or upstream evidence changed')
    c=parent.load('training');y=parent.native_truth(c,'training');target,_=parent.hindsight(c,y);g=gram(c);b=target*np.sqrt(c.norm)
    ref=json.loads((PARENT/'training_result.json').read_bytes());folds={int(game):int(r['fold']) for r in ref['folders'] for game in r['held_games']}
    eligible_folds=np.array([folds[i] for i in c.keys[c.eligible,0]]);rowfold=np.array([folds[i] for i in c.keys[c.tr,0]]);w={};diags={}
    if len(folds)!=240 or len(y)!=498849:raise ValueError('Unexpected training cohort')
    for k in range(5):
        test=eligible_folds==k; fit=~test
        if len(set(c.keys[c.eligible[fit],0]))!=192 or len(set(c.keys[c.eligible[test],0]))!=48:raise ValueError('Wrong fold membership')
        a,diags[str(k)]=decisions(c,target,b,g,fit,c,g,test,912+k)
        for name,weight in a.items():w.setdefault(name,np.zeros_like(b))[test]=weight
    hard=pd.read_parquet(parent.OUT/'training_choices.parquet');np.testing.assert_array_equal(hard[parent.TRACK].to_numpy(),c.keys[c.eligible]);np.testing.assert_array_equal(hard.learned,w['hard'].argmax(1))
    w['oracle'],diags['oracle']=solve(g,b);xy=forecasts(c,w);scores,e=score(c,y,xy,output,'training')
    for name,orig in [('identity','identity'),('hard','learned')]:
        if abs(scores['all']['rmse'][name]-ref['scores']['all']['rmse_yards'][orig])>1e-12:raise ValueError('Hard or native replay mismatch')
    fold_gains=[float(np.sqrt(e['identity'][rowfold==k].mean()/2)-np.sqrt(e['conditional'][rowfold==k].mean()/2)) for k in range(5)]
    cmp=scores['all']['conditional_vs'];gate=bool(all(cmp[k]['ci'][0]>0 for k in ('identity','hard')) and cmp['unconditional']['gain']>0 and sum(i>0 for i in fold_gains)>=4)
    rec=dict(training_scores=scores,fold_gains=fold_gains,training_gate=gate,training_fallback_rows=int((~(c.defender[c.tr]&(c.step>10))).sum()),tracks=len(c.eligible),solver=diags,
             protocol_sha256=PINS[HERE/'protocol.md'],upstream_sha256={str(p.relative_to(ROOT)):h for p,h in PINS.items()},code_sha256={p.name:digest(p) for p in (Path(__file__),HERE/'solve.py')},
             training_games_sha256=digest(output/'training_games.csv'))
    np.savez_compressed(output/'training_weights.npz',keys=c.keys[c.eligible],held_fold=eligible_folds,**w);rec['training_weights_sha256']=digest(output/'training_weights.npz')
    print(json.dumps({'stage':'training_screen','gate':gate,'scores':scores['all'],'fold_gains':fold_gains}),flush=True)
    if gate:
        dev=parent.load('validation');dg=gram(dev);a,debug=decisions(c,target,b,g,np.ones(len(b),bool),dev,dg,np.ones(len(dg),bool),917)
        pred=forecasts(dev,a);rec['development_forecast_sha256']=seal(dev,pred,output,'development');truth=parent.native_truth(dev,'validation')
        if len(truth)!=62758:raise ValueError('Incomplete development cohort')
        rec['development_scores'],_=score(dev,truth,pred,output,'development');rec['dev_solver']=debug
    rec.update(development_scored=gate,wall_seconds=time.monotonic()-start);dump(output/'result.json',rec)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);main(p.parse_args().output)
