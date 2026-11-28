"""Score sealed candidate views and bound their convex mixtures per player-frame."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT))
from research.receiver_goal_response.predict import PROTO,WEIGHTS,RAW,KEYS,check,sha,dump
from research.energy_seed_mean import evaluate as stats

REFERENCE='a295a3b87514472cefb42855a58a21281d817b34a15865930f0cc1bf23731f60'


def triangle_dist2(y,a,b,c):
    """Return the squared distance to a triangle, including segments and point triangles."""
    def det(x,z):return x[:,0]*z[:,1]-x[:,1]*z[:,0]
    def segment(x,z):
        edge=z-x;length=np.einsum('ij,ij->i',edge,edge);inner=np.einsum('ij,ij->i',y-x,edge)
        frac=np.clip(np.divide(inner,length,out=np.zeros_like(inner),where=length>0),0,1)
        return np.square(y-x-frac[:,None]*edge).sum(1)
    u=b-a;v=c-a;w=y-a;d=det(u,v);tol=32*np.finfo(float).eps*np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1)
    regular=np.abs(d)>tol;orient=np.sign(d);p=orient*det(w,v);q=orient*det(u,w)
    inside=regular&(p>=0)&(q>=0)&(p+q<=np.abs(d));closest=np.minimum.reduce([segment(a,b),segment(a,c),segment(b,c)])
    return np.where(inside,0.,closest),~regular


def constrained_reference(y,a,b,c):
    E=np.column_stack((b-a,c-a));w=y-a
    # The original objective contains a constant ||w||². For near-coincident
    # forecasts its changes can fall below SLSQP's absolute stopping threshold.
    # Remove the constant and scale the quadratic; neither changes the minimizer.
    gram=E.T@E; linear=2*E.T@w
    scale=max(float(np.abs(gram).max()),float(np.abs(linear).max()),1e-30)
    def fun(z):return (z@gram@z-linear@z)/scale
    r=minimize(fun,[1/3,1/3],jac=lambda z:(2*gram@z-linear)/scale,method='SLSQP',bounds=[(0.,1.)]*2,
               constraints=[dict(type='ineq',fun=lambda z:1-z.sum(),jac=lambda z:np.array([-1.,-1.]))],options={'ftol':1e-13,'maxiter':200})
    check(r.success,'Independent convex solve failed: '+r.message);return float(np.square(E@r.x-w).sum())


def score(run):
    check(sha(HERE/'protocol.md')==PROTO,'Protocol differs'); points=[];seals=[]
    for w in RAW:
        for k in range(4):
            d=run/f'w{w}_{k}';s=json.loads((d/'seal.json').read_bytes());p=d/'points.parquet';f=pd.read_parquet(p)
            check((s['week'],s['part'],s['shards'],s['protocol'],s['source'],s['weights'],s['input'],s['points'])==(w,k,4,PROTO,sha(HERE/'predict.py'),WEIGHTS,RAW[w],sha(p)) and s['landlock']>0 and s['rows']==len(f),'Changed release shard')
            points.append(f);seals.append(s)
    f=pd.concat(points).sort_values(KEYS,ignore_index=True);ref=ROOT/'runtime/objective_transport/forecasts.parquet';check(sha(ref)==REFERENCE,'Wrong incumbent');archive=pd.read_parquet(ref);check(f[KEYS+['week']].equals(archive[KEYS+['week']]),'Native release universe changed')
    y,raw=stats.read_truth(json.loads(stats.checked_bytes(stats.SNAPSHOT,stats.SNAPSHOT_HASH)));receiver=y.player_role.eq('Targeted Receiver').to_numpy(); check(f[KEYS+['week']].equals(y[KEYS+['week']]) and not f.duplicated(KEYS).any() and np.array_equal(f.receiver,receiver) and (len(f),f.game_id.nunique(),sum(z['plays'] for z in seals))==(62758,32,1559),'Raw keys or roles differ');truth=y[['x','y']].to_numpy();v={n:stats.xy(f,n) for n in ('native','plus','minus')};v['symmetric']=(v['plus']+v['minus'])*.5
    check(all(np.array_equal(z[receiver],v['native'][receiver]) for z in v.values()),'Receiver forecasts changed');parity=float(np.abs(v['native']-stats.xy(archive,'direct_mean')).max());err={n:np.square(pt-truth).sum(1) for n,pt in v.items()};n=len(f);total=err['native'].sum();needed=total-2*n*.45**2;check(parity<.0002 and abs(np.sqrt(total/(2*n))-.4706903013433474)<.000002,'Incumbent parity failed')
    dsq,degenerate=triangle_dist2(truth,v['native'],v['plus'],v['minus']);check(np.all(dsq<=np.minimum.reduce([err[k] for k in ('native','plus','minus')])+1e-12),'Oracle worse than a vertex')
    rng=np.random.default_rng(311);ix=np.r_[rng.choice(np.where(~receiver)[0],128,replace=False),rng.choice(np.where(receiver)[0],8,replace=False)];max_diff=max(abs(constrained_reference(truth[j],v['native'][j],v['plus'][j],v['minus'][j])-dsq[j]) for j in ix);check(max_diff<1e-8,'Triangle projection disagrees with independent SLSQP')
    groups={};tables=[];mismatch=f.miss_yards.to_numpy();late=(~receiver)&(f.frame_id.to_numpy()>10); masks={'all':np.ones(n,bool),'week17':f.week.eq(17),'week18':f.week.eq(18),'late_defenders':late,'receivers':receiver}
    for bucket,select in [('le1',mismatch<=1),('1to3',(mismatch>1)&(mismatch<=3)),('gt3',mismatch>3)]:
        masks['defenders_'+bucket]=(~receiver)&select;masks['late_defenders_'+bucket]=late&select
    for name,mask in masks.items():
        ids=f.game_id[mask];m=int(mask.sum());check(m>0,'Empty registered scope');e={k:z[mask] for k,z in err.items()};sums=pd.DataFrame(dict(game_id=ids.to_numpy(),rows=1,**e)).groupby('game_id').sum();tables.append(sums.reset_index().assign(scope=name));ss=float(e['native'].sum());groups[name]=dict(rows=m,games=len(sums),plays=f.loc[mask,KEYS[:2]].drop_duplicates().shape[0],rmse={k:float(np.sqrt(z.mean()/2)) for k,z in e.items()},sse_fraction=ss/total,subset_rmse_needed_if_others_fixed=float(np.sqrt((ss-needed)/(2*m))) if ss>=needed else None,hindsight_triangle_rmse=float(np.sqrt(dsq[mask].mean()/2)))
        if name in ('all','week17','week18','late_defenders'):
            groups[name]['pairs']={a+'_vs_'+b:dict(**stats.paired_game_bootstrap(e[a],e[b],ids,2000,0),games_won=int((sums[a]<sums[b]).sum())) for a,b in [('plus','native'),('minus','native'),('plus','minus')]}
    dest=run/'fixed_final';dest.mkdir(exist_ok=False);games=pd.concat(tables,ignore_index=True);games.to_csv(dest/'games.csv',index=False,float_format='%.17g');top=games[games.scope=='all'].nlargest(5,'native');output=dict(protocol=PROTO,score_source=sha(Path(__file__)),seals=seals,raw=raw,original_max_delta=parity,triangle_slsqp_rows=len(ix),triangle_slsqp_max_delta_yd2=float(max_diff),degenerate_rows=int(degenerate.sum()),degenerate_defender_rows=int((degenerate&~receiver).sum()),top5_game_sse_fraction=float(top.native.sum()/total),top5_game_ids=list(map(int,top.game_id)),scopes=groups,games_sha256=sha(dest/'games.csv'),primary_meets_target=groups['all']['rmse']['plus']<=.45,convex_family_cannot_reach_goal=groups['all']['hindsight_triangle_rmse']>.45);dump(dest/'result.json',output);print(json.dumps(groups['all'],indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);score(p.parse_args().run)
