"""Hindsight only: project raw outcomes on the convex hull of four sealed trajectory proposals."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
KEY = ['game_id','play_id','nfl_id','frame_id']


def check(ok,message):
    if not ok: raise ValueError(message)


def sha(f):
    with f.open('rb') as s: return hashlib.file_digest(s,'sha256').hexdigest()


def solve(G, b):
    """Minimize w'Gw - 2b'w on the probability simplex for each group."""
    k = G.shape[-1]; n = len(b); best=np.full(n,np.inf); wbest=np.zeros_like(b)
    for size in range(1,k+1):
        for support in itertools.combinations(range(k),size):
            base,*rest=support; w=np.zeros_like(b); w[:,base]=1
            if rest:
                basis=np.eye(k)[rest]-np.eye(k)[base]; H=basis@G@basis.T
                rhs=(b-G[:,:,base])@basis.T
                coords=(np.linalg.pinv(H,rcond=1.e-12,hermitian=True)@rhs[...,None])[...,0]
                w[:,rest]=coords; w[:,base]-=coords.sum(1)
            feasible=w.min(1)>=-1.e-9; w=w.clip(min=0); w/=w.sum(1,keepdims=True)
            val=np.einsum('ni,nij,nj->n',w,G,w)-2*(w*b).sum(1);use=feasible&(val<best);best[use]=val[use];wbest[use]=w[use]
    grad=np.einsum('nij,nj->ni',G,wbest)-b
    # At an optimum every feasible vertex displacement has nonnegative directional derivative.
    violation=np.maximum(0,(grad*wbest).sum(1)-grad.min(1));denom=np.maximum(1.,abs(G).max(axis=(1,2))+abs(b).max(1)); rel=float(np.max(violation/denom))
    check(rel<1e-8 and np.isfinite(best).all() and np.allclose(wbest.sum(1),1.),'Projection optimality check failed')
    return wbest,rel


def run(out):
    out.mkdir(exist_ok=False,parents=True);base=ROOT/'runtime/role_corridor_energy/release';seal=json.loads((base/'sealed.json').read_bytes()); ref=ROOT/'research/role_corridor_energy/result.json';check(seal==json.loads(ref.read_bytes())['seal'] and all(sha(base/k)==v for k,v in seal['hashes'].items()),'Changed registered initial paths');gpath=ROOT/'runtime/discovery_final_bound/replays/champion_gaussian/final_predictions.parquet';check(sha(gpath)=='8702a217465b87b11c6af2e21cf60dd883b328b5e1b31cb30a2a016a1b61ce61','Wrong Gaussian partner')
    f=pd.read_parquet(base/'means.parquet'); gp=pd.read_parquet(gpath).sort_values(KEY,ignore_index=True);check(f[KEY].equals(gp[KEY]),'Partner keys differ');g=gp[['pred_x','pred_y']].to_numpy();native=f[['native_x','native_y']].to_numpy();d=np.load(base/'offsets.npz',allow_pickle=False)['player_energy'].astype('float64');w=pd.read_parquet(base/'probabilities.parquet');w=f[KEY[:2]].merge(w,on=KEY[:2],validate='many_to_one')[[f'player_energy_{i}' for i in range(4)]].to_numpy();expect=native+np.einsum('nk,nkd->nd',w,d);np.testing.assert_allclose(expect,f[['player_energy_x','player_energy_y']].to_numpy(),rtol=0,atol=2e-12)
    rows=[];manifest={item['path']:item['sha256'] for item in json.loads((ROOT/'data/source_manifest.json').read_bytes())['verified_files']}
    for wk in (17,18):
        p=f'data/raw/train/output_2023_w{wk}.csv';check(sha(ROOT/p)==manifest[p],'Wrong raw labels'); rows.append(pd.read_csv(ROOT/p,usecols=KEY+['x','y']).assign(week=wk))
    y=pd.concat(rows).sort_values(KEY,ignore_index=True); check(f[KEY+['week']].equals(y[KEY+['week']]) and not f.duplicated(KEY).any() and (len(f),f.game_id.nunique(),len(f[KEY[:2]].drop_duplicates()))==(62758,32,1559),'Other than complete dev roster'); y=y[['x','y']].to_numpy();scopes={};sums=[]
    for kind,anchor,delta in [('single',native,d),('pair',.5*(native+g),.5*d)]:
        residual=y-anchor;Es={'native':((np.einsum('nk,nkd->nd',w,delta)-residual)**2).sum(1)};stats={}; gg=delta@delta.swapaxes(1,2);bb=np.einsum('nkd,nd->nk',delta,residual)
        for n,keys in [('play',KEY[:2]),('player',KEY[:3])]:
            ix=f.groupby(keys,sort=False).ngroup().to_numpy(); N=ix.max()+1;G=np.zeros((N,4,4));b=np.zeros((N,4));np.add.at(G,ix,gg);np.add.at(b,ix,bb);v,kkt=solve(G,b); Es[n]=((np.einsum('nk,nkd->nd',v[ix],delta)-residual)**2).sum(1);stats[n]=dict(groups=int(N),maximum_relative_kkt_violation=kkt,positive_components=np.bincount((v>1e-7).sum(1),minlength=5)[1:].tolist())
        native_score=float(np.sqrt(Es['native'].mean()/2));check(abs(native_score-({'single':.4729602025,'pair':.47069030134}[kind]))<2e-6,'Wrong native forecast'); m={k:float(np.mean(e)/2) for k,e in Es.items()};check(m['player']<=m['play']<=m['native'],'Constraint nesting violated')
        sums.append(pd.DataFrame(dict(game_id=f.game_id,rows=1,**Es)).groupby('game_id').sum().reset_index().assign(model=kind));scopes[kind]=dict(rmse_yards={k:x**.5 for k,x in m.items()},fraction_of_oracle_mse_gain_needed={k:(m['native']-.45**2)/(m['native']-m[k]) for k in ('play','player')},checks=stats)
    path=out/'games.csv';pd.concat(sums).to_csv(path,index=False,float_format='%.17g');result=dict(scores=scopes,protocol=sha(HERE/'protocol.md'),source=sha(Path(__file__)),raw_keys=len(f),raw_truth_sha256={k:v for k,v in manifest.items() if k.endswith(('output_2023_w17.csv','output_2023_w18.csv'))},game_sums_sha256=sha(path),paths=seal['hashes'],gaussian=sha(gpath),deployable=False);(out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(scopes,indent=2))

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('out',type=Path);run(a.parse_args().out)
