"""Seal predeclared combinations of original-field predictions, then score in a separate process."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];KEY=['game_id','play_id','nfl_id','frame_id'];META=KEY+['week']
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'research/role_priority')]
from analyze_leading import normalize_keys,paired_game_bootstrap,pooled_rmse,squared_errors

PROTO='cd5dcd03ec5f9966d0e2848114933f0ac7a6fc29b6d86d2c5d9fc778871f0528'
REPLAYS=ROOT/'runtime/blend_capacity/replays'; SOURCES={
    'huber':(REPLAYS/'champion_temporal_huber/final_predictions.parquet','77b1aaec7ef4a8a741517faaf5acd4093fa3b0b7b38f5a4de244953bf6941bae','pred'),
    'gaussian':(REPLAYS/'champion_gaussian/final_predictions.parquet','8702a217465b87b11c6af2e21cf60dd883b328b5e1b31cb30a2a016a1b61ce61','pred'),
    'integrated':(ROOT/'research/role_corridor_energy/means.parquet','30f8507cfcdc3ac2294c6a6881787efab5704d298e99d43146237f9f7adfe41b','player_energy')}
NAMES=(*SOURCES,'plain_mean','direct_mean','transport')


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def check(ok,msg):
    if not ok:raise ValueError(msg)


def write(p,v):
    with p.open('x') as f:f.write(json.dumps(v,indent=2,allow_nan=False)+'\n')


def build(run):
    coords={};meta=None
    for name,(p,expected,xy) in SOURCES.items():
        check(sha(p)==expected,'Unexpected member: '+name)
        cols=[xy+'_x',xy+'_y'];t=normalize_keys(pd.read_parquet(p,columns=META+cols),name)
        if meta is None:meta=t[META].copy()
        check(t[META].equals(meta) and len(t)==62758 and t.game_id.nunique()==32 and len(t[KEY[:2]].drop_duplicates())==1559 and set(t.week)=={17,18}, 'Population mismatch')
        coords[name]=t[cols].to_numpy(dtype=np.float64);check(np.isfinite(coords[name]).all(),'Nonfinite forecast')
    h,g,i=[coords[k] for k in SOURCES];coords.update(plain_mean=.5*(h+g),direct_mean=.5*(i+g),transport=i+.5*(g-h))
    for n,v in coords.items():meta[[n+'_x',n+'_y']]=v
    run.mkdir(parents=True,exist_ok=False);p=run/'forecasts.parquet';meta.to_parquet(p,index=False)
    write(run/'seal.json',dict(protocol_sha256=PROTO,sources={k:v[1] for k,v in SOURCES.items()},script_sha256=sha(Path(__file__)),sealed_sha256=sha(p),rows=len(meta)))


def score(run,out):
    from diagnostics_routing import SNAPSHOT,SNAPSHOT_HASH,checked_bytes,read_truth
    s=json.loads((run/'seal.json').read_bytes());p=run/'forecasts.parquet';check(s['protocol_sha256']==PROTO and s['script_sha256']==sha(Path(__file__)) and s['sources']=={k:v[1] for k,v in SOURCES.items()} and s['sealed_sha256']==sha(p),'Changed seal')
    f=pd.read_parquet(p);truth,raw=read_truth(json.loads(checked_bytes(SNAPSHOT,SNAPSHOT_HASH)));check(f[META].equals(truth[META]) and len(f)==62758,'Raw keys mismatch')
    y=truth[['x','y']].to_numpy();e={n:squared_errors(f[[n+'_x',n+'_y']].to_numpy()-y) for n in NAMES};g=truth.game_id
    for n,v in zip(SOURCES,(.47903334227097266,.47987312795918663,.4729602025336786),strict=True):check(abs(pooled_rmse(e[n])-v)<1e-12,'Member replay failed: '+n)
    stats={};parts=[];pairs=[(n,b) for n in ('transport','direct_mean') for b in ('integrated','plain_mean','huber','gaussian')]+[('transport','direct_mean')]
    for scope,m in dict(all=np.ones(len(f),bool),week17=f.week.eq(17),week18=f.week.eq(18),receivers=truth.player_role.eq('Targeted Receiver'),late_defenders=truth.player_role.eq('Defensive Coverage')&f.frame_id.gt(10)).items():
        by_game=pd.DataFrame(dict(game_id=g[m],rows=1,**{k:v[m] for k,v in e.items()})).groupby('game_id').sum();parts.append(by_game.reset_index().assign(scope=scope))
        stats[scope]=dict(rows=int(m.sum()),yards={n:pooled_rmse(v[m]) for n,v in e.items()},paired={a+'_vs_'+b:dict(**paired_game_bootstrap(e[a][m],e[b][m],g[m],2000,0),games_won=int((by_game[a]<by_game[b]).sum())) for a,b in pairs})
    out.mkdir(parents=True,exist_ok=False);pd.concat(parts).to_csv(out/'games.csv',index=False,float_format='%.17g');gain=stats['all']['paired']['transport_vs_integrated'];result=dict(protocol=PROTO,seal=s,scores=stats,raw_sha256=raw,game_totals_sha256=sha(out/'games.csv'),target_yards=.45,primary_meets_target=stats['all']['yards']['transport']<=.45,promote_replication=gain['improvement_yards']>=.005 and gain['ci95_low_yards']>0)
    write(out/'result.json',result);print(json.dumps({'rmse':stats['all']['yards'],'transport_vs_integrated':gain,'direct_vs_integrated':stats['all']['paired']['direct_mean_vs_integrated']},indent=2))


if __name__=='__main__':
    c=argparse.ArgumentParser(description=__doc__);c.add_argument('action',choices=['build','score']);c.add_argument('run',type=Path);c.add_argument('--output',type=Path,default=HERE/'fixed_final');args=c.parse_args();check(sha(HERE/'protocol.md')==PROTO,'Wrong protocol')
    if args.action=='build':build(args.run)
    else:score(args.run,args.output)
