"""Score a sealed Gaussian readout transfer, including the fixed integrated member."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from fit import ARMS,GAUSSIAN_SHA,HERE,KEY,PREVIOUS,PROTO,ROOT,check,dump,read,sha,sources

sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'research/role_priority')]
from analyze_leading import paired_game_bootstrap,pooled_rmse,squared_errors
from diagnostics_routing import SNAPSHOT, SNAPSHOT_HASH, checked_bytes,read_truth


def evaluate(run,dest):
    seal=read(run/'seal.json');fit=read(run/'fit.json');fp=run/'members.parquet'
    check(fit['protocol']==seal['protocol']==PROTO and fit['backbone']==GAUSSIAN_SHA and seal['fit_sha256']==sha(run/'fit.json') and fit['code']==sources() and fit['script_sha256']==sha(HERE/'fit.py') and
          seal['forecast_sha256']==sha(fp) and sha(run/'moving.pt')==fit['corridor']['state_sha256'] and all(sha(run/(a+'.pt'))==fit['heads'][a]['checkpoint_sha256'] for a in ARMS),'Changed trained readout or sealed table')
    old=ROOT/'runtime/objective_transport/forecasts.parquet';check(sha(old)==PREVIOUS,'Wrong fixed model pair');prior=pd.read_parquet(old,columns=KEY+[n+'_'+a for n in ('integrated','gaussian','direct_mean') for a in 'xy']);f=pd.read_parquet(fp)
    check(prior[KEY].equals(f[KEY]) and len(f)==62758 and not f.duplicated(KEY).any(),'Wrong forecast keys')
    xy=lambda frame,n:frame[[n+'_x',n+'_y']].to_numpy();member={n:xy(f,n) for n in ('original','moving',*ARMS)};fixed=xy(prior,'integrated');point={**member,**{'blend_'+a:(fixed+m)*.5 for a,m in member.items()}}
    delta=float(np.abs(member['original']-xy(prior,'gaussian')).max());check(delta<=2e-4 and np.abs(point['blend_original']-xy(prior,'direct_mean')).max()<=2e-4,'Gaussian or equal ensemble parity mismatch')
    truth,raw=read_truth(__import__('json').loads(checked_bytes(SNAPSHOT,SNAPSHOT_HASH)));check(truth[KEY].equals(f[KEY]),'Raw keys differ');y=truth[['x','y']].to_numpy();e={a:squared_errors(p-y) for a,p in point.items()};check(abs(pooled_rmse(e['blend_original'])-.4706903013433474)<2e-6,'Baseline replay disagrees')
    groups=[];stats={}
    for name,m in dict(all=np.ones(len(f),bool),week17=truth.week.eq(17),week18=truth.week.eq(18),receivers=truth.player_role.eq('Targeted Receiver'),late_defenders=truth.player_role.eq('Defensive Coverage')&f.frame_id.gt(10)).items():
        gid=f.game_id[m];g=pd.DataFrame(dict(game_id=gid,rows=1,**{n:v[m] for n,v in e.items()})).groupby('game_id').sum();groups.append(g.reset_index().assign(scope=name));pairs={}
        for head in ('','blend_'):
            for a,b in [('player_energy','original'),('player_energy','mean_mse'),('player_energy','moving'),('moving','original')]:
                a,b=head+a,head+b;pairs[a+'_vs_'+b]=dict(**paired_game_bootstrap(e[a][m],e[b][m],gid,2000,0),games_won=int((g[a]<g[b]).sum()))
        stats[name]=dict(rows=int(m.sum()),yards={a:pooled_rmse(v[m]) for a,v in e.items()},paired=pairs)
    dest.mkdir(parents=True,exist_ok=False);pd.concat(groups,ignore_index=True).to_csv(dest/'games.csv',index=False,float_format='%.17g');d=stats['all']['paired']
    result=dict(protocol=PROTO,fit=fit,seal=seal,reference_sha256=PREVIOUS,raw_sha256=raw,source=sha(Path(__file__)),baseline_max_coordinate_difference=delta,rows=62758,games=32,plays=1559,scores=stats,
        primary_meets_target=stats['all']['yards']['blend_player_energy']<=.45,practical_screen=d['blend_player_energy_vs_blend_original']['improvement_yards']>=.005 and d['blend_player_energy_vs_blend_mean_mse']['ci95_low_yards']>0,game_totals_sha256=sha(dest/'games.csv'))
    dump(dest/'result.json',result);print(stats['all']['yards'],flush=True);print({k:v for k,v in d.items() if k.startswith('blend_')},flush=True)


if __name__=='__main__':
    c=argparse.ArgumentParser(description=__doc__);c.add_argument('run',type=Path);c.add_argument('dest',type=Path);a=c.parse_args();evaluate(a.run,a.dest)
