"""Score the two fixed continuations and their fixed two-backbone averages."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from run import ARMS, HERE, KEY, PROTO, ROOT, rd, GAUSSIAN_SHA

sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'research/role_priority')]
from analyze_leading import paired_game_bootstrap, pooled_rmse, squared_errors
from diagnostics_routing import SNAPSHOT, SNAPSHOT_HASH, checked_bytes, read_truth


def score(run,dest):
    seal=json.loads((run/'seal.json').read_bytes());fit=json.loads((run/'fit.json').read_bytes());q=run/'members.parquet'
    rd.require(fit['protocol_sha256']==rd.sha(HERE/'protocol.md')==PROTO and fit['script_sha256']==rd.sha(HERE/'run.py') and
               fit['source_sha256']==GAUSSIAN_SHA and seal['fit_sha256']==rd.sha(run/'fit.json') and seal['rows']==62758 and seal['member_sha256']==rd.sha(q) and
               all(rd.sha(run/(a+'.pt'))==fit['fits'][a]['checkpoint_sha256'] and fit['fits'][a]['steps']==392 for a in ARMS),'Invalid fit or release identity')
    t=pd.read_parquet(q);meta=KEY+['week'];ref=ROOT/'runtime/objective_transport/forecasts.parquet'
    rd.require(rd.sha(ref)=='a295a3b87514472cefb42855a58a21281d817b34a15865930f0cc1bf23731f60','Wrong integrated/ensemble reference')
    r=pd.read_parquet(ref, columns=meta+[a+'_'+c for a in ('gaussian','integrated','direct_mean') for c in 'xy']);rd.require(t[meta].equals(r[meta]) and len(t)==62758 and not t.duplicated(KEY).any(),'Prediction roster differs')
    xy=lambda frame,name:frame[[name+'_x',name+'_y']].to_numpy();members={n:xy(t,n) for n in ('original',*ARMS)};integrated=xy(r,'integrated')
    pts={**members,**{'blend_'+n:(p+integrated)/2 for n,p in members.items()}}
    rd.require(np.max(abs(pts['original']-xy(r,'gaussian')))<=.0002 and np.max(abs(pts['blend_original']-xy(r,'direct_mean')))<=.0002,'Original model parity failed')
    truth,hashes=read_truth(json.loads(checked_bytes(SNAPSHOT,SNAPSHOT_HASH)));rd.require(t[meta].equals(truth[meta]),'Raw scoring keys differ');y=truth[['x','y']].to_numpy()
    e={k:squared_errors(v-y) for k,v in pts.items()};rd.require(abs(pooled_rmse(e['blend_original'])-.4706903013433474)<=2e-6,'Wrong baseline RMSE')
    pairs=[(prefix+a,prefix+b) for prefix in ('','blend_') for a,b in [(ARMS[1],ARMS[0]),(ARMS[1],'original'),(ARMS[0],'original')]];parts=[];scores={}
    for scope,m in dict(all=np.ones(len(t),bool),week17=truth.week.eq(17),week18=truth.week.eq(18),receivers=truth.player_role.eq('Targeted Receiver'),late_defenders=truth.player_role.eq('Defensive Coverage')&t.frame_id.gt(10)).items():
        g=truth.game_id[m];groups=pd.DataFrame(dict(game_id=g,rows=1,**{k:v[m] for k,v in e.items()})).groupby('game_id').sum();parts.append(groups.reset_index().assign(scope=scope))
        scores[scope]=dict(rows=int(m.sum()),yards={k:pooled_rmse(v[m]) for k,v in e.items()},paired={a+'_vs_'+b:dict(**paired_game_bootstrap(e[a][m],e[b][m],g,2000,0),games_won=int((groups[a]<groups[b]).sum())) for a,b in pairs})
    dest.mkdir(exist_ok=False,parents=True);pd.concat(parts,ignore_index=True).to_csv(dest/'games.csv',index=False,float_format='%.17g');comp=scores['all']['paired'];primary='blend_other_players_prefix'
    result=dict(protocol=PROTO,fit=fit,seal=seal,scores=scores,raw_sha256=hashes,reference_sha256=rd.sha(ref),games=32,plays=1559,goal_yards=.45,
                practical_screen=comp[primary+'_vs_blend_original']['improvement_yards']>=.005 and comp[primary+'_vs_blend_requested_prefix']['ci95_low_yards']>0,
                primary_reaches_target=scores['all']['yards'][primary]<=.45,game_totals_sha256=rd.sha(dest/'games.csv'),scorer_sha256=rd.sha(Path(__file__)))
    rd.write_json(dest/'result.json',result);print(json.dumps(scores['all'],indent=2))


if __name__=='__main__':
    c=argparse.ArgumentParser(description=__doc__);c.add_argument('run',type=Path);c.add_argument('out',type=Path);a=c.parse_args();score(a.run,a.out)
