"""Compare fixed raw replays only; independently reconstruct every paired game interval."""
import json
import sys

import numpy as np
import pandas as pd

from campaign import HERE,RUN,RELEASE,PROJECT,PROTO,ARMS,check,read,write,sha,now
sys.path[:0]=[str(RELEASE/'scripts'),str(PROJECT/'research/role_priority')]
from analyze_leading import paired_game_bootstrap,pooled_rmse,squared_errors
from diagnostics_routing import SNAPSHOT,SNAPSHOT_HASH,checked_bytes,read_truth

KEY=['game_id','play_id','nfl_id','frame_id'];DEST=RUN/'replay';NAMES=('role_energy','native',*ARMS,'pair_native','pair_synchronous','pair_delayed')


def evaluate():
    seal=read(DEST/'seal.json');check(seal['protocol']==PROTO==sha(HERE/'protocol.md') and seal['exported']==sha(DEST/'export.json') and seal['evaluator']==sha(HERE/'replay.py') and seal['points']==sha(DEST/'forecasts.parquet'),'Changed final evidence')
    frame=pd.read_parquet(DEST/'forecasts.parquet');truth,raw=read_truth(json.loads(checked_bytes(SNAPSHOT,SNAPSHOT_HASH)));check(truth[KEY].equals(frame[KEY]) and not frame.duplicated(KEY).any() and
        (len(truth),truth.groupby(KEY[:3]).ngroups,truth.groupby(KEY[:2]).ngroups,truth.game_id.nunique())==(62758,5038,1559,32),'Raw-key universe differs')
    label=truth[['x','y']].to_numpy();points={name:frame[[name+'_x',name+'_y']].to_numpy() for name in NAMES};errors={name:squared_errors(point-label) for name,point in points.items()}
    for name in ('native',*ARMS):np.testing.assert_array_equal(points['pair_'+name],.5*(points['role_energy']+points[name]))
    groups=dict(all=np.ones(len(truth),bool),week17=truth.week==17,week18=truth.week==18,receivers=truth.player_role=='Targeted Receiver',defenders=truth.player_role=='Defensive Coverage',late_defenders=(truth.player_role=='Defensive Coverage')&(truth.frame_id>10));scores={};tables=[];checked=0;worst=0.
    for scope,mask in groups.items():
        game=truth.game_id[mask];sums=pd.DataFrame(dict(game_id=game.to_numpy(),rows=1,**{name:value[mask] for name,value in errors.items()})).groupby('game_id').sum();tables.append(sums.reset_index().assign(scope=scope));rmse={name:pooled_rmse(err[mask]) for name,err in errors.items()};paired={}
        draws=np.random.default_rng(0).choice(len(sums),(2000,len(sums)),replace=True);denominator=2*sums.rows.to_numpy()[draws].sum(1)
        for prefix in ('pair_',''):
            for cand,ref in [('delayed','synchronous'),('delayed','native'),('synchronous','native')]:
                candidate,reference=prefix+cand,prefix+ref;estimate=paired_game_bootstrap(errors[candidate][mask],errors[reference][mask],game,2000,0)
                delta=np.sqrt(sums[reference].to_numpy()[draws].sum(1)/denominator)-np.sqrt(sums[candidate].to_numpy()[draws].sum(1)/denominator);limits=np.percentile(delta,[2.5,97.5]);worst=max(worst,float(abs(limits-[estimate['ci95_low_yards'],estimate['ci95_high_yards']]).max()))
                check(abs(rmse[reference]-rmse[candidate]-estimate['improvement_yards'])<1e-12,'Gain sign or units incorrect');paired[candidate+'_vs_'+reference]=dict(**estimate,wins=int((sums[candidate]<sums[reference]).sum()),ties=int((sums[candidate]==sums[reference]).sum()));checked+=1
        scores[scope]=dict(rows=int(np.sum(mask)),plays=truth.loc[mask,KEY[:2]].drop_duplicates().shape[0],games=len(sums),rmse_yards=rmse,paired=paired)
    check(checked==36 and worst<1e-12,'Independent bootstrap differs');main=scores['all'];rmse=main['rmse_yards'];models=read(DEST/'export.json');parity={arm:abs(rmse[arm]-models[arm]['cuda_rmse']) for arm in ARMS}
    check(max(parity.values())<.000002 and abs(rmse['native']-.4798731279591866)<.000002 and abs(rmse['pair_native']-.4706903013433474)<.000002,'Member CUDA/full raw replay or untouched pair differs')
    out=RUN/'score';out.mkdir(exist_ok=False);games=out/'games.csv';pd.concat(tables,ignore_index=True).to_csv(games,index=False,float_format='%.17g');primary=main['paired'];advance=primary['pair_delayed_vs_pair_native']['improvement_yards']>=.005 and primary['pair_delayed_vs_pair_synchronous']['ci95_low_yards']>0
    result=dict(utc=now(),protocol=PROTO,score_source=sha(HERE/'score.py'),seal=sha(DEST/'seal.json'),games_sha256=sha(games),raw_sha256=raw,models=models,training_conditions='Week 1-16, seed 0, each 120 passes, final EMA only',
        raw_vs_cuda_rmse_delta_yards=parity,intervals_independently_verified=checked,interval_max_abs_delta_yards=worst,scores=scores,advance=advance,target_met=rmse['pair_delayed']<=.45)
    write(out/'result.json',result);print(json.dumps(main,indent=2),flush=True)


if __name__=='__main__':evaluate()
