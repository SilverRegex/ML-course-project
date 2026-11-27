"""Reproduce terminal labels from raw release geometry and rescore saved game folds."""
import hashlib
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'runtime/receiver_endpoint_information'
KEY=['game_id','play_id','nfl_id','frame_id']
TRACK=KEY[:3]
PLAY=KEY[:2]

def sha(path):
    with path.open('rb') as src: return hashlib.file_digest(src,'sha256').hexdigest()

def weekly(week):
    folder=ROOT/'data/raw/train'
    r=pd.read_csv(folder/f'input_2023_w{week:02}.csv',usecols=KEY+['player_role','play_direction','x','y','ball_land_x','ball_land_y'])
    qb=r[r.player_role.eq('Passer')].sort_values(KEY).groupby(PLAY).tail(1)[PLAY+['x','y','play_direction','ball_land_x','ball_land_y']]
    future=pd.read_csv(folder/f'output_2023_w{week:02}.csv',usecols=KEY+['x','y']).sort_values(KEY).groupby(TRACK).tail(1)
    end=future.merge(qb,on=PLAY,suffixes=('_future','_release'),how='left',validate='many_to_one')
    return end.assign(week=week)

def close(a,b): np.testing.assert_allclose(a,b,rtol=2e-12,atol=5e-10)

def main():
    r=json.loads((HERE/'result.json').read_text()); rc=r['receipt']
    for file,h in rc['artifacts'].items(): assert sha(OUT/file)==h
    assert sha(HERE/'check.py')==rc['source_sha256'] and sha(HERE/'protocol.md')==rc['protocol_sha256']
    with ThreadPoolExecutor(4) as pool: raw=pd.concat(list(pool.map(weekly,range(1,17))))
    folds=json.loads((ROOT/'research/proxy_targets/training_game_screen.json').read_text())['folds']
    lookup={g:i for i,gs in enumerate(folds) for g in gs}; count=0
    for mode in ('tracking','champion'):
        p=pd.read_parquet(OUT/f'{mode}_endpoints.parquet')
        assert not p.duplicated(TRACK).any() and len(p)==40981 and p.fold.equals(p.game_id.map(lookup))
        merged=p.merge(raw,on=TRACK+['week'],how='left',validate='one_to_one'); assert merged.horizon.equals(merged.frame_id)
        delta=merged[['x_future','y_future']].to_numpy()-merged[['ball_land_x','ball_land_y']].to_numpy()
        v=merged[['ball_land_x','ball_land_y']].to_numpy()-merged[['x_release','y_release']].to_numpy()
        length=np.linalg.norm(v,axis=1); assert np.all(length>0)
        v/=length[:,None]; actual=np.column_stack([(delta*v).sum(1),delta[:,1]*v[:,0]-delta[:,0]*v[:,1]])
        close(actual,p[['truth_offset_along','truth_offset_across']])
        for name,role in [('receiver','Targeted Receiver'),('defender','Defensive Coverage')]:
            for part,mask in [('all',p.player_role.eq(role)),('long',p.player_role.eq(role)&p.horizon.ge(11))]:
                spec=r[mode]['endpoints'][name+'_'+part]
                for arm,estimate in [('ball',np.zeros_like(actual)),('proposal',p[['proposal_offset_along','proposal_offset_across']].to_numpy()),('estimate',p[['estimated_offset_along','estimated_offset_across']].to_numpy())]:
                    e=actual[mask]-estimate[mask]; close((e**2).sum(),spec[arm]['sse']); close(e.var(0),spec[arm]['axis_var']); count+=1
        d=pd.read_parquet(OUT/f'{mode}_defender_errors.parquet'); assert len(d)==356646 and not d.duplicated(KEY).any() and d.fold.equals(d.game_id.map(lookup))
        for name,mask in [('all',np.ones(len(d),bool)),('late',d.frame_id>=11),('early',d.frame_id<=10),('21+',d.frame_id>=21),('terminal',d.frame_id==d.horizon),('interior',d.frame_id<d.horizon)]:
            spec=r[mode]['defender_paths'][name]; totals={}
            for arm in ('proposal','base','true','estimated'):
                e=d.loc[mask,[arm+'_along',arm+'_across']].to_numpy(); close((e**2).sum(),spec[arm]['sse']); close(e.var(0),spec[arm]['axis_var']); count+=1
                totals[arm]=pd.Series((e**2).sum(1)).groupby(d.loc[mask,'game_id'].to_numpy()).sum()
            n=d.loc[mask].groupby('game_id').size().to_numpy()*2
            draws=np.random.default_rng(427).integers(0,len(n),(3000,len(n)))
            for arm in ['true','estimated']:
                diff=(totals['base']-totals[arm]).to_numpy(); ci=np.quantile(diff[draws].sum(1)/n[draws].sum(1),[.025,.975]);close(ci,spec[arm]['vs_base']['mse_gain_ci95'])
    print(json.dumps(dict(verified_arms_and_slices=count,raw_terminals_per_mode=40981,defender_rows_per_mode=356646,game_intervals=24,weeks=list(range(1,17)),result_sha256=sha(HERE/'result.json'),verify_sha256=sha(Path(__file__))),indent=2))

if __name__=='__main__': main()
