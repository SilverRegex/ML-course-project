import numpy as np
import pandas as pd

from common import CACHE,HOME,PROJECT,REFERENCE,ROLE,check,check_freeze,read,sha,write
from analyze_leading import equal_blend,paired_game_bootstrap,pooled_rmse,squared_errors
from raw import KEYS,release


def score():
    freeze=check_freeze();dest=HOME/'fixed_final';path=dest/'forecasts.parquet';seal=read(dest/'seal.json')
    check(seal['freeze']==freeze and seal['forecasts']==sha(path),'Forecast seal invalid')
    frame=pd.read_parquet(path);xy=lambda table,name:table[[name+'_x',name+'_y']].to_numpy(dtype=np.float64)
    forecasts={arm:xy(frame,arm) for arm in ('innovation','slow_proxy')}
    archived=[(REFERENCE,'synchronized','route_time_seed0'),(ROLE,'role_energy','player_energy'),(PROJECT/'runtime/objective_transport/forecasts.parquet','native_gaussian','gaussian')]
    for location,name,column in archived:
        check(sha(location)==read(HOME/'freeze.json')['references'][str(location.relative_to(PROJECT))],'Comparator drift')
        table=pd.read_parquet(location).sort_values(KEYS,ignore_index=True);check(np.array_equal(frame[KEYS],table[KEYS]) and np.array_equal(table.week,frame.week),'Archive keys')
        if 'player_role' in table:check(np.array_equal(table.player_role,frame.player_role),'Archive roles')
        forecasts[name]=xy(table,column)
        if name=='synchronized':incumbent=xy(table,'incumbent')
    for name in ('innovation','slow_proxy','synchronized','native_gaussian'):
        forecasts[name+'_pair']=equal_blend(forecasts[name],forecasts['role_energy'])
    check(np.allclose(incumbent,forecasts['native_gaussian_pair'],rtol=0,atol=1e-10),'Incumbent blend mismatch')
    roster,files=release.roster('validation');truth=pd.concat([release.raw_table('output',week,group,files) for week,group in roster.groupby('week')]).sort_values(KEYS,ignore_index=True)
    check(len(frame)==62758 and frame.groupby(KEYS[:2]).ngroups==1559 and frame.game_id.nunique()==32 and np.array_equal(frame[KEYS],truth[KEYS]),'Raw input/output key mismatch')
    errors={name:squared_errors(values-truth[['x','y']].to_numpy()) for name,values in forecasts.items()};games=frame.game_id.to_numpy();defender=frame.player_role.eq('Defensive Coverage');receiver=frame.player_role.eq('Targeted Receiver')
    slices={'all':frame.week.notna(),'week17':frame.week.eq(17),'week18':frame.week.eq(18),'receiver':receiver,'defender':defender,'late_defender':defender & frame.frame_id.gt(10),'history_le20':frame.history.le(20),'history_gt20':frame.history.gt(20)}
    report={}
    for name,mask in slices.items():
        subset=frame[mask];report[name]={'rows':len(subset),'plays':subset.groupby(KEYS[:2]).ngroups,'games':subset.game_id.nunique(),'rmse':{key:pooled_rmse(values[mask]) for key,values in errors.items()},'paired':{}}
        for first,second in (('innovation_pair','slow_proxy_pair'),('innovation_pair','synchronized_pair'),('innovation_pair','native_gaussian_pair'),('slow_proxy_pair','synchronized_pair'),('innovation','slow_proxy'),('innovation','synchronized')):
            report[name]['paired'][first+'_over_'+second]=paired_game_bootstrap(errors[first][mask],errors[second][mask],games[mask],2000,0)
    all_rows=report['all'];check(abs(all_rows['rmse']['native_gaussian_pair']-.4706903013433474)<1e-8,'Native Gaussian incumbent identity')
    paired=all_rows['paired'];positive=bool(paired['innovation_pair_over_slow_proxy_pair']['ci95_low_yards']>0 and paired['innovation_pair_over_synchronized_pair']['improvement_yards']>0)
    pd.DataFrame({'game_id':games,**errors}).groupby('game_id').sum().assign(rows=frame.groupby('game_id').size()).to_csv(dest/'games.csv')
    write(dest/'result.json',dict(freeze=freeze,forecasts=seal['forecasts'],raw_truth={key:val for key,val in files.items() if key.endswith(('w17.csv','w18.csv'))},practical_positive=positive,absolute_success=bool(all_rows['rmse']['innovation_pair']<=.45),slices=report))
    print(all_rows,flush=True)


if __name__=='__main__':score()
