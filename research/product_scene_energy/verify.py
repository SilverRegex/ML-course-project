"""Independent raw RMSE, clustered interval, and exact discrete-law checks."""
from itertools import product
from pathlib import Path
import json
import hashlib

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'runtime/product_scene_energy'
KEY=['game_id','play_id','nfl_id','frame_id']
ARMS=('player_energy','joint_energy','product_energy')

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def exact(components, observed, weights):
    # Build finite support over assignments explicitly. Each per-player distance
    # is over its complete requested trajectory, including both physical axes.
    nplayers,h,_,_=components.shape
    choices=np.array(list(product(range(4),repeat=nplayers))); ncoord=2*nplayers*h
    one=np.arange(nplayers); x=components.transpose(0,2,1,3)
    err=((x-observed[:,None])**2).sum((2,3))
    sep=((x[:,:,None]-x[:,None])**2).sum((3,4))
    mass=weights[choices].prod(1); fit=np.sqrt(err[one,choices].sum(1)/ncoord)@mass
    spread_sq=np.zeros((len(choices),len(choices)))
    for i in one:spread_sq+=sep[i,choices[:,i,None],choices[:,i]]
    return fit-.5*(mass@np.sqrt(spread_sq/ncoord)@mass)

def main():
    r=json.loads((HERE/'result.json').read_bytes()); f=pd.read_parquet(OUT/'release/means.parquet'); keys=KEY[:2]
    truth=pd.concat([pd.read_csv(ROOT/f'data/raw/train/output_2023_w{w}.csv',usecols=KEY+['x','y'],float_precision='round_trip') for w in (17,18)]).sort_values(KEY,ignore_index=True)
    assert f[KEY].equals(truth[KEY]) and len(f)==62758 and f.game_id.nunique()==32
    y=truth[['x','y']].to_numpy(); native=f[['native_x','native_y']].to_numpy();res=y-native
    ps=pd.read_parquet(OUT/'release/probabilities.parquet').set_index(keys); scenes=pd.read_parquet(OUT/'scene_energy.parquet').set_index(keys,verify_integrity=True)
    pd.testing.assert_index_equal(ps.index.sort_values(),scenes.index.sort_values())
    with np.load(OUT/'release/offsets.npz') as z:off={a:z[a] for a in ARMS}
    check_counts={k:0 for k in range(1,5)}; max_enum=0.; energy_checks=0
    for key,idx in f.groupby(keys).indices.items():
        row=scenes.loc[key]; p=int(row.players); h=int(row.horizon)
        if p not in check_counts or check_counts[p]>=8:continue
        check_counts[p]+=1
        for arm in ARMS:
            paths=off[arm][idx].astype(float).reshape(p,h,4,2); w=ps.loc[key,[arm+'_'+str(j) for j in range(4)]].to_numpy()
            val=exact(paths,res[idx].reshape(p,h,2),w); max_enum=max(max_enum,abs(val-row[arm+'_product']));energy_checks+=1
        if min(check_counts.values())==8:break
    assert min(check_counts.values())==8 and max_enum<1e-7
    slices=r['point_scores'];d=f.player_role.eq('Defensive Coverage');late=f.frame_id.gt(10);long=f.horizon.ge(15)
    masks=dict(all=np.ones(len(f),bool),week17=f.week==17,week18=f.week==18,receivers=~d,defenders=d,late_defenders=d&late,long_request_defenders=d&long,late_long_request_defenders=d&late&long)
    max_error=0.;checked=0
    for subset,m in masks.items():
        e=pd.DataFrame({a:np.square(f[[a+'_x',a+'_y']].to_numpy()[m]-y[m]).sum(1) for a in ('native',*ARMS)}).assign(game=f.game_id.to_numpy()[m],rows=1).groupby('game').sum()
        draws=np.random.default_rng(0).choice(len(e),(2000,len(e)),replace=True); rows=e.rows.to_numpy(); denom=2*rows[draws].sum(1);boots={}
        for a in ('native',*ARMS):
            s=e[a].to_numpy(); boots[a]=np.sqrt(s[draws].sum(1)/denom);max_error=max(max_error,abs(np.sqrt(s.sum()/(2*rows.sum()))-slices[subset]['rmse_yards'][a]))
        for name,val in r['paired_point_gains'][subset].items():
            a,b=name.split('_vs_'); ci=np.percentile(boots[b]-boots[a],[2.5,97.5]);max_error=max(max_error,abs(ci-[val['ci95_low_yards'],val['ci95_high_yards']]).max());assert (e[b]>e[a]).sum()==val['wins'];checked+=1
    cols=[a+'_'+law for a in ('native',*ARMS) for law in ('marginal','synchronized','product')]; weighted=scenes[cols].multiply(scenes.rows,axis=0);g=weighted.groupby(level='game_id').sum();n=scenes.rows.groupby(level='game_id').sum();draws=np.random.default_rng(0).choice(len(g),(2000,len(g)),replace=True); denom=n.to_numpy()[draws].sum(1)
    contrast={}
    for a in ('native',*ARMS):
        for law in ('marginal','synchronized','product'):
            max_error=max(max_error,abs(g[a+'_'+law].sum()/n.sum()-r['energy_scores'][a][law]))
            if a not in ('native','product_energy'):contrast['product_energy_vs_'+a+'__'+law]=('product_energy_'+law,a+'_'+law)
            if a=='native':contrast['product_energy_vs_native__'+law]=('product_energy_'+law,'native_'+law)
        if a!='native':contrast[a+'__recouple_to_product']=(a+'_product',a+'_synchronized')
    contrast['product_native_law_vs_synchronized_native_law']=('product_energy_product','joint_energy_synchronized')
    assert contrast.keys()==r['paired_energy_gains'].keys()
    for name,(a,b) in contrast.items():
        diff=(g[b]-g[a]).to_numpy();v=r['paired_energy_gains'][name]; ci=np.percentile(diff[draws].sum(1)/denom,[2.5,97.5]); max_error=max(max_error,abs(ci-v['ci95_yards']).max(),abs(diff.sum()/n.sum()-v['gain_yards']));assert (diff>0).sum()==v['wins']
    assert max_error<1e-12
    record=dict(result_sha256=sha(HERE/'result.json'),raw_rows=len(f),point_intervals=checked,energy_intervals=len(contrast),maximum_pooled_metric_or_interval_error_yards=max_error,
                exact_product_scoring_checks=energy_checks,exact_scene_counts_by_active_players=check_counts,max_exact_vs_quadrature_difference_yards=max_enum,
                source_sha256=sha(Path(__file__)))
    (HERE/'verification.json').write_text(json.dumps(record,indent=2)+'\n');print(record)

if __name__=='__main__':main()
