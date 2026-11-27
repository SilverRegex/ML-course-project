"""Rebuild raw support and endpoint projections; secondary release-only rectangle diagnostic."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'runtime/request_selection_process'
K=['game_id','play_id','nfl_id']; PLAY=K[:2]

def digest(file):
    with file.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def week(w):
    src=ROOT/f'data/raw/train/input_2023_w{w:02d}.csv'; dst=ROOT/f'data/raw/train/output_2023_w{w:02d}.csv'
    f=pd.read_csv(src,usecols=K+['frame_id','x','y','player_role','player_side','player_to_predict','num_frames_output','ball_land_x','ball_land_y','s','dir'])
    f=f[f.frame_id==f.groupby(PLAY).frame_id.transform('max')]; assert not f.duplicated(K).any()
    assert f.groupby(PLAY).num_frames_output.nunique().eq(1).all()
    rx=f[f.player_role=='Targeted Receiver'][K+['x','y','s','dir','num_frames_output']].copy()
    t=rx.num_frames_output*.1; angle=np.deg2rad(rx.dir);rx['vxgoal']=rx.x+t*rx.s*np.sin(angle);rx['vygoal']=rx.y+t*rx.s*np.cos(angle)
    d=f[f.player_side=='Defense'].merge(rx[PLAY+['x','y','vxgoal','vygoal']],on=PLAY,how='left',validate='many_to_one',suffixes=('','_rx'))
    y=pd.read_csv(dst,usecols=K+['frame_id','x','y']); g=y.groupby(K); count=g.frame_id.agg(['min','max','size','nunique']); assert count['min'].eq(1).all() and count['max'].eq(count['size']).all() and count['size'].equals(count['nunique'])
    d=d.merge(count[['size','max']].reset_index(),on=K,how='left',validate='one_to_one')
    d=d.merge(y,left_on=K+['num_frames_output'],right_on=K+['frame_id'],how='left',validate='one_to_one',suffixes=('','_end'))
    assert d.loc[d.player_to_predict,'max'].eq(d.loc[d.player_to_predict,'num_frames_output']).all()
    assert d.loc[~d.player_to_predict,'size'].isna().all(); return d

def xy(d,a,b): return d[[a,b]].to_numpy()

def main():
    spec=json.loads((HERE/'result.json').read_text()); provenance=spec['provenance']; assert digest(HERE/'screen.py')==provenance['source_sha256']
    for k,v in provenance['raw_sha256'].items(): assert digest(ROOT/'data/raw/train'/k)==v
    for k,v in provenance['artifact_sha256'].items(): assert digest(OUT/k)==v
    with ThreadPoolExecutor(4) as pool: raw=pd.concat(list(pool.map(week,range(1,17))),ignore_index=True)
    held=pd.read_parquet(OUT/'held_out.parquet');d=held.merge(raw,on=K,how='outer',indicator=True,validate='one_to_one',suffixes=('','_raw')); assert d._merge.eq('both').all()
    assert d.player_to_predict.equals(d.player_to_predict_raw) and d.num_frames_output.equals(d.num_frames_output_raw)
    assert d.future_rows.eq(d['size'].fillna(0)).all(); assert len(d)==83937
    groups=json.loads((ROOT/'research/proxy_targets/training_game_screen.json').read_text())['folds'];assert d.fold.equals(d.game_id.map({g:i for i,gs in enumerate(groups) for g in gs}))
    for model in ['geometry','geometry_velocity']:
        p=(d['pred_'+model]>=.5); y=d.player_to_predict
        for fold in range(5):
            mask=d.fold==fold; z=spec['classifiers'][model]['folds'][fold]; assert z['tp']==(p&y&mask).sum() and z['tn']==(~p&~y&mask).sum()
            assert z['fp']==(p&~y&mask).sum() and z['fn']==(~p&y&mask).sum()
    selected=pd.read_parquet(OUT/'selected_endpoints.parquet');s=d[d.player_to_predict].merge(selected,on=K,how='outer',validate='one_to_one',suffixes=('','_record'));assert len(s)==28458
    actual=xy(s,'x_end','y_end');np.testing.assert_array_equal(actual,xy(s,'end_x','end_y'));frozen=xy(s,'pred_x','pred_y'); release=xy(s,'x','y')
    landing=xy(s,'ball_land_x','ball_land_y'); receiver=xy(s,'x_rx','y_rx'); vec=landing-receiver
    source=ROOT/'runtime/origin_innovation/extraction/train_features.parquet'
    c=pd.read_parquet(source,columns=K+['frame_id','horizon','pred_x','pred_y','player_role']); c=c[c.frame_id.eq(c.horizon)]
    rx=c[c.player_role.eq('Targeted Receiver')];champ=s[PLAY].merge(rx[PLAY+['pred_x','pred_y']],how='left',on=PLAY,validate='many_to_one')[['pred_x','pred_y']].to_numpy()
    centers={'landing':landing,'receiver':receiver,'velocity_receiver':xy(s,'vxgoal','vygoal'),'champion_receiver':champ}
    for region in list(centers)+['segment']:
        def near(p):
            if region in centers: return centers[region]
            num=((p-receiver)*vec).sum(1);den=(vec**2).sum(1)
            return receiver+vec*np.divide(num,den,where=den>0,out=np.zeros(len(s))).clip(0,1)[:,None]
        rad=np.linalg.norm(actual-near(actual),axis=1);np.testing.assert_allclose(rad,s['endpoint_'+region],equal_nan=True,rtol=1e-12,atol=1e-12)
        for v in spec['regions'][region]['folds']:
            m=s.fold==v['fold'];R=np.ceil(2*np.nanquantile(rad[~m],.995))/2;assert R==v['radius']; assert int((rad[m]>R).sum())==v['outside_truth']
            available=m&np.isfinite(frozen).all(1)&np.isfinite(rad);center=near(frozen)[available];old=frozen[available];true=actual[available];u=old-center;r=np.linalg.norm(u,axis=1)
            new=center+u*np.minimum(1.,R/np.maximum(r,1e-12))[:,None];g=((old-true)**2-(new-true)**2).sum(); assert (r>R).sum()==v['champion_outside'];np.testing.assert_allclose(g,v['projection_sse_gain'],rtol=1e-12,atol=1e-9)
    # Post-screen explanatory diagnostic only. Select box widths on other games.
    # Measure whether an axis-aligned box explains the flexible classifier's advantage.
    hull_lo=np.minimum(xy(d,'ball_land_x','ball_land_y'),xy(d,'x_rx','y_rx'));hull_hi=np.maximum(xy(d,'ball_land_x','ball_land_y'),xy(d,'x_rx','y_rx')); pos=xy(d,'x','y')
    margins={'release_to_landing_box':np.maximum.reduce([hull_lo-pos,pos-hull_hi,np.zeros_like(pos)]),'landing_centered_box':abs(pos-xy(d,'ball_land_x','ball_land_y')),'receiver_centered_box':abs(pos-xy(d,'x_rx','y_rx'))}
    rule={}; grid=np.arange(0,30.5,.5); y=d.player_to_predict.to_numpy(); folds=d.fold.to_numpy()
    for name,dist in margins.items():
        ids=np.searchsorted(grid,dist,side='left');pred=np.zeros(len(d),bool);widths=[]
        for i in range(5):
            tr=folds!=i;err=np.zeros((len(grid),len(grid)))
            for label in [False,True]:
                rows=tr&(y==label);valid=rows&(ids<len(grid)).all(1);sums=np.zeros_like(err);np.add.at(sums,(ids[valid,0],ids[valid,1]),1);err+=sums.cumsum(0).cumsum(1)/rows.sum()*(1-2*int(label))
            wi=np.unravel_index(np.argmin(err),err.shape); widths.append([float(grid[j]) for j in wi]);pred[~tr]=(ids[~tr]<=wi).all(1)
        rule[name]=dict(train_fold_yard_margins=widths,recall=float(pred[y].mean()),specificity=float((~pred[~y]).mean()),false_positives=int((pred&~y).sum()),false_negatives=int((~pred&y).sum()))
    support=[]
    for feature, edges in [('release_landing',[0,5,10,20,30,np.inf]),('num_frames_output',[0,10,20,48,np.inf])]:
        for interval,group in s.groupby(pd.cut(s[feature],edges,include_lowest=True),observed=True):
            radial=group.endpoint_landing
            support.append(dict(feature=feature,bin=str(interval),selected_endpoints=len(group),
                                median_endpoint_distance_to_landing_yards=radial.median(),
                                p95_endpoint_distance_to_landing_yards=radial.quantile(.95),
                                max_endpoint_distance_to_landing_yards=radial.max(),
                                endpoints_within_5_yards=int((radial<=5).sum())))
    pd.DataFrame(support).to_csv(HERE/'conditional_support.csv',index=False)
    receipt={'verified_tracks':len(d),'verified_classifier_fold_confusion_matrices':10,'verified_region_folds':25,'raw_observed_selected_terminals':len(s),'unselected_with_any_future':int(d.loc[~d.player_to_predict,'size'].notna().sum()),'common_horizon_on_all_release_players':True,'secondary_release_only_rectangles':rule,'conditional_support_sha256':digest(HERE/'conditional_support.csv'),'verified_result_sha256':digest(HERE/'result.json'),'verification_source_sha256':digest(Path(__file__))}
    (HERE/'verification.json').write_text(json.dumps(receipt,indent=2)+'\n'); print(json.dumps(receipt,indent=2))

if __name__=='__main__':main()
