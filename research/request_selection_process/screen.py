"""Cross-fitted release-only request classifiers and selected-outcome geometry audit."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'runtime/request_selection_process'
RAW=ROOT/'data/raw/train'
SOURCE=ROOT/'runtime/origin_innovation/extraction'
FOLDS=ROOT/'research/proxy_targets/training_game_screen.json'
PLAY=['game_id','play_id']; TRACK=PLAY+['nfl_id']; KEY=TRACK+['frame_id']
REGIONS=['landing','segment','receiver','velocity_receiver','champion_receiver']
QUANT=[0,.01,.05,.25,.5,.75,.9,.95,.99,.995,1]

def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def point(df,prefix): return df[[prefix+'x',prefix+'y']].to_numpy(dtype=float)

def nearest(df,xy,name):
    if name=='segment':
        start=point(df,'receiver_'); vec=point(df,'ball_land_')-start
        pos=((xy-start)*vec).sum(1); denom=(vec*vec).sum(1)
        u=np.divide(pos,denom,out=np.zeros_like(pos),where=denom!=0).clip(0,1)
        return start+u[:,None]*vec
    return point(df,{'landing':'ball_land_', 'receiver':'receiver_', 'velocity_receiver':'velocity_rx_',
                     'true_receiver':'true_rx_', 'champion_receiver':'champ_rx_'}[name])

def weekly(week):
    cols=KEY+['player_side','player_role','player_to_predict','x','y','s','dir','num_frames_output','ball_land_x','ball_land_y','play_direction']
    f=pd.read_csv(RAW/f'input_2023_w{week:02}.csv',usecols=cols)
    assert not f.duplicated(KEY).any() and f.player_to_predict.dtype==bool
    assert not (f.groupby(TRACK,sort=False)[['player_side','player_to_predict','num_frames_output']].nunique()>1).any().any()
    tracks=f.sort_values(KEY).groupby(TRACK,sort=False).tail(1).copy();tracks['week']=week
    tracks['sync']=tracks.frame_id.eq(tracks.groupby(PLAY).frame_id.transform('max'))
    rx=tracks[tracks.player_role.eq('Targeted Receiver')].copy(); multiple=rx.duplicated(PLAY,keep=False); rx=rx[~multiple].copy()
    theta=np.deg2rad(rx.dir); T=rx.num_frames_output*.1
    rx['velocity_rx_x']=rx.x+T*rx.s*np.sin(theta);rx['velocity_rx_y']=rx.y+T*rx.s*np.cos(theta)
    keep=PLAY+['nfl_id','x','y','velocity_rx_x','velocity_rx_y','sync']
    rx=rx[keep].rename(columns={'nfl_id':'receiver_id','x':'receiver_x','y':'receiver_y','sync':'rx_sync'})
    d=tracks[tracks.player_side.eq('Defense')].merge(rx,on=PLAY,how='left',validate='many_to_one');d=d.rename(columns={'frame_id':'release_frame'})
    y=pd.read_csv(RAW/f'output_2023_w{week:02}.csv',usecols=KEY+['x','y']); assert not y.duplicated(KEY).any()
    fut=y.merge(tracks[TRACK+['num_frames_output','player_side','player_to_predict']],on=TRACK,how='left',validate='many_to_one',indicator=True)
    assert fut._merge.eq('both').all() and np.isfinite(y[['x','y']]).all().all()
    end=fut[fut.frame_id.eq(fut.num_frames_output)][TRACK+['x','y']];rxend=rx.merge(end.rename(columns={'nfl_id':'receiver_id','x':'true_rx_x','y':'true_rx_y'}),on=PLAY+['receiver_id'],how='left',validate='one_to_one')
    d=d.merge(rxend[PLAY+['true_rx_x','true_rx_y']],on=PLAY,how='left',validate='many_to_one');d=d.merge(end.rename(columns={'x':'end_x','y':'end_y'}),on=TRACK,how='left',validate='one_to_one')
    sub=fut[fut.player_side.eq('Defense')];d=d.merge(sub.groupby(TRACK).size().rename('future_rows').reset_index(),on=TRACK,how='left',validate='one_to_one'); d['future_rows']=d.future_rows.fillna(0).astype(int)
    # Only actual observed future rows enter closest-approach summaries.
    paths=sub[KEY+['x','y']].merge(d[TRACK+['ball_land_x','ball_land_y','receiver_x','receiver_y','velocity_rx_x','velocity_rx_y']],on=TRACK,validate='many_to_one')
    for region in REGIONS[:4]: paths['min_'+region]=np.linalg.norm(point(paths,'')-nearest(paths,point(paths,''),region),axis=1)
    d=d.merge(paths.groupby(TRACK)[['min_'+z for z in REGIONS[:4]]].min().reset_index(),on=TRACK,how='left',validate='one_to_one')
    return d

def features(d):
    T=d.num_frames_output.to_numpy()[:,None]*.1; ang=np.deg2rad(d.dir.to_numpy());v=d.s.to_numpy()[:,None]*np.stack([np.sin(ang),np.cos(ang)],axis=1)
    xy=point(d,'');cv=xy+T*v; d['duration']=T[:,0]; sign=np.where(d.play_direction.eq('right'),1.,-1.)
    x=['duration']; extended=[]
    for prefix,pos,regions,cols in [('release_',xy,REGIONS[:3],x),('cv_',cv,REGIONS[:4],extended)]:
        for region in regions:
            delta=pos-nearest(d,pos,region); name=prefix+region
            d[name]=np.linalg.norm(delta,axis=1); rank=name+'_rank';d[rank]=d.groupby(PLAY,sort=False)[name].rank(method='min')
            d[name+'_dx']=delta[:,0]*sign; d[name+'_dy']=delta[:,1]*sign
            cols.extend([name,rank,name+'_dx',name+'_dy'])
    return x,x+extended

def cutoff(values,y):
    valid=np.isfinite(values);v=values[valid]; a=y[valid]; o=np.argsort(v,kind='stable'); v=v[o]; a=a[o]; last=np.r_[v[:-1]!=v[1:],True]
    cost=np.cumsum(~a)/np.sum(~y)-np.cumsum(a)/np.sum(y)
    i=np.argmin(cost[last]);return float(v[last][i])

def metrics(table,pred,prob=None):
    y=table.player_to_predict.to_numpy(); p=np.asarray(pred,dtype=bool); TP=int((p&y).sum()); TN=int((~p&~y).sum()); FP=int((p&~y).sum()); FN=int((~p&y).sum());
    groups=table[PLAY].assign(ok=p==y).groupby(PLAY).ok.all()
    rec=dict(n=len(y),selected=int(y.sum()),tp=TP,tn=TN,fp=FP,fn=FN,recall=TP/(TP+FN),specificity=TN/(TN+FP),precision=TP/(TP+FP),accuracy=float((p==y).mean()),all_correct_plays=int(groups.sum()),plays=len(groups),exact_set_fraction=float(groups.mean()))
    if prob is not None: rec.update(roc_auc=float(roc_auc_score(y,prob)),average_precision=float(average_precision_score(y,prob)),brier=float(np.mean((y-prob)**2)))
    return rec

def distribution(values):
    v=np.asarray(values);v=v[np.isfinite(v)];return {'n':len(v),'quantile_yards':dict(zip(map(str,QUANT),np.quantile(v,QUANT).tolist())),'inside_counts':{str(k):int((v<=k).sum()) for k in (2,5,10,15,20)}}

def fit(d,sets):
    y=d.player_to_predict.to_numpy();fold=d.fold.to_numpy(); result={}
    simple=['release_'+r+s for r in ('landing','receiver','segment') for s in ('','_rank')]
    for name in simple+['geometry','geometry_velocity']:
        predictions=np.zeros(len(d),float);fits=[]
        for i in range(5):
            train=fold!=i;test=~train; cut=None
            if name in simple:
                col=d[name].to_numpy();cut=cutoff(col[train],y[train]);predictions[test]=(col[test]<=cut)
            else:
                features=sets[int(name=='geometry_velocity')]
                model=HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=15,learning_rate=.08,l2_regularization=1,min_samples_leaf=40,early_stopping=False,random_state=427)
                model.fit(d.loc[train,features],y[train]);predictions[test]=model.predict_proba(d.loc[test,features])[:,1]
            fits.append(dict(fold=i,cutoff=cut,**metrics(d[test],predictions[test]>=.5,None if name in simple else predictions[test])))
        result[name]={'pooled':metrics(d,predictions>=.5,None if name in simple else predictions),'folds':fits,
                      'passes':all(min(v['recall'],v['specificity'])>=.98 for v in fits)}
        d['pred_'+name]=predictions
        if name not in simple:
            bins=pd.cut(predictions,np.linspace(0,1,11),include_lowest=True)
            result[name]['calibration']=d.assign(bin=bins,p=predictions).groupby('bin',observed=True).agg(rows=('p','size'),predicted=('p','mean'),observed=('player_to_predict','mean')).reset_index(drop=True).to_dict('records')
        print(name,result[name]['pooled']['recall'],result[name]['pooled']['specificity'],flush=True)
    return result

def geometry(d):
    # Only allowlisted forecast columns are read from the in-sample train extraction.
    path=SOURCE/'train_features.parquet';assert sha(path)=='684ed0522b8ab53b1ecf12d08bdefa9c26fda470aaf145cb2f75cb54d9914640'
    c=pd.read_parquet(path,columns=KEY+['player_role','pred_x','pred_y','horizon']);c=c[c.frame_id.eq(c.horizon)]
    cr=c[c.player_role.eq('Targeted Receiver')][PLAY+['pred_x','pred_y']].rename(columns={'pred_x':'champ_rx_x','pred_y':'champ_rx_y'})
    cd=c[c.player_role.eq('Defensive Coverage')][TRACK+['pred_x','pred_y']];d=d.merge(cr,on=PLAY,how='left',validate='many_to_one').merge(cd,on=TRACK,how='left',validate='one_to_one')
    valid=d.player_to_predict & d.end_x.notna(); dr=d[valid].copy(); endpoint=point(dr,'end_');release=point(dr,''); pred=point(dr,'pred_');res={}
    for name in REGIONS+['true_receiver']:
        de=np.linalg.norm(endpoint-nearest(dr,endpoint,name),axis=1); ds=np.linalg.norm(release-nearest(dr,release,name),axis=1)
        dr['endpoint_'+name]=de
        record={'release':distribution(ds),'endpoint':distribution(de)}
        if name in REGIONS[:4]: record['closest_approach']=distribution(dr['min_'+name])
        if name=='true_receiver':res[name]=record;continue
        mask=np.isfinite(de); eligible=mask&np.isfinite(pred).all(1); delta=pred-nearest(dr,pred,name); dc=np.linalg.norm(delta,axis=1); folds=[]
        for i in range(5):
            hold=dr.fold.to_numpy()==i; threshold=float(np.ceil(2*np.quantile(de[~hold&mask],.995))/2);test=hold&mask; cp=hold&eligible
            size=dc[cp]; adjusted=pred[cp]-np.maximum(0,size-threshold)[:,None]*delta[cp]/np.maximum(size[:,None],1e-12)
            gain=(np.square(pred[cp]-endpoint[cp])-np.square(adjusted-endpoint[cp])).sum(1)
            out=dc[cp]>threshold
            v=dict(fold=i,radius=threshold,rows=int(test.sum()),outside_truth=int((de[test]>threshold).sum()),truth_coverage=float(np.mean(de[test]<=threshold)),release_coverage=float(np.mean(ds[test]<=threshold)),
                   champion_rows=int(cp.sum()),champion_outside=int(out.sum()),champion_outside_fraction=float(out.mean()),projection_sse_gain=float(gain.sum()),projection_mse_gain=float(gain.mean()/2),original_sse_on_violators=float(np.square(pred[cp][out]-endpoint[cp][out]).sum()))
            v['passes']=v['truth_coverage']>=.99 and v['truth_coverage']-v['release_coverage']>=.05 and v['champion_outside_fraction']>=.01 and v['projection_mse_gain']>0;folds.append(v)
        record.update(champion_distance=distribution(dc[eligible]),folds=folds,passes=all(v['passes'] for v in folds),examples_beyond_radius=dr.loc[np.array([de[k]>folds[int(f)]['radius'] for k,f in enumerate(dr.fold)]),TRACK+['week','horizon' if 'horizon' in dr else 'num_frames_output','endpoint_'+name]].head(8).to_dict('records'));res[name]=record
    return res,dr

def main():
    start=time.monotonic();assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert sha(HERE/'protocol.md')=='5e1629849d0d044c0f22c0da6aa8353aea13f98e40746b6ee301f3b5b52d4152'
    assert sha(FOLDS)=='98241cec96b2682331b1e08642dd6774e43dc30ef57987145dd2dc1afa6d4eb0'
    manifest=json.loads((SOURCE/'manifest.json').read_text()); rawfiles=[RAW/f'{s}_2023_w{w:02}.csv' for w in range(1,17) for s in ['input','output']];rawsha={p.name:sha(p) for p in rawfiles};assert all(manifest['raw_sha256'][k]==v for k,v in rawsha.items())
    with ThreadPoolExecutor(4) as pool:d=pd.concat(list(pool.map(weekly,range(1,17))),ignore_index=True).sort_values(TRACK).reset_index(drop=True)
    groups=json.loads(FOLDS.read_text())['folds']; lookup={g:i for i,gs in enumerate(groups) for g in gs};assert list(map(len,groups))==[48]*5 and len(lookup)==240 and set(lookup)==set(d.game_id)
    d['fold']=d.game_id.map(lookup); assert not d.duplicated(TRACK).any(); sets=features(d)
    print('release and labels aligned',len(d),d.player_to_predict.sum(),flush=True)
    result=dict(coverage={'games':int(d.game_id.nunique()),'plays_with_defenders':len(d[PLAY].drop_duplicates()),'defender_tracks':len(d),'selected':int(d.player_to_predict.sum()),'unselected':int((~d.player_to_predict).sum()),'async_defenders':int((~d.sync).sum()),'missing_unique_rx':int(d.receiver_id.isna().sum()),'async_target_for_defenders':int(d.rx_sync.eq(False).sum()),'defenders_per_play':d.groupby(PLAY).size().value_counts().sort_index().to_dict(),'selected_per_play':d.groupby(PLAY).player_to_predict.sum().value_counts().sort_index().to_dict(),
                          'futures':{str(b):dict(tracks=int(m.sum()),has_any=int(d.loc[m,'future_rows'].gt(0).sum()),has_terminal=int(d.loc[m,'end_x'].notna().sum()),future_rows=int(d.loc[m,'future_rows'].sum())) for b,m in [(True,d.player_to_predict),(False,~d.player_to_predict)]}},features=dict(zip(['geometry','geometry_velocity'],sets)))
    result['classifiers']=fit(d,sets); result['regions'],selected=geometry(d)
    result['qualified']=[s for s in REGIONS if result['regions'][s]['passes']]
    profiles=[]
    for name in ['release_landing','release_receiver','release_segment','release_landing_rank','release_receiver_rank','release_segment_rank','num_frames_output','fold']:
        bins=d[name] if name.endswith('rank') or name=='fold' else pd.cut(d[name],[0,2,5,10,15,20,30,np.inf],include_lowest=True)
        for value,g in d.groupby(bins,observed=True):profiles.append({'feature':name,'value':str(value),'rows':len(g),'selected':int(g.player_to_predict.sum()),'selection_rate':float(g.player_to_predict.mean())})
    pd.DataFrame(profiles).to_csv(HERE/'profiles.csv',index=False)
    keep=TRACK+['week','fold','num_frames_output','player_to_predict','future_rows','release_landing','release_receiver','release_segment','release_landing_rank','release_receiver_rank','receiver_id','sync','pred_geometry','pred_geometry_velocity']
    d[keep].to_parquet(OUT/'held_out.parquet',index=False)
    selected[TRACK+['week','fold','end_x','end_y','pred_x','pred_y']+['endpoint_'+k for k in REGIONS+['true_receiver']]].to_parquet(OUT/'selected_endpoints.parquet',index=False)
    for tag,m in [('false_negative',d.player_to_predict),('false_positive',~d.player_to_predict)]:
        exc=d[m & ((d.pred_geometry>=.5)!=d.player_to_predict)].sort_values('pred_geometry',ascending=tag=='false_negative');result[tag+'_examples']=exc[keep].head(10).to_dict('records')
    result['provenance']=dict(raw_sha256=rawsha,folds_sha256=sha(FOLDS),source_sha256=sha(Path(__file__)),protocol_sha256=sha(HERE/'protocol.md'),wall_seconds=time.monotonic()-start,artifact_sha256={p.name:sha(p) for p in OUT.glob('*.parquet')}); (HERE/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print('Qualified:',result['qualified'],flush=True)

if __name__=='__main__': main()
