"""Five whole-game folds for outcome classification and outcome-conditioned defender errors."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

from inputs import ASSET, CLASSES, FOLD_SHA, HERE, KEY, ORIGIN_SHA, OUT, PROTOCOL, SPLIT_SHA, data, require, sha, write_json

ARMS=('native','pooled','release','oracle','shuffled')
CLASSIFIER=dict(max_iter=150,learning_rate=.06,max_leaf_nodes=15,min_samples_leaf=30,l2_regularization=3.,max_bins=127,random_state=427,early_stopping=False)


def probability_fit(x,code,fold):
    probs=np.empty((len(x),3));prior=np.empty_like(probs)
    for k in range(5):
        train=(fold!=k)&(code>=0);test=fold==k;cnt=np.bincount(code[train],minlength=3)
        require((cnt>0).all(),'Empty training class');prior[test]=cnt/cnt.sum()
        model=HistGradientBoostingClassifier(**CLASSIFIER).fit(x[train],code[train]);probs[test]=model.predict_proba(x[test]);require(np.array_equal(model.classes_,[0,1,2]),'Class ordering mismatch')
    def metrics(pred):
        ok=code>=0;y=code[ok];p=pred[ok];oh=np.eye(3)[y]
        return dict(log_loss=log_loss(y,p,labels=[0,1,2]),brier=float(((oh-p)**2).sum(1).mean()),accuracy=accuracy_score(y,p.argmax(1)),
                    auc={c:roc_auc_score(y==i,p[:,i]) for i,c in enumerate(CLASSES)})
    return probs,prior,dict(heldout=metrics(probs),prior=metrics(prior))


def design(native,track,pi,rt,clock):
    pos=track[['x','y']].to_numpy();vel=track[['vx','vy']].to_numpy();ball=track[['ball_land_x','ball_land_y']].to_numpy();h=track.num_frames_output.to_numpy()
    attack=np.where(track.play_direction.eq('right'),1.,-1.);sy=np.sign(ball[:,1]-pos[:,1]);axes=np.column_stack((attack,np.where(sy==0,attack,sy)))
    rx=track.player_role.eq('Targeted Receiver').to_numpy();rx_track=np.full(pi.max()+1,-1);rx_track[pi[rx]]=np.flatnonzero(rx);ri=rx_track[pi]
    require((ri>=0).all() and rx.sum()==len(rx_track) and np.array_equal(h,h[ri]),'Receiver alignment')
    starts=h.cumsum()-h;rxrow=starts[ri[rt]]+clock-1;dr=np.flatnonzero(~rx[rt]);tr=rt[dr];r=ri[tr];sign=axes[tr]
    forecast=native[dr];receiver=native[rxrow[dr]];own_d=(forecast-pos[tr])*sign;rx_d=(receiver-pos[r])*sign;gap=(pos[r]-pos[tr])*sign
    t=clock[dr]/10.;H=h[tr]/10.;rem=H-t;fraction=t/H;flight=(ball[tr]-forecast)*sign;fg=(receiver-forecast)*sign
    field=np.where(sign>0,pos[tr],np.array([120.,53.3])-pos[tr]);distance=lambda z:np.linalg.norm(z,axis=1)
    values=np.column_stack((t,H,rem,fraction,t*t,H*H,t*H,field,(ball[tr]-pos[tr])*sign,gap,distance(gap),vel[tr]*sign,vel[r]*sign,
                            own_d,rx_d,fg,distance(fg),flight,distance(flight),(ball[tr]-receiver)*sign,
                            own_d*t[:,None],rx_d*t[:,None],fg*fraction[:,None],flight*fraction[:,None],np.bincount(pi)[pi[tr]]-1))
    require(np.isfinite(values).all(),'Nonfinite correction feature');return dr,values,sign


def corrections(baseline,y,dr,x,sign,rowpi,clock,fold,code,shuffled,probs,prior):
    target=(y[dr]-baseline[dr])*sign;pi=rowpi[dr];band=np.digitize(clock[dr],[6,11,21]);ff=fold[pi]
    predicted={a:baseline.copy() for a in ARMS};written=np.zeros(len(dr),int)
    for k in range(5):
        require(np.allclose(prior[fold==k],prior[fold==k][0]),'Prior differs within fold')
        p=prior[fold==k][0]
        for b in range(4):
            train=(ff!=k)&(band==b);test=(ff==k)&(band==b);xt=x[train];yv=target[train]
            if not test.any():continue
            mu=xt.mean(0);std=xt.std(0);std[std<1e-8]=1.;zt=(xt-mu)/std;zv=(x[test]-mu)/std
            slope=np.linalg.solve(zt.T@zt+.001*len(xt)*np.eye(xt.shape[1]),zt.T@(yv-yv.mean(0)));bias=yv.mean(0)
            pooled=zv@slope+bias;res=yv-(zt@slope+bias);zt=np.column_stack((np.ones(len(zt)),zt));zv=np.column_stack((np.ones(len(zv)),zv))
            pred={'pooled':pooled};all_train=pi[train];all_test=pi[test]
            for tag,classes in [('actual',code),('shuffled',shuffled)]:
                weights=[]
                for j in range(3):
                    flag=classes[all_train]==j;a=zt[flag];penalty=32.+.01*len(a)
                    weights.append(np.linalg.solve(a.T@a+penalty*np.eye(a.shape[1]),a.T@res[flag]))
                # Both label-based and probability-based arms use precisely the same fitted effects.
                inc=np.stack([zv@w for w in weights],axis=1);inc-=np.einsum('c,ncd->nd',p,inc)[:,None,:]
                obs=classes[all_test];oracle=np.zeros_like(pooled);known=obs>=0;oracle[known]=inc[known,obs[known]]
                if tag=='actual':
                    pred['oracle']=pooled+oracle;pred['release']=pooled+np.einsum('nc,ncd->nd',probs[all_test],inc)
                else:pred['shuffled']=pooled+oracle
            for a,v in pred.items():predicted[a][dr[test]]+=v*sign[test]
            written[test]+=1
    require(np.all(written==1) and all(np.isfinite(v).all() for v in predicted.values()),'Unscored defender rows')
    return predicted


def summary(meta,y,pred):
    err={a:np.square(xy-y).sum(1) for a,xy in pred.items()};late=meta.frame_id.gt(10).to_numpy();d=meta.defender.to_numpy();masks=dict(all_rows=np.ones(len(y),bool),all_defenders=d,late_defenders=d&late,
        first_second_defenders=d&~late,frame21plus_defenders=d&meta.frame_id.gt(20).to_numpy())
    stats={};records=[]
    for key,mask in masks.items():
        g=pd.DataFrame(dict(game_id=meta.game_id.to_numpy()[mask],fold=meta.fold.to_numpy()[mask],rows=1,**{a:v[mask] for a,v in err.items()})).groupby(['game_id','fold']).sum().reset_index()
        draws=np.random.default_rng(427).integers(0,len(g),size=(3000,len(g)));den=2*g.rows.to_numpy()[draws].sum(1)
        rmse={a:float(np.sqrt(v[mask].mean()/2)) for a,v in err.items()};pairs={}
        for a,c in [('pooled','native'),('oracle','pooled'),('release','pooled'),('shuffled','pooled'),('oracle','shuffled'),('release','oracle')]:
            es=g[a].to_numpy();cs=g[c].to_numpy();di=cs-es
            mb=(cs[draws].sum(1)-es[draws].sum(1))/den;rb=np.sqrt(cs[draws].sum(1)/den)-np.sqrt(es[draws].sum(1)/den)
            pairs[a+'_vs_'+c]=dict(mse_gain=float(di.sum()/(2*g.rows.sum())),rmse_gain=rmse[c]-rmse[a],mse_ci95=np.quantile(mb,[.025,.975]).tolist(),rmse_ci95=np.quantile(rb,[.025,.975]).tolist(),
                      wins=int((di>0).sum()),ties=int((di==0).sum()),fold_mse_gain={str(i):float((h[c]-h[a]).sum()/(2*h.rows.sum())) for i,h in g.groupby('fold')})
        og=pairs['oracle_vs_pooled']['mse_gain'];ag=pairs['release_vs_pooled']['mse_gain']
        stats[key]=dict(rows=int(mask.sum()),games=len(g),rmse_yards=rmse,paired=pairs,attainable_fraction_of_oracle_mse_gain=ag/og if og>0 else None,
                        oracle_percent_mse_reduction=100*og/rmse['pooled']**2,release_percent_mse_reduction=100*ag/rmse['pooled']**2)
        records.append(g.assign(population=key))
    return stats,pd.concat(records,ignore_index=True)


def audit(output):
    require(os.getenv('CUDA_VISIBLE_DEVICES')=='' and len(os.sched_getaffinity(0))<=4,'CPU only, at most four cores');output.mkdir(parents=True,exist_ok=False)
    started=time.monotonic();plays,code,coverage,x,tracks,pi,rt,clock,truth,champion,manifest=data()
    fold=plays.fold.to_numpy();features=x.columns.tolist();require(np.isfinite(x).all().all() and not set(x)&set(KEY+['week','fold','old_game_id','modern','interception','complete_pass','incomplete_pass']),'Feature firewall')
    probs,prior,metrics=probability_fit(x.to_numpy(float),code,fold);lens=x.flight_seconds.to_numpy()*10
    rng=np.random.default_rng(427);shuffled=code.copy();stratum=np.digitize(np.rint(lens).astype(int),[11,16]);
    for k in range(5):
        for b in range(3):
            ix=np.flatnonzero((fold==k)&(stratum==b));shuffled[ix]=code[rng.permutation(ix)]
            require(np.array_equal(np.sort(shuffled[ix]),np.sort(code[ix])),'Shuffle count mismatch')
    ptable=plays[KEY[:2]+['week','fold']].copy();ptable['outcome']=code;ptable['shuffled_outcome']=shuffled
    for j,c in enumerate(CLASSES):ptable['estimated_'+c]=probs[:,j];ptable['prior_'+c]=prior[:,j]
    ptable.to_parquet(output/'oof_outcomes.parquet',index=False)
    game=plays.game_id.to_numpy()[pi[rt]];d=tracks.player_role.eq('Defensive Coverage').to_numpy()[rt];meta=pd.DataFrame(dict(game_id=game,play_id=plays.play_id.to_numpy()[pi[rt]],nfl_id=tracks.nfl_id.to_numpy()[rt],frame_id=clock,fold=fold[pi[rt]],defender=d))
    raw=meta.copy();raw[['x','y']]=truth;records=[];models={};classes={};late=d&(clock>10)
    for k,label in enumerate(CLASSES):
        sel=code[pi[rt]]==k;classes[label]=dict(plays=int(np.sum(code==k)),defender_rows=int((sel&d).sum()),late_defender_rows=int((sel&late).sum()),
             late_plays=len(meta.loc[sel&late,KEY[:2]].drop_duplicates()),fold_plays=np.bincount(fold[code==k],minlength=5).tolist())
    pos=tracks[['x','y']].to_numpy();velocity=tracks[['vx','vy']].to_numpy();cv=pos[rt]+clock[:,None]*.1*velocity[rt]
    for arm,base in [('champion',champion),('tracking_cv',cv)]:
        dr,design_x,sign=design(base,tracks,pi,rt,clock);require(len(dr)==356646,'Lost defender rows')
        pred=corrections(base,truth,dr,design_x,sign,pi[rt],clock,fold,code,shuffled,probs,prior)
        models[arm],g=summary(meta,truth,pred);records.append(g.assign(proposal=arm))
        for a,xy in pred.items():raw[[arm+'_'+a+'_x',arm+'_'+a+'_y']]=xy
        print(arm,'late',json.dumps({k:models[arm]['late_defenders']['paired'][k] for k in ['oracle_vs_pooled','release_vs_pooled','shuffled_vs_pooled']}),flush=True)
    floats=list(raw.select_dtypes('float').columns)
    raw.to_parquet(output/'oof_coordinates.parquet',index=False,compression='zstd',compression_level=8,
                   use_byte_stream_split=floats,use_dictionary=[k for k in raw if k not in floats and k!='defender'])
    pd.concat(records).to_csv(output/'game_sums.csv',index=False,float_format='%.17g')
    require(raw[KEY].duplicated().sum()==0 and len(raw)==498849 and (raw.loc[~d,'champion_oracle_x']==raw.loc[~d,'champion_pooled_x']).all(),'Coverage mismatch')
    result=dict(protocol_sha256=PROTOCOL,pbp_sha256=ASSET,roster_sha256=SPLIT_SHA,game_fold_sha256=FOLD_SHA,source_manifest_sha256=ORIGIN_SHA,
           source_champion_sha256=manifest['checkpoint_sha256'],training_artifacts={k:v for k,v in manifest['artifacts'].items() if k.startswith('train')},coverage=coverage,outcomes=classes,
           row_counts=dict(plays=len(plays),games=len(set(game)),tracks=len(tracks),rows=len(raw),defender_rows=int(d.sum()),late_defender_rows=int(late.sum())),
           classifier_config=CLASSIFIER,classifier_features=features,probability_metrics=metrics,models=models,fold_games=[48]*5,seconds=time.monotonic()-started,
           files_sha256={k:sha(output/k) for k in ['game_sums.csv','oof_outcomes.parquet','oof_coordinates.parquet']},code_sha256={p.name:sha(p) for p in [HERE/'inputs.py',Path(__file__)]},
           dependencies={k:version(k) for k in ('numpy','pandas','pyarrow','scikit-learn')},python=sys.version.split()[0])
    write_json(output/'result.json',result);print('Finished',result['row_counts'],metrics,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=OUT/'screen');audit(p.parse_args().output)
