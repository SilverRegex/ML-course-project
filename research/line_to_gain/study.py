"""Training-game screen: can observed releases recover useful first-down context?"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT))
from research.in_game_motion.screen import folds, TEACHER, TEACHER_PATH, sha, check, write, KEY, paired_game_bootstrap, pooled_rmse, squared_errors
from research.pass_outcome_information import inputs as pb

PROTO='9abe772445ab709acfc1d4db545c1c41943bcd104e959ec4367b16188335a10b'
HALVES='524ac805c4500a59a7da9ab79c4562ea7ef22d36db39973190b08af78fad0a62'
ARMS=('teacher','geometry','prior','release','known'); PLAY=KEY[:2]; TRACK=KEY[:3]
DEPTHS=np.tile([2.,5.,8.,10.,13.,20.],2);CONVERSION=np.repeat([0.,1.],6)

def load_situations(plays):
    path=pb.checked(pb.PBP,pb.ASSET); allow=['old_game_id','play_id','season','week','season_type','down','ydstogo'];filters=[('season','=',2023),('season_type','=','REG'),('week','<=',16),('old_game_id','in',plays.game_id.astype(str).unique().tolist())]
    f=pd.read_parquet(path,columns=allow,filters=filters).rename(columns={'old_game_id':'game_id','week':'external_week'});f.game_id=f.game_id.astype('int64');check((f.play_id==np.floor(f.play_id)).all(),'Non-integer external ID');f.play_id=f.play_id.astype('int64');f=f.merge(plays[PLAY],on=PLAY,validate='many_to_one');duplicates=f.duplicated(PLAY,keep=False);j=plays.merge(f[~duplicates],on=PLAY,how='left',validate='one_to_one',indicator=True);found=j._merge.eq('both');check((j.loc[found,'week']==j.loc[found,'external_week']).all(),'Unexpected season/week join');down=j.down.to_numpy();dist=j.ydstogo.to_numpy();valid=found.to_numpy()&np.isin(down,[1,2,3,4])&np.isfinite(dist)&(dist>=1)&(dist==np.floor(dist));code=np.where(valid,6*(down>=3).astype(int)+np.digitize(dist,[3,6,9,10,15],right=True),-1);return code,dict(unique_matches=int(found.sum()),valid=int(valid.sum()),duplicates=int(duplicates.sum()),missing_or_invalid=int((~valid).sum()),class_counts=np.bincount(code[valid],minlength=12).tolist(),columns=allow)


def state_features(state,sc,release,forecast,ball):
    line=np.minimum(sc+DEPTHS[state],110.)
    off=np.clip((ball-line)/5.,-2,2);close=np.exp(-.5*(np.column_stack((release-line,forecast-line,ball-line))/4)**2)
    flag=CONVERSION[state];return np.column_stack((np.full(len(sc),flag),(line-sc)/10,off,np.abs(off),close,flag*close))


def situation_expectation(probs,sc,release,forecast,ball):
    check(probs.shape==(len(sc),12) and np.allclose(probs.sum(1),1) and (probs>=0).all(),'Invalid state distribution');total=np.zeros((len(sc),10))
    for k in range(12):total+=probs[:,k,None]*state_features(k,sc,release,forecast,ball)
    return total


def fit_classifier(x,c,fit,held):
    ok=fit&(c>=0);prior=(np.bincount(c[ok],minlength=12)+1.)/(ok.sum()+12);scaler=StandardScaler().fit(x[ok]);model=LogisticRegression(C=.2,max_iter=1000,solver='lbfgs').fit(scaler.transform(x[ok]),c[ok]);check(model.n_iter_.max()<1000,'Situation fit did not converge');probs=np.zeros((held.sum(),12));probs[:,model.classes_]=model.predict_proba(scaler.transform(x[held]));return prior,probs


def known(code,prior):
    p=np.broadcast_to(prior,(len(code),12)).copy();ok=code>=0;p[ok]=np.eye(12)[code[ok]];return p


def ridge_fit(x,truth,b):
    mu=x.mean(0);sd=x.std(0).clip(.001);z=np.column_stack((np.ones(len(x)),(x-mu)/sd))*b[:,None];xx=z.T@z;pen=.1*np.diag(xx).mean();xx+=np.diag(np.r_[0.,np.full(x.shape[1],pen)]);return mu,sd,np.linalg.solve(xx,z.T@truth)


def ridge_apply(fit,x,b):
    mu,sd,coef=fit;return b[:,None]*(coef[:1]+((x-mu)/sd)@coef[1:])


def prepare():
    manifest,roster=folds.inputs();plays=roster[PLAY+['week']].astype('int64').sort_values(PLAY,ignore_index=True);code,cov=load_situations(plays);hashes={Path(row['path']).name:row['sha256'] for row in manifest['dataset_files']};ctx=[];actors=[]
    for w,g in plays.groupby('week'):
        geom,tr=pb.observed_week(w,g,hashes);ctx.append(geom);actors.append(tr)
        if w%4==0:print('Verified observed geometry through week',w,flush=True)
    wide=plays[PLAY].merge(pd.concat(ctx),on=PLAY,how='left',validate='one_to_one').drop(columns=PLAY);check(np.isfinite(wide).all().all(),'Missing release feature');tracks=pd.concat(actors).sort_values(TRACK,ignore_index=True);teacher=pd.read_parquet(TEACHER_PATH).sort_values(KEY,ignore_index=True);truth=folds.raw_rows(roster,manifest,folds.RAW,coordinates=True);check(teacher[KEY].equals(truth[KEY]),'Raw teacher roster');h=tracks.num_frames_output.to_numpy(int);tr=np.repeat(np.arange(len(tracks)),h);pi=pd.MultiIndex.from_frame(plays[PLAY]).get_indexer(pd.MultiIndex.from_frame(tracks[PLAY]))[tr];check((pi>=0).all() and np.array_equal(tracks[TRACK].to_numpy()[tr],teacher[TRACK]) and len(pi)==498849,'Track alignment');elapsed=.1*teacher.frame_id.to_numpy();base=teacher[['pred_x','pred_y']].to_numpy();y=truth[['x','y']].to_numpy();release=tracks[['x','y']].to_numpy()[tr];ball=tracks[['ball_land_x','ball_land_y']].to_numpy()[tr];v=tracks[['vx','vy']].to_numpy()[tr];sx=np.where(tracks.play_direction.eq('right'),1.,-1.)[tr];dy=ball[:,1]-release[:,1];sg=np.column_stack((sx,np.where(dy==0,sx,np.sign(dy))));sc=wide.yardline.to_numpy()[pi];attack=lambda pos:np.where(sx>0,pos[:,0],120.-pos[:,0]);rel=attack(release);px=attack(base);bx=attack(ball);x=np.column_stack((elapsed,h[tr]*.1,rel-sc,(ball-release)*sg,v*sg,(base-release)*sg,110-sc));check(np.isfinite(x).all() and np.isfinite(y).all(),'Nonfinite training data');return plays,wide,code,cov,teacher,pi,base,y,sg,x,(sc,rel,px,bx),elapsed**2/(1+elapsed),tracks.player_role.eq('Defensive Coverage').to_numpy()[tr]


def run(out):
    split=ROOT/'research/in_game_motion/fixed_final/result.json';check(sha(HERE/'protocol.md')==PROTO and sha(split)==HALVES and sha(TEACHER_PATH)==TEACHER and sha(Path(pb.__file__))=='dabd90eb864fb2648fc537cb37e34309dda07d46dd694c4ec31749a98d986f28','Changed registered assets');halves=json.loads(split.read_bytes())['folds'];plays,wide,code,cov,teacher,pi,base,y,sg,x,locations,b,defender=prepare();p_game=plays.game_id.to_numpy();games=p_game[pi];res=(y-base)*sg;points={a:np.full_like(base,np.nan) for a in ARMS[1:]};points['teacher']=base;seen=np.zeros(len(plays),int);folds_arr=np.zeros(len(pi),int);prob_true=np.full((len(plays),12),np.nan);prior_full=np.full_like(prob_true,np.nan);geometry=wide.to_numpy();role=defender
    for half,hd in enumerate(halves,1):
        fit=np.isin(p_game,hd['fit']);held=np.isin(p_game,hd['score']);seen[held]+=1;check(len(set(hd['fit'])&set(hd['score']))==0 and set(teacher.loc[teacher.fold==hd['teacher_fold'],'game_id'])==set(hd['fit']+hd['score']),'Invalid teacher-disjoint split');prior,pr=fit_classifier(geometry,code,fit,held);prob_true[held]=pr;prior_full[held]=prior;fit_rows=np.flatnonzero(fit[pi]);test_rows=np.flatnonzero(held[pi]);folds_arr[test_rows]=half
        def expectation(rows,p):return situation_expectation(p,*[a[rows] for a in locations])
        ref=expectation(fit_rows,np.broadcast_to(prior,(len(fit_rows),12)));s_fit=expectation(fit_rows,known(code[pi[fit_rows]],prior))-ref;ref_test=expectation(test_rows,np.broadcast_to(prior,(len(test_rows),12)));z={'prior':np.zeros_like(ref_test),'release':expectation(test_rows,prob_true[pi[test_rows]])-ref_test,'known':expectation(test_rows,known(code[pi[test_rows]],prior))-ref_test}
        for defense in (False,True):
            m=role[fit_rows]==defense;n=role[test_rows]==defense;i=fit_rows[m];j=test_rows[n];geo=ridge_fit(x[i],res[i],b[i]);conditioned=ridge_fit(np.column_stack((x[i],s_fit[m])),res[i],b[i]);points['geometry'][j]=base[j]+sg[j]*ridge_apply(geo,x[j],b[j]);
            for a,v in z.items():points[a][j]=base[j]+sg[j]*ridge_apply(conditioned,np.column_stack((x[j],v[n])),b[j]);
        print('Fitted held-game half',half,'of six, rows',len(test_rows),flush=True)
    check((seen==1).all() and np.all(folds_arr>0) and all(np.isfinite(v).all() for v in points.values()),'Incomplete out-of-game predictions');ok=code>=0;classes=code[ok];ix=np.arange(ok.sum());logloss=lambda p:float(-np.log(np.maximum(p[ok][ix,classes],1e-15)).mean());metric={a:squared_errors(v-y) for a,v in points.items()};stats={};tables=[];pairs=[('release','prior'),('release','teacher'),('release','geometry'),('known','prior'),('known','teacher')];
    for sl,mask in dict(all=np.ones(len(y),bool),late_defenders=role&(teacher.frame_id.to_numpy()>10),**{'half_'+str(j):folds_arr==j for j in range(1,7)}).items():
        ids=games[mask];ss=pd.DataFrame(dict(game_id=ids,rows=1,**{a:v[mask] for a,v in metric.items()})).groupby('game_id').sum();tables.append(ss.reset_index().assign(scope=sl));stats[sl]=dict(rows=int(mask.sum()),rmse={a:pooled_rmse(v[mask]) for a,v in metric.items()},pairs={a+'_vs_'+c:dict(**paired_game_bootstrap(metric[a][mask],metric[c][mask],ids,2000,0),wins=int((ss[a]<ss[c]).sum())) for a,c in pairs})
    out.mkdir(parents=True,exist_ok=False);f=teacher[KEY+['fold']].copy();f['half']=folds_arr;f['defender']=role
    for a,v in points.items():f[[a+'_x',a+'_y']]=v
    p=out/'held_predictions.parquet';f.to_parquet(p,index=False);pd.concat(tables).to_csv(out/'games.csv',index=False,float_format='%.17g');main=stats['all'];check(abs(main['rmse']['teacher']-.499172823474766)<1e-12,'Reference RMSE mismatch');result=dict(protocol=PROTO,code=sha(Path(__file__)),asset=pb.ASSET,teacher_sha256=TEACHER,split_receipt=HALVES,coverage=cov,classifier_features=wide.columns.tolist(),classifier_nll=dict(prior=logloss(prior_full),release=logloss(prob_true)),rows=len(y),games=len(np.unique(games)),plays=len(plays),scores=stats,points=sha(p),game_sums=sha(out/'games.csv'),promote=main['pairs']['release_vs_teacher']['improvement_yards']>=.003 and main['pairs']['release_vs_prior']['ci95_low_yards']>0);write(out/'result.json',result);print(json.dumps(dict(coverage=cov,nll=result['classifier_nll'],all=main),indent=2))

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('out',type=Path);run(cli.parse_args().out)
