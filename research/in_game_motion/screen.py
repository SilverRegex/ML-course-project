"""Training-only, teacher-disjoint test of causal athlete memory within an NFL game."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path[:0]=[str(ROOT/'research/crossfit_champion'),str(ROOT/'scripts')]
import folds
from analyze_leading import paired_game_bootstrap,pooled_rmse,squared_errors

KEY=folds.KEYS; PROTO='1336fab987f07da1320f483bc708b72ccf164baafc779491f5d8b5e71bc0122d';TEACHER='cf565047c5d6b60c332be4ae6f29f76bbf07c3154c8bba41aed25e5d8f0eebb3'
TEACHER_PATH=ROOT/'runtime/crossfit_full_cpu/fb16361988e0af7ea97ee9762605780b62ce3df5/merged/teacher.parquet'; ARMS=('pooled','personal'); sha=folds.file_hash

def check(ok,msg):
    if not ok:raise ValueError(msg)


def write(path,data):
    with path.open('x') as f:json.dump(data,f,indent=2,allow_nan=False);f.write('\n')


def chord(xy):
    span=min(4,xy.shape[1]-1);check(span>0,'Missing history chord')
    now=(xy[:,-1]-xy[:,-span-1])/(.1*span);back=min(4,xy.shape[1]-span-1)
    change=now-(xy[:,-span-1]-xy[:,-span-back-1])/(.1*back) if back else np.zeros_like(now)
    return now,change


def observe(rows):
    rows=rows.sort_values(['nfl_id','frame_id']);meta=rows.drop_duplicates('nfl_id');ids=meta.nfl_id.to_numpy();n=len(ids);fr=rows.frame_id.to_numpy().reshape(n,-1)
    check(np.array_equal(rows.nfl_id,np.repeat(ids,fr.shape[1])) and (np.diff(fr,axis=1)==1).all() and (fr==fr[:1]).all(),'Incomplete active player histories')
    xy=rows[['x','y']].to_numpy().reshape(n,-1,2);last=xy[:,-1];v,dv=chord(xy);role=meta.player_role.to_numpy();defends=role=='Defensive Coverage';receiver,=np.flatnonzero(role=='Targeted Receiver'); qb,=np.flatnonzero(role=='Passer');side=meta.player_side.to_numpy();check(np.array_equal(defends,side=='Defense') and np.isfinite(xy).all(),'Bad team or tracking data')
    ball=meta[['ball_land_x','ball_land_y']].iloc[0].to_numpy();sx=1. if meta.play_direction.iat[0]=='right' else -1.;sy=np.sign(ball[1]-last[qb,1]) or sx;sg=np.array([sx,sy]);h=int(meta.num_frames_output.iat[0]);check(1<=h<=48 and meta.num_frames_output.nunique()==1,'Bad horizon')
    delta=last[None,:,:]-last[:,None,:];dist=np.linalg.norm(delta,axis=-1);dist[side[None,:]==side[:,None]]=np.inf;op=dist.argmin(1);gap=dist[np.arange(n),op];check(np.isfinite(gap).all(),'No observed opponent');toward=(delta[np.arange(n),op]*(v-v[op])).sum(1)/np.maximum(gap,.001)
    seven=np.column_stack((v*sg,dv*sg,gap,toward,np.linalg.norm(last-last[receiver],axis=-1)));cur=np.column_stack((seven,(ball-last)*sg,(last[receiver]-last)*sg,np.full(n,h)))
    check(np.isfinite(cur).all() and np.isin(role[meta.player_to_predict],['Targeted Receiver','Defensive Coverage']).all(),'Bad role/current features')
    return ids,defends,role,meta.player_to_predict.to_numpy(bool),h,sg,seven,cur


class Bank:
    def __init__(self):
        self.personal=defaultdict(list);self.sides=defaultdict(list);self.visited=set()

    @staticmethod
    def recent(history,play):
        return [v for p,v in history if p<play][-8:]

    def query(self,play,player,side,current):
        a=self.recent(self.personal[(player,side)],play);b=self.recent(self.sides[side],play);n=len(a)
        if not n:return 0,np.zeros((2,7))
        check(b,'Missing comparison history');return n,(n/(n+4))*(np.stack([np.mean(b,axis=0), np.mean(a,axis=0)])-current)

    def add(self,play,ids,side,role,motion):
        check(play not in self.visited,'Duplicate play insertion');self.visited.add(play)
        for player,d,r,v in zip(ids,side,role,motion,strict=True):
            if r!='Passer':self.personal[(int(player),bool(d))].append((play,v.copy()))
        for d in (False,True):
            mask=(side==d)&(role!='Passer')
            if mask.any():self.sides[d].append((play,motion[mask].mean(0)))


def get_features(manifest,roster):
    # The pinned split serializes numeric identifiers as strings; raw weekly CSVs use integers.
    roster=roster.astype({'game_id':'int64','play_id':'int64'})
    out=[];reversals=0;raws={};max_game_visits=0
    for w,grp in roster.groupby('week'):
        name=f'data/raw/train/input_2023_w{w:02}.csv';entry,=[x for x in manifest['dataset_files'] if x['path']==name];check(sha(ROOT/name)==entry['sha256'] and 1<=w<=16,'Non-training or changed raw input');raws[name]=entry['sha256'];raw=pd.read_csv(ROOT/name,usecols=KEY+['x','y','player_role','player_side','num_frames_output','play_direction','ball_land_x','ball_land_y','player_to_predict']);wanted=set(grp[KEY[:2]].itertuples(index=False,name=None));banks={}
        for (g,p),rows in raw.groupby(KEY[:2],sort=False):
            if (g,p) not in wanted:continue
            ids,defends,role,req,h,sg,seven,cur=observe(rows);bank=banks.setdefault(g,Bank());reversals+=int(bool(bank.visited) and p<max(bank.visited))
            for j in np.flatnonzero(req):
                n,delta=bank.query(p,ids[j],bool(defends[j]),seven[j]);out.append(((g,p,ids[j]),h,sg,bool(defends[j]),n,cur[j],delta))
            bank.add(p,ids,defends,role,seven);wanted.remove((g,p))
        check(not wanted,'Missing retained releases');max_game_visits=max(max_game_visits,*[len(b.visited) for b in banks.values()]);print('Observed week',w,'of 16;',len(out),'requested tracks',flush=True)
    out.sort(key=lambda v:v[0]);keys,h,sg,defends,counts,cur,delta=map(np.asarray,zip(*out));check(len(keys)==40981 and int(h.sum())==498849,'Missing requested tracks')
    return keys,h,sg,defends,counts,cur,delta,dict(weeks=raws,out_of_play_id_order_encounters=reversals,max_plays_in_one_game=max_game_visits)


def coverage(mask,n):
    return dict(tracks=int(mask.sum()),any_history=int((mask&(n>0)).sum()),eight_prior=int((mask&(n==8)).sum()),mean_prior=float(n[mask].mean()))


def screen(out):
    check(sha(HERE/'protocol.md')==PROTO and sha(TEACHER_PATH)==TEACHER,'Wrong protocol or held-game teacher');manifest,roster=folds.inputs();plan=json.loads((ROOT/'research/crossfit_champion/game_folds.json').read_bytes());merge=json.loads((ROOT/'research/crossfit_champion/production_merge.json').read_bytes());check(merge['teacher_sha256']==TEACHER and merge['assignment_sha256']==folds.hash_json(plan),'Unexpected fold/teacher binding')
    keys,h,sg,d,n,cur,delta,raw=get_features(manifest,roster);tracks=np.repeat(np.arange(len(keys)),h);st=np.r_[0,h.cumsum()[:-1]];t=(np.arange(len(tracks))-st[tracks]+1)*.1;basis=t*t/(1+t);teacher=pd.read_parquet(TEACHER_PATH).sort_values(KEY,ignore_index=True);truth=folds.raw_rows(roster,manifest,folds.RAW,coordinates=True);check(truth[KEY].equals(teacher[KEY]) and np.array_equal(truth[KEY[:3]],keys[tracks]) and np.array_equal(truth.frame_id,np.rint(t*10)),'Changed raw frame keys')
    y=truth[['x','y']].to_numpy();base=teacher[['pred_x','pred_y']].to_numpy();res=(y-base)*sg[tracks];weight=np.add.reduceat(basis*basis,st); rhs=np.add.reduceat(basis[:,None]*res,st,axis=0);tilt=cur[:,0:1]/5;X={a:np.column_stack((cur,delta[:,j],delta[:,j]*h[:,None]/20,delta[:,j]*tilt)) for j,a in enumerate(ARMS)}
    coef={a:np.full((len(keys),2),np.nan) for a in ARMS};membership=[];exposure=np.zeros(len(keys),dtype=int);half=np.zeros(len(keys),dtype=int)
    for fold in plan['folds']:
        gid=sorted(fold['held_out_games'],key=lambda g:hashlib.sha256(f'within-game-motion-v1:{g}'.encode()).digest());check(len(gid)==80 and set(gid).isdisjoint(fold['training_games']) and set(teacher.loc[teacher.fold==fold['fold'],'game_id'])==set(gid),'Teacher training game contamination')
        for fitting,testing in ((gid[:40],gid[40:]),(gid[40:],gid[:40])):
            held=np.isin(keys[:,0],testing);fit=np.isin(keys[:,0],fitting);membership.append(dict(teacher_fold=fold['fold'],fit=fitting,score=testing));exposure[held]+=1;half[held]=len(membership)
            for side in (False,True):
                i=fit&(d==side);j=held&(d==side)
                for a in ARMS:
                    x=X[a];mu=x[i].mean(0);sd=np.maximum(x[i].std(0),.001); xx=np.column_stack((np.ones(len(keys)),(x-mu)/sd));v=xx[i];gram=v.T@(weight[i,None]*v);lam=.1*np.diag(gram).mean(); gram+=np.diag(np.r_[0.,np.full(x.shape[1],lam)]); b=np.linalg.solve(gram,v.T@rhs[i]);coef[a][j]=xx[j]@b
    check((exposure==1).all() and all(np.isfinite(v).all() for v in coef.values()),'Non-exhaustive or nonfinite crossfit');pts={'teacher':base,**{a:base+basis[:,None]*sg[tracks]*v[tracks] for a,v in coef.items()}};errors={a:squared_errors(v-y) for a,v in pts.items()};games=truth.game_id.to_numpy();stats={};gs=[]
    for label,mask in dict(all=np.ones(len(games),bool),late_defender=d[tracks]&(t>1),with_history=n[tracks]>0,**{'half_'+str(k):half[tracks]==k for k in range(1,7)}).items():
        by=pd.DataFrame(dict(game_id=games[mask],rows=1,**{a:e[mask] for a,e in errors.items()})).groupby('game_id').sum();gs.append(by.reset_index().assign(scope=label));stats[label]=dict(rows=int(mask.sum()),rmse={a:pooled_rmse(e[mask]) for a,e in errors.items()},paired={a:dict(**paired_game_bootstrap(errors['personal'][mask],errors[a][mask],games[mask],2000,0),games_won=int((by.personal<by[a]).sum())) for a in ('pooled','teacher')})
    check(abs(stats['all']['rmse']['teacher']-.499173)<.0000006,'Raw held-game teacher does not reproduce');out.mkdir(parents=True,exist_ok=False);pd.concat(gs).to_csv(out/'games.csv',index=False,float_format='%.17g');f=teacher[KEY+['fold']].copy();f['half']=half[tracks];f['prior_plays']=n[tracks]
    for a,v in pts.items():f[[a+'_x',a+'_y']]=v
    p=out/'held_predictions.parquet';f.to_parquet(p,index=False);c=stats['all']['paired'];result=dict(protocol=PROTO,source=sha(Path(__file__)),teacher=TEACHER,raw_inputs=raw,rows=len(y),games=len(np.unique(games)),tracks=len(keys),folds=membership,coverage={a:coverage(m,n) for a,m in [('all',np.ones(len(n),bool)),('receivers',~d),('defenders',d)]},scores=stats,predictions_sha256=sha(p),game_sums=sha(out/'games.csv'),promote=c['pooled']['improvement_yards']>=.003 and c['pooled']['ci95_low_yards']>0 and c['teacher']['improvement_yards']>0);write(out/'result.json',result);print(json.dumps(stats['all'],indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('out',type=Path);screen(parser.parse_args().out)
