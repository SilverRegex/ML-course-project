"""Chronological roster-linked unit priors in original field yards."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]; RUN=ROOT/'runtime/unit_playbook'
KEY=['game_id','play_id','nfl_id','frame_id']; PLAY=KEY[:2]; PLAYER=KEY[:3]
ARMS=('pooled','unit','shuffled'); FROZEN='c64c497c7e8c153718e1ee767748087dc84f263baa0cf89db1d5e179eef107a1'
FEATURE_HASH={'training':'cabffc88aae0cc9cbd18f316d01c9ab3be1016351cbd1ac8fac20b8b6135fdbc','validation':'02f06a7f73bdb75236fb24e11ea070caeb6eae3e59cee7d2f2fc21b0bfb964ea'}
SPLIT=ROOT/'data/cache/leading_reference/split.json'; MANIFEST=SPLIT.with_name('manifest.json')
RIDGE=.05*np.eye(8); PSEUDO=3.
sys.path.insert(0,str(ROOT/'scripts'))
from analyze_leading import paired_game_bootstrap,pooled_rmse,squared_errors


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def check(p,h):
    if sha(p)!=h:raise ValueError(f'Source digest changed: {p}')


def write(p,value):
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(p)


def digest(obj):return hashlib.sha256(json.dumps(obj,separators=(',',':'),allow_nan=False).encode()).hexdigest()


@dataclass
class Release:
    game:int; play:int; week:int; roster:frozenset; ids:np.ndarray; cv:np.ndarray; signs:np.ndarray; feature:np.ndarray; b:np.ndarray


def releases(split):
    check(HERE/'protocol.md',FROZEN);check(SPLIT,'c0c979e0572556c80ade0f72bff93551b122d3b1900e326a132ab0989d6ea48a');plays=pd.DataFrame(json.loads(SPLIT.read_bytes())[split])[PLAY+['week']].astype('int64')
    path=ROOT/'data/cache'/('feats_train.parquet' if split=='training' else 'feats_val.parquet');check(path,FEATURE_HASH[split]);cols=PLAYER+['week','play_direction','player_to_predict','player_role','num_frames_output','x','y','s','dir','ball_land_x','ball_land_y'];raw=pd.read_parquet(path,columns=cols,use_threads=False)
    table=raw.merge(plays,on=PLAY+['week'],validate='many_to_one').sort_values(PLAYER);out={}
    for (g,p),rows in table.groupby(PLAY,sort=False):
        ids=rows.nfl_id.to_numpy();role=rows.player_role.to_numpy();defends=role=='Defensive Coverage';sel=defends&rows.player_to_predict.to_numpy(bool);target=np.flatnonzero(role=='Targeted Receiver');h=int(rows.num_frames_output.iat[0]);t=np.arange(1,h+1)*.1
        if len(set(ids))!=len(ids) or len(target)!=1 or rows.num_frames_output.nunique()!=1 or not defends.any():raise ValueError(f'Invalid roster/horizon: {(g,p)}')
        xy=rows[['x','y']].to_numpy(np.float64);ball=rows[['ball_land_x','ball_land_y']].iloc[0].to_numpy(np.float64);sgn=1 if rows.play_direction.iat[0]=='right' else -1
        sy=np.sign(ball[1]-xy[defends,1].mean());signs=np.array([sgn,sy if sy else sgn]);d=np.deg2rad(rows.dir.to_numpy(np.float64)[sel]);v=rows.s.to_numpy(np.float64)[sel,None]*np.column_stack((np.sin(d),np.cos(d)))
        cv=xy[sel,None,:]+t[None,:,None]*v[:,None,:];feature=np.zeros(8)
        if sel.any():
            anchor=xy[sel].mean(0);feature=np.r_[1.,v.mean(0)*signs/6.,(ball-anchor)*signs/12.,(xy[target[0]]-anchor)*signs/8.,.1*h/2-.75].clip(-3.,3.)
        q=Release(int(g),int(p),int(rows.week.iat[0]),frozenset(map(int,ids[defends])),ids[sel],cv,signs,feature,t*t/(1+t));out[(q.game,q.play)]=q
    if len(out)!=len(plays):raise ValueError('Retained play universe mismatch')
    return out


def raw_labels(weeks):
    check(MANIFEST,'cd12c663f1a9205544bf151e216eb9c0fd4829ac033c6c1fcf2d9ddb7e4c1d45');files={r['path']:r['sha256'] for r in json.loads(MANIFEST.read_bytes())['dataset_files']};parts=[];hashes={}
    for week in weeks:
        path=f'data/raw/train/output_2023_w{week:02d}.csv';check(ROOT/path,files[path]);hashes[path]=files[path];parts.append(pd.read_csv(ROOT/path,usecols=KEY+['x','y'],float_precision='round_trip').assign(week=week))
    frame=pd.concat(parts,ignore_index=True).sort_values(KEY).reset_index(drop=True)
    if frame.duplicated(KEY).any() or not np.isfinite(frame[['x','y']]).all().all():raise ValueError('Invalid labels')
    return frame,hashes


def observations(q,rows):
    selected=rows[rows.nfl_id.isin(q.ids)];h=len(q.b)
    if not np.array_equal(selected.nfl_id,np.repeat(q.ids,h)) or not np.array_equal(selected.frame_id,np.tile(np.arange(1,h+1),len(q.ids))):raise ValueError('Unmatched defender tracks')
    return selected[['x','y']].to_numpy().reshape(len(q.ids),h,2)


def unit_components(plays):
    parent={}
    def root(i):
        while parent[i]!=i:i=parent[i]
        return i
    for q in plays:
        for i in q.roster:parent.setdefault(i,i)
        i=min(q.roster)
        for j in q.roster:
            a,b=root(i),root(j);parent[max(a,b)]=min(a,b)
    groups=defaultdict(set)
    for i in parent:groups[root(i)].add(i)
    return {k:frozenset(v) for k,v in groups.items()}


def make_bank(plays,labels):
    bygame=defaultdict(list)
    for q in plays.values():bygame[q.game].append(q)
    bank=[]
    for game,qs in sorted(bygame.items()):
        comp=unit_components(qs);stats={root:[np.zeros((8,8)),np.zeros((8,2)),0] for root in comp};mapping={v:root for root,ids in comp.items() for v in ids};w=qs[0].week
        for q in qs:
            if not len(q.ids):continue
            y=labels[q.game,q.play];c=((y-q.cv)*q.signs).mean(0);g,z,_=stats[mapping[min(q.roster)]];g+=np.outer(q.feature,q.feature)*np.mean(q.b**2);z+=np.outer(q.feature,np.mean(q.b[:,None]*c,axis=0));stats[mapping[min(q.roster)]][2]+=1
        for root,roster in sorted(comp.items()):
            g,z,n=stats[root]
            if n:bank.append(dict(game=game,week=w,roster=sorted(roster),plays=n,gram=(g/n).tolist(),rhs=(z/n).tolist()))
    return bank


class Prior:
    def __init__(self,bank):
        self.records=bank;self.rosters=[set(r['roster']) for r in bank];self.games=np.array([r['game'] for r in bank]);self.weeks=np.array([r['week'] for r in bank]);self.maxweek=int(self.weeks.max());self.allgames=set(self.games);self.bank_games=sorted(map(int,self.allgames));self.shuf=np.arange(len(bank));rng=np.random.default_rng(846)
        for week in sorted(set(self.weeks)):
            ids=rng.permutation(np.where(self.weeks==week)[0]);self.shuf[ids]=np.roll(ids,1)
        if np.any(self.shuf==np.arange(len(bank))) or not np.array_equal(self.weeks,self.weeks[self.shuf]):raise ValueError('Invalid unit shuffle')
        self.g=np.array([r['gram'] for r in bank]);self.z=np.array([r['rhs'] for r in bank]);self.pg=self.g.mean(0)+RIDGE;self.pooled=np.linalg.solve(self.pg,self.z.mean(0));self.inverted=defaultdict(list)
        for i,roster in enumerate(self.rosters):
            for player in roster:self.inverted[player].append(i)
        self.coeff_cache={}

    def donors(self,q):
        if q.game in self.allgames or q.week<=self.maxweek:raise ValueError('Potential contemporaneous or future donor')
        overlaps=Counter(i for player in q.roster for i in self.inverted.get(player,()));bygame=defaultdict(list)
        for i,k in overlaps.items():
            if k>=3 and 2*k>=len(q.roster):bygame[int(self.games[i])].append((k,i))
        matched=[];amb=0
        for _,rank in sorted(bygame.items()):
            rank.sort(reverse=True)
            if len(rank)>1 and rank[0][0]==rank[1][0]:amb+=1
            else:matched.append(rank[0][1])
        return tuple(matched),amb

    def beta(self,ids):
        if not ids:return self.pooled
        if ids not in self.coeff_cache:
            ix=np.array(ids);n=len(ix);self.coeff_cache[ids]=np.linalg.solve(self.g[ix].sum(0)+n*RIDGE+PSEUDO*self.pg,self.z[ix].sum(0)+PSEUDO*self.pg@self.pooled)
        return self.coeff_cache[ids]

    def predict(self,q):
        ids,amb=self.donors(q);sh=tuple(int(self.shuf[i]) for i in ids);betas=(self.pooled,self.beta(ids),self.beta(sh));coeff=np.stack([q.feature@b*q.signs for b in betas]);paths=q.cv[None]+coeff[:,None,None,:]*q.b[None,None,:,None]
        return paths,dict(game=q.game,play=q.play,week=q.week,matched=list(ids),shuffled=list(sh),ambiguous_games=amb)


def compare(errors,games,pairs):
    summary={}
    for a,b in pairs:
        val=paired_game_bootstrap(errors[a],errors[b],games,2000,0);d=pd.Series(errors[b]-errors[a]).groupby(np.asarray(games)).sum();val['games_won']=int((d>0).sum());summary[a+'_vs_'+b]=val
    return dict(rows=len(games),rmse_yards={n:pooled_rmse(x) for n,x in errors.items()},pairs=summary)


def diagnostics(log):
    n=np.array([len(x['matched']) for x in log]);return dict(plays=len(log),without_match=int((n==0).sum()),median_matched_games=float(np.median(n)),mean_matched_games=float(n.mean()),maximum_matched_games=int(n.max()),ambiguous_games=sum(x['ambiguous_games'] for x in log),mapping_digest=digest(log))
