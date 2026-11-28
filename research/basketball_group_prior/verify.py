"""Rebuild eligibility, cross-fit readouts and game scores without using the screen runner."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

ROOT=Path(__file__).resolve().parents[2]
KEY=['game_id','play_id','nfl_id','frame_id'];TRACK=KEY[:3];PLAY=KEY[:2]

def read(p):return json.loads(p.read_bytes())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(ok,msg):
    if not ok:raise ValueError(msg)

def raw(run):
    roster=pd.DataFrame(read(ROOT/'data/cache/leading_reference/split.json')['training']);roster[PLAY]=roster[PLAY].astype('int64')
    hashes={v['path']:v['sha256'] for v in read(ROOT/'data/source_manifest.json')['verified_files']};truth=[];members=[];proxy_in_roster=0
    for w,grp in roster.groupby('week'):
        def csv(k,cols):
            name=f'data/raw/train/{k}_2023_w{w:02d}.csv';path=ROOT/name;check(sha(path)==hashes[name],'Changed NFL source');return pd.read_csv(path,usecols=cols,float_precision='round_trip').merge(grp[PLAY],on=PLAY,validate='many_to_one')
        truth.append(csv('output',KEY+['x','y'])); h=csv('input',KEY+['x','y','player_role','player_side','player_to_predict','play_direction']);counts=h.groupby(PLAY).frame_id.nunique();last=h.sort_values('frame_id').drop_duplicates(TRACK,keep='last')
        for k,g in last.groupby(PLAY):
            selected=set();rx=g[g.player_role=='Targeted Receiver'];qb=g[g.player_role=='Passer'];check(len(rx)==len(qb)==1,'Ambiguous supplied role')
            if counts[k]>=17 and g.player_side.value_counts().reindex(['Defense','Offense'],fill_value=0).min()>=5:
                xy=g[['x','y']].to_numpy();canonical=(np.array([120.,53.3])-xy if g.play_direction.iat[0]=='left' else xy).astype('float32').astype('float64'); off=g.player_side.eq('Offense').to_numpy();ids=g.nfl_id.to_numpy();r=int(rx.nfl_id.iat[0]); distances=((canonical-canonical[ids==r])**2).sum(1);ranked=g.assign(d=distances).sort_values(['d','nfl_id']);selected=set([r,*ranked.loc[(ranked.nfl_id!=r)&ranked.player_side.eq('Offense'),'nfl_id'].head(4),*ranked.loc[ranked.player_side.eq('Defense'),'nfl_id'].head(5)]);check(len(selected)==10,'Not ten distinct player nodes');proxy_in_roster+=int(int(qb.nfl_id.iat[0]) in selected)
            for row in g[g.player_to_predict].itertuples():members.append((*k,row.nfl_id,row.nfl_id in selected,row.player_role))
    return pd.concat(truth,ignore_index=True).sort_values(KEY,ignore_index=True),pd.DataFrame(members,columns=TRACK+['eligible','player_role']).sort_values(TRACK,ignore_index=True),proxy_in_roster


def verify(run):
    out=run/'result';r=read(out/'result.json');seal=read(run/'seal.json');check(seal==r['seal'] and sha(run/'features.parquet')==seal['features'] and sha(out/'held.parquet')==r['predictions'] and sha(out/'games.csv')==r['game_sums'],'Unbound outputs')
    yframe,roster,proxy=raw(run);f=pd.read_parquet(out/'held.parquet').sort_values(KEY,ignore_index=True);feat=pd.read_parquet(run/'features.parquet').sort_values(TRACK,ignore_index=True);check(roster[TRACK].equals(feat[TRACK]) and np.array_equal(roster.eligible,feat.eligible) and np.array_equal(roster.player_role,feat.role),'Slot/role mismatch')
    check(len(f)==498849 and f.game_id.nunique()==240 and len(feat)==40981 and len(roster[PLAY].drop_duplicates())==12544 and f[KEY].equals(yframe[KEY]),'Wrong raw evaluation roster');expanded=f[TRACK].merge(roster,on=TRACK,validate='many_to_one');check(np.array_equal(f.eligible,expanded.eligible),'Frame eligibility differs')
    truth=yframe[['x','y']].to_numpy();pts={a:f[[a+'_x',a+'_y']].to_numpy() for a in ('teacher','geometry','random','basketball')};err={a:np.square(v-truth).sum(1) for a,v in pts.items()};check(all(np.array_equal(v[~f.eligible],pts['teacher'][~f.eligible]) for v in pts.values()),'Non-eligible row was modified')
    # Solve each readout with weighted samples and an independent SVD solver. Use
    # physical frames as samples, so a long track contributes more than once.
    h=feat.h.to_numpy();tr=np.repeat(np.arange(len(h)),h);ends=h.cumsum()-1;t=f.frame_id.to_numpy()/10;phi=t*t/(1+t);sign=feat.sign.to_numpy();raw_delta=(truth-pts['teacher'])*sign[tr,None];targets=raw_delta/phi[:,None];eligible=roster.eligible.to_numpy();defense=roster.player_role.eq('Defensive Coverage').to_numpy();games=feat.game_id.to_numpy();end=(pts['teacher'][ends]-feat[['rx','ry']].to_numpy())*sign[:,None];base=np.column_stack((feat[['g'+str(i) for i in range(9)]],end));xs={'geometry':base,**{k:np.column_stack((base,feat[[k+str(i) for i in range(16)]])) for k in ('random','basketball')}}
    halves=read(ROOT/'research/in_game_motion/fixed_final/result.json')['folds'];parents=read(ROOT/'research/crossfit_champion/game_folds.json')['folds'];seen=np.zeros(len(feat),int);max_pred=0.;fits=0
    for case in halves:
        p=next(p for p in parents if p['fold']==case['teacher_fold']);test=set(case['score']);train=set(case['fit']);check(train.isdisjoint(test) and set(p['training_games']).isdisjoint(train|test) and train|test==set(p['held_out_games']),'Training-game overlap');seen[np.isin(games,list(test))]+=1
        for role in (False,True):
            a=eligible&(defense==role)&np.isin(games,list(train));b=eligible&(defense==role)&np.isin(games,list(test));ai=a[tr];bi=b[tr];weights=phi[ai]**2
            for name,x in xs.items():
                z=(x-x[a].mean(0))/x[a].std(0).clip(.001); fitx=z[tr[ai]];trace=weights.sum()+np.einsum('r,rk,rk->',weights,fitx,fitx);lam=.1*trace/(1+fitx.shape[1]);model=Ridge(alpha=lam,solver='svd');model.fit(fitx,targets[ai],sample_weight=weights);pred=pts['teacher'][bi]+model.predict(z[tr[bi]])*phi[bi,None]*sign[tr[bi],None];max_pred=max(max_pred,float(abs(pred-pts[name][bi]).max()));fits+=1
    check((seen==1).all() and fits==36 and max_pred<1e-9,'Ridge reconstruction failed');worst=0.;intervals=0
    for name,mask in dict(all=np.ones(len(f),bool),eligible=f.eligible.to_numpy(),receivers=~defense[tr],defenders=defense[tr],late_defenders=defense[tr]&(t>1)).items():
        tab=pd.DataFrame(dict(game=f.game_id[mask],rows=1,**{k:e[mask] for k,e in err.items()})).groupby('game').sum();s=r['scores'][name];draws=np.random.default_rng(0).choice(len(tab),size=(2000,len(tab)));den=2*tab.rows.to_numpy()[draws].sum(1);boot={k:np.sqrt(tab[k].to_numpy()[draws].sum(1)/den) for k in err};check(int(tab.rows.sum())==s['rows'],'Bad frame count')
        for k in err:worst=max(worst,abs(np.sqrt(tab[k].sum()/(2*tab.rows.sum()))-s['rmse'][k]))
        for k,e in s['gains'].items():lo,hi=np.percentile(boot[k]-boot['basketball'],[2.5,97.5]);check((tab[k]>tab.basketball).sum()==e['games_won'],'Game wins mismatch');worst=max(worst,abs(lo-e['ci95_low_yards']),abs(hi-e['ci95_high_yards']));intervals+=1
    check(worst<1e-12 and intervals==15,'Scoring discrepancy');return dict(keys=len(f),games=240,tracks=len(feat),eligible_tracks=int(eligible.sum()),eligible_frames=int(f.eligible.sum()),eligible_plays_with_passer_player_also_ball_proxy=proxy,independent_ridge_fits=fits,maximum_coordinate_disagreement_yards=max_pred,paired_intervals=intervals,max_score_disagreement_yards=float(worst),result=sha(out/'result.json'))

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('run',type=Path);print(json.dumps(verify(ap.parse_args().run),indent=2))
