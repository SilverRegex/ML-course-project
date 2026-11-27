"""Re-score every saved arm on the original retained games without using the fitting code."""
import argparse
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
KEY=['game_id','play_id','nfl_id','frame_id']

def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def require(ok,why):
    if not ok:raise ValueError(why)

def verify(directory):
    rp=directory/'result.json';r=json.loads(rp.read_bytes());fp=directory/'held_predictions.parquet';require(digest(fp)==r['points'],'Wrong prediction file');f=pd.read_parquet(fp)
    manifest=json.loads((ROOT/'data/cache/leading_reference/manifest.json').read_bytes());digests={x['path']:x['sha256'] for x in manifest['dataset_files']};ys=[];roles=[]
    for week in range(1,17):
        for kind in ('input','output'):
            name=f'data/raw/train/{kind}_2023_w{week:02d}.csv';p=ROOT/name;require(digest(p)==digests[name],'Changed raw week')
            if kind=='output':ys.append(pd.read_csv(p,usecols=KEY+['x','y']))
            else:
                ob=pd.read_csv(p,usecols=KEY[:3]+['player_role','player_to_predict']);roles.append(ob.loc[ob.player_to_predict,KEY[:3]+['player_role']].drop_duplicates())
    retained=pd.DataFrame(json.loads((ROOT/'data/cache/leading_reference/split.json').read_bytes())['training'])[KEY[:2]].astype('int64');y=pd.concat(ys).merge(retained,on=KEY[:2],validate='many_to_one').sort_values(KEY,ignore_index=True)
    require(f[KEY].equals(y[KEY]) and not f.duplicated(KEY).any() and len(f)==498849,'Retained player-frame roster mismatch');role=pd.concat(roles).set_index(KEY[:3],verify_integrity=True).loc[pd.MultiIndex.from_frame(f[KEY[:3]]),'player_role'].to_numpy();require(np.array_equal(role=='Defensive Coverage',f.defender),'Incorrect late-defender mask')
    splits=json.loads((ROOT/'research/in_game_motion/fixed_final/result.json').read_bytes())['folds'];teacher=json.loads((ROOT/'research/crossfit_champion/game_folds.json').read_bytes())['folds']
    for j,part in enumerate(splits,1):
        te=set(part['score']); tr=set(part['fit']); root=teacher[part['teacher_fold']-1];require(set(f.loc[f.half==j,'game_id'])==te and te.isdisjoint(tr) and len(te)==len(tr)==40 and te|tr==set(root['held_out_games']) and not(te|tr)&set(root['training_games']),'Correction or teacher leakage')
    err={a:np.square(f[[a+'_x',a+'_y']].to_numpy()-y[['x','y']].to_numpy()).sum(axis=1) for a in ('geometry','prior','known','release','teacher')};worst=0.;checked=0
    for k,mask in dict(all=np.ones(len(f),bool),late_defenders=(f.frame_id>10)&(role=='Defensive Coverage'),**{'half_'+str(n):f.half==n for n in range(1,7)}).items():
        ss=pd.DataFrame(dict(game=f.game_id[mask],n=1,**{a:v[mask] for a,v in err.items()})).groupby('game').sum();expect=r['scores'][k];require(ss.n.sum()==expect['rows'],'Wrong scope');sample=np.random.default_rng(0).integers(len(ss),size=(2000,len(ss)));counts=np.stack([np.bincount(d,minlength=len(ss)) for d in sample]);den=2*(counts@ss.n.to_numpy());rs={a:np.sqrt(ss[a].sum()/(2*ss.n.sum())) for a in err};boot={a:np.sqrt((counts@ss[a].to_numpy())/den) for a in err}
        for a in err:worst=max(worst,abs(rs[a]-expect['rmse'][a]))
        for pair,record in expect['pairs'].items():
            a,b=pair.split('_vs_');lo,hi=np.percentile(boot[b]-boot[a],[2.5,97.5]);require(int((ss[a]<ss[b]).sum())==record['wins'],'Game wins disagree');worst=max(worst,abs(rs[b]-rs[a]-record['improvement_yards']),abs(lo-record['ci95_low_yards']),abs(hi-record['ci95_high_yards']));checked+=1
    require(checked==40 and worst<1e-12,'Disagreement on paired comparison');return dict(player_frames=len(f),games=int(f.game_id.nunique()),splits=len(splits),comparisons=checked,max_statistic_difference=float(worst),score_sha256=digest(rp),forecasts_sha256=digest(fp))

if __name__=='__main__':
    c=argparse.ArgumentParser(description=__doc__);c.add_argument('run',type=Path);print(json.dumps(verify(c.parse_args().run),indent=2))
