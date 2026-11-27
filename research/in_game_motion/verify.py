"""Independently reconstruct point losses from the 16 original CSVs and sealed coordinates."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

KEY=['game_id','play_id','nfl_id','frame_id'];ROOT=Path(__file__).resolve().parents[2]

def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def verify(p):
    r=json.loads((p/'result.json').read_bytes());q=p/'held_predictions.parquet';assert digest(q)==r['predictions_sha256']; f=pd.read_parquet(q);metadata=json.loads((ROOT/'data/cache/leading_reference/manifest.json').read_bytes());raw_hash={x['path']:x['sha256'] for x in metadata['dataset_files']};rows=[];roles=[]
    for w in range(1,17):
        for kind in ('input','output'):
            n=f'data/raw/train/{kind}_2023_w{w:02d}.csv';src=ROOT/n;assert digest(src)==raw_hash[n]
            if kind=='output':rows.append(pd.read_csv(src,usecols=KEY+['x','y']))
            else:
                inp=pd.read_csv(src,usecols=KEY[:3]+['player_role','player_to_predict']);roles.append(inp.loc[inp.player_to_predict,KEY[:3]+['player_role']].drop_duplicates())
    assert not f.duplicated(KEY).any() and len(f)==498849 and f.game_id.nunique()==240
    bg=pd.concat(rows).set_index(KEY,verify_integrity=True);y=bg.loc[pd.MultiIndex.from_frame(f[KEY])].to_numpy();role=pd.concat(roles).set_index(KEY[:3],verify_integrity=True).loc[pd.MultiIndex.from_frame(f[KEY[:3]]),'player_role'].to_numpy();err={a:np.square(f[[a+'_x',a+'_y']].to_numpy()-y).sum(1) for a in ('pooled','personal','teacher')};worst=0;count=0
    for k,m in {'all':np.ones(len(y),bool),'with_history':f.prior_plays>0,'late_defender':(f.frame_id>10)&(role=='Defensive Coverage'),**{'half_'+str(j):f.half==j for j in range(1,7)}}.items():
        tab=pd.DataFrame(dict(game=f.game_id[m],n=1,**{a:v[m] for a,v in err.items()})).groupby('game').sum();row=r['scores'][k];assert int(tab.n.sum())==row['rows'];draws=np.random.default_rng(0).integers(len(tab),size=(2000,len(tab)));mult=np.stack([np.bincount(t,minlength=len(tab)) for t in draws]);den=2*(mult@tab.n.to_numpy());pool={a:float(np.sqrt(tab[a].sum()/(2*tab.n.sum()))) for a in err};bs={a:np.sqrt(mult@tab[a].to_numpy()/den) for a in err}
        for a in err:worst=max(worst,abs(row['rmse'][a]-pool[a]))
        for a in ('pooled','teacher'):
            b=row['paired'][a];lo,hi=np.quantile(bs[a]-bs['personal'],[.025,.975]);assert int((tab[a]>tab.personal).sum())==b['games_won'];worst=max(worst,abs(lo-b['ci95_low_yards']),abs(hi-b['ci95_high_yards']),abs(pool[a]-pool['personal']-b['improvement_yards']));count+=1
    assert worst<1e-12 and count==18
    return dict(raw_rows=len(y),raw_games=f.game_id.nunique(),paired_intervals=count,max_abs_statistic_difference_yards=float(worst),sealed_table_sha256=digest(q),result_sha256=digest(p/'result.json'))

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('run',type=Path);a=ap.parse_args();print(json.dumps(verify(a.run),indent=2))
