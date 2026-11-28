"""Independent weekly raw-data verification of eligibility, coverage, scores and paired intervals."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]; KEY=['game_id','play_id','nfl_id','frame_id']; TRACK=KEY[:3]; PLAY=KEY[:2]


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def verify(run):
    out=run/'fixed_final';report=json.loads((out/'result.json').read_bytes()); manifest={v['path']:v['sha256'] for v in json.loads((ROOT/'data/source_manifest.json').read_bytes())['verified_files']};rows=[]
    folds=json.loads((ROOT/'research/crossfit_champion/game_folds.json').read_bytes())['folds'];held={g:rec['fold'] for rec in folds for g in rec['held_out_games']};assert len(held)==240
    roster=pd.DataFrame(json.loads((ROOT/'data/cache/leading_reference/split.json').read_bytes())['training']).astype({'game_id':'int64','play_id':'int64'})
    for w in range(1,17):
        def source(kind, cols):
            rel=f'data/raw/train/{kind}_2023_w{w:02}.csv';assert sha(ROOT/rel)==manifest[rel];return pd.read_csv(ROOT/rel,usecols=cols,float_precision='round_trip')
        xy=source('output',KEY+['x','y']).merge(roster.loc[roster.week==w,PLAY],on=PLAY,validate='many_to_one');obs=source('input',KEY+['x','y','player_role','num_frames_output','ball_land_x','ball_land_y','player_to_predict']);last=obs.sort_values('frame_id').drop_duplicates(TRACK,keep='last');qb=last[last.player_role=='Passer'].copy();qb=qb.merge(roster.loc[roster.week==w,PLAY],on=PLAY,validate='one_to_one');h=qb.num_frames_output.to_numpy();h2=h+np.maximum(1,np.floor(.25*h+.5)).astype(int);q=qb[['x','y']].to_numpy();land=qb[['ball_land_x','ball_land_y']].to_numpy();extension=(land-q)/h[:,None];end=land+(h2-h)[:,None]*extension; qb['eligible_flight']=(h2<=48)&(end>=0).all(1)&(end<=np.array([120.,53.3])).all(1)
        meta=last[last.player_to_predict].merge(qb[PLAY+['eligible_flight']],on=PLAY,validate='many_to_one');meta['defender']=meta.player_role.eq('Defensive Coverage');meta['eligible']=meta.defender & meta.eligible_flight
        xy=xy.merge(meta[TRACK+['num_frames_output','defender','eligible']],on=TRACK,validate='many_to_one').set_index(KEY,verify_integrity=True).sort_index();ds=run/f'week_{w:02}';assert sha(ds/'points.parquet')==report['seals'][w-1]['points'];f=pd.read_parquet(ds/'points.parquet').set_index(KEY,verify_integrity=True).sort_index();assert xy.index.equals(f.index) and np.array_equal(f.horizon,xy.num_frames_output) and np.array_equal(f[['defender','eligible']],xy[['defender','eligible']]) and (f.fold.to_numpy()==pd.Series(f.index.get_level_values('game_id')).map(held).to_numpy()).all();rows.append(f.join(xy[['x','y']]))
    f=pd.concat(rows).sort_index();assert len(f)==498849 and f.index.is_unique and f.index.droplevel(['nfl_id','frame_id']).nunique()==12544 and int(f.eligible.sum())==report['eligible_rows']; y=f[['x','y']].to_numpy();ids=f.index.get_level_values('game_id').to_numpy();clock=f.index.get_level_values('frame_id').to_numpy();native=f[['native_x','native_y']].to_numpy();points={'native':native}
    for n in ('flight','deadline'):
        p=f[[n+'_x',n+'_y']].to_numpy();points[n]=p;points['half_'+n]=native+(p-native)/2;assert np.array_equal(native[~f.eligible],p[~f.eligible]);
    errors=pd.DataFrame({n:((v-y)**2).sum(1) for n,v in points.items()}); gamefile=out/'games.csv';assert sha(gamefile)==report['game_totals'];stored=pd.read_csv(gamefile,float_precision='round_trip');deltas=[];nc=0
    for scope,mask in dict(all=np.ones(len(f),bool),eligible_defenders=f.eligible,late_defenders=f.defender & (clock>10),terminal_defenders=f.defender & (clock==f.horizon),**{f'fold_{n}':f.fold.eq(n) for n in (1,2,3)}).items():
        sel=np.asarray(mask);g=errors.loc[sel].assign(rows=1).groupby(ids[sel]).sum();old=stored[stored.scope==scope].set_index('game_id').loc[g.index,g.columns];np.testing.assert_allclose(g,old,rtol=1e-11,atol=1e-9);r=report['scores'][scope];assert r['rows']==sel.sum(); pooled=np.sqrt(g[list(points)].sum()/(2*g.rows.sum()));deltas.extend(abs(pooled[n]-r['rmse'][n]) for n in points);draws=np.random.default_rng(0).choice(len(g),(2000,len(g)),replace=True);den=2*g.rows.to_numpy()[draws].sum(1)
        for n,pair in r['gain_over'].items():
            dist=lambda a:np.sqrt(g[a].to_numpy()[draws].sum(1)/den);ci=np.percentile(dist(n)-dist('half_flight'),[2.5,97.5]);deltas.extend(abs(ci-[pair['ci95_low_yards'],pair['ci95_high_yards']]));assert (g.half_flight<g[n]).sum()==pair['wins'];nc+=1
    assert max(deltas)<1e-11; print(json.dumps(dict(result_sha256=sha(out/'result.json'),raw_keys=len(f),games=len(held),eligible_rows=int(f.eligible.sum()),paired_intervals=nc,max_score_difference_yards=float(max(deltas))),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);verify(p.parse_args().run)
