"""Independently check every scored key and fold, and reconstruct real encounter corrections."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
KEY = ['game_id','play_id','nfl_id','frame_id']


def digest(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def require(condition, message):
    if not condition:raise ValueError(message)


def direct(path, peers, velocities, sides):
    """Scalar peer and time loops, independent of the batched training/evaluation kernel."""
    h=len(path)-1;out=np.zeros((h,2,8));mass=np.zeros(2)
    for start,speed,team in zip(peers,velocities,sides,strict=True):
        best=None
        for k,(a,b) in enumerate(zip(path[:-1],path[1:],strict=True)):
            u=a-(start+k*.1*speed);v=b-a-.1*speed;norm=v@v
            frac=max(0.,min(1.,float(-(u@v)/norm))) if norm else 0.
            gap=u+frac*v;sq=float(gap@gap)
            if best is None or sq<best[0]-1e-12:best=(sq,.1*(k+frac),gap,b-a)
        sq,at,gap,chord=best;length=np.linalg.norm(chord)
        if at<=0 or sq>=4.5**2 or length<.05:continue
        j=int(team);w=np.exp(-sq/4.5);mass[j]+=w;head=chord/length;normal=np.array([-head[1],head[0]]);lateral=normal*np.tanh(gap@normal)
        for k in range(h):
            u=max(0.,(k+1)*.1-max(0.,at-.3));s=1-np.exp(-4*u);basis=np.array([u-.25*s,.25*s*s])
            out[k,:,4*j:4*j+2]+=w*np.outer(-head,basis);out[k,:,4*j+2:4*j+4]+=w*np.outer(lateral,basis)
    for j,m in enumerate(mass):out[:,:,j*4:j*4+4]/=max(1.,m)
    return out


def verify(run):
    record=json.loads((run/'result.json').read_bytes());require(digest(run/'forecasts.parquet')==record['forecast_sha256'] and digest(run/'games.csv')==record['game_sha256'],'Changed saved artifacts')
    meta=json.loads((ROOT/'data/source_manifest.json').read_bytes());raw={v['path']:v['sha256'] for v in meta['verified_files']};frame=pd.read_parquet(run/'forecasts.parquet').set_index(KEY,verify_integrity=True).sort_index()
    roster=pd.DataFrame(json.loads((ROOT/'data/cache/leading_reference/split.json').read_bytes())['training']).astype({'game_id':'int64','play_id':'int64'})
    original=json.loads((ROOT/'research/crossfit_champion/game_folds.json').read_bytes());teacher_games={r['fold']:set(r['held_out_games']) for r in original['folds']};gfit={};parts=record['splits']
    for r in parts:
        fit=set(r['fit_games']);held=set(r['held_games']);require(len(fit)==60 and len(held)==20 and not fit&held and fit|held==teacher_games[r['teacher']],'Contaminated correction fit')
        for g in held:require(g not in gfit,'Duplicate held game');gfit[g]=r
    require(len(gfit)==240 and len(parts)==12,'Incomplete partitions');raw_truth=[]; max_geometry=0.; checked=0;active_tracks=0;counts=np.zeros(2,dtype=int); rng=np.random.default_rng(2456)
    # Eight randomly chosen eligible tracks each week plus four unrestricted defenders per week.
    for w in range(1,17):
        def csv(kind,cols):
            p=ROOT/f'data/raw/train/{kind}_2023_w{w:02}.csv';rel=str(p.relative_to(ROOT));require(raw[rel]==record['raw'][rel]==digest(p),'Weekly file identity mismatch');return pd.read_csv(p,usecols=cols,float_precision='round_trip')
        obs=csv('input',KEY+['x','y','player_role','player_to_predict']);labels=csv('output',KEY+['x','y']);f=frame[frame.week.eq(w)];plays=roster.loc[roster.week.eq(w),KEY[:2]];truth=labels.merge(plays,on=KEY[:2],validate='many_to_one').set_index(KEY,verify_integrity=True).sort_index();require(truth.index.equals(f.index),'Weekly key mismatch');roles=obs.loc[obs.player_to_predict,KEY[:3]+['player_role']].drop_duplicates().set_index(KEY[:3],verify_integrity=True);role=roles.loc[f.index.droplevel('frame_id'),'player_role'].to_numpy();require(np.array_equal(f.defender,role=='Defensive Coverage') and np.isin(role,['Defensive Coverage','Targeted Receiver']).all(),'Role mismatch');raw_truth.append(truth)
        tracks=f[f.defender].groupby(level=KEY[:3]).moving_support.any();eligible=tracks[tracks].index.to_list();alltracks=tracks.index.to_list();sample=set(eligible[i] for i in rng.choice(len(eligible),min(8,len(eligible)),replace=False));sample.update(alltracks[i] for i in rng.choice(len(alltracks),4,replace=False));groups=obs.groupby(KEY[:2]).indices
        for g,p,focal in sorted(sample):
            hist=obs.iloc[groups[(g,p)]].sort_values(['nfl_id','frame_id']);peers=[];vel=[];same=[]
            for nfl,track in hist.groupby('nfl_id'):
                pos=track[['x','y']].to_numpy();role=track.player_role.iat[-1];end=pos[-1];l=min(3,len(pos)-1)
                if nfl==focal:origin=end
                elif role in ('Defensive Coverage','Other Route Runner'):peers.append(end);vel.append((end-pos[-1-l])/(l*.1));same.append(role=='Defensive Coverage')
            rows=f.loc[(g,p,focal)];base=rows[['teacher_x','teacher_y']].to_numpy();path=np.vstack((origin,base));supported=False
            for j,arm in enumerate(('static','moving')):
                b=direct(path,peers,np.zeros_like(vel) if j==0 else vel,same);params=gfit[g]['parameters'][arm]['raw_coefficients'];delta=float(np.abs(rows[[arm+'_x',arm+'_y']].to_numpy()-(base+b@params)).max());max_geometry=max(max_geometry,delta);counts[j]+=len(rows)
                if j==1:require(np.array_equal(np.any(b!=0,axis=(1,2)),rows.moving_support),'Wrong moving support');supported=np.any(b!=0)
            checked+=1;active_tracks+=int(supported)
    require(max_geometry<1e-9,'Independent encounter geometry disagrees');truth=pd.concat(raw_truth).sort_index();require(frame.index.equals(truth.index) and len(frame)==498849 and len(frame.index.droplevel(KEY[2:]).unique())==12544,'Invalid full cohort');y=truth.to_numpy();ids=frame.index.get_level_values('game_id').to_numpy();t=frame.index.get_level_values('frame_id').to_numpy(); require(np.array_equal(frame.fold,np.array([gfit[g]['teacher'] for g in ids])),'Wrong teacher fold');base=frame[['teacher_x','teacher_y']].to_numpy();err={};
    for arm in ('teacher','static','moving'):
        z=frame[[arm+'_x',arm+'_y']].to_numpy();require(np.array_equal(z[~frame.defender],base[~frame.defender]),'Receiver changed');err[arm]=((z-y)**2).sum(1)
    gs=pd.read_csv(run/'games.csv',float_precision='round_trip');scores=[];intervals=0
    for name,m in dict(all=np.ones(len(ids),bool),late_defenders=frame.defender & (t>10),receivers=~frame.defender,moving_support=frame.moving_support,**{f'teacher_{i}':frame.fold==i for i in (1,2,3)}).items():
        use=np.asarray(m);group=pd.DataFrame(err).loc[use].assign(rows=1).groupby(ids[use]).sum();saved=gs[gs.scope==name].set_index('game_id').loc[group.index,group.columns];np.testing.assert_allclose(group,saved,rtol=1e-12,atol=1e-9);r=record['scores'][name];rmse=np.sqrt(group[list(err)].sum()/(2*group.rows.sum()));scores.extend(abs(rmse[a]-r['rmse'][a]) for a in err);draw=np.random.default_rng(0).choice(len(group),(2000,len(group)),replace=True);den=2*group.rows.to_numpy()[draw].sum(1);pool=lambda a:np.sqrt(group[a].to_numpy()[draw].sum(1)/den)
        for n,info in r['pairs'].items():
            ci=np.percentile(pool(n)-pool('moving'),[2.5,97.5]);scores.extend(abs(ci-[info['ci95_low_yards'],info['ci95_high_yards']]));require((group.moving<group[n]).sum()==info['wins'],'Game win count differs');intervals+=1
    require(max(scores)<1e-11,'Score or interval disagreement');return dict(result_sha256=digest(run/'result.json'),rows=len(y),games=len(gfit),paired_intervals=intervals,max_score_discrepancy_yards=float(max(scores)),geometry_tracks=checked,geometry_tracks_with_moving_support=active_tracks,geometry_rows_per_arm=counts.tolist(),max_geometry_discrepancy_yards=max_geometry)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);print(json.dumps(verify(p.parse_args().run),indent=2))
