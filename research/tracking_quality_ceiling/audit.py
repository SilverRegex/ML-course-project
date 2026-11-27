"""Enumerate tracking diagnostics on retained training games only, preserving all scored rows."""
import hashlib
import io
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import time

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT/'runtime/tracking_quality_ceiling'
KEY = ['game_id','play_id','nfl_id']
FRAME = KEY+['frame_id']
PROTOCOL = '4c79b2163187ef29b95c842307bef528f3118cc43f0958c1ea065b7de4eb3764'
PROPOSAL = '684ed0522b8ab53b1ecf12d08bdefa9c26fda470aaf145cb2f75cb54d9914640'
SPLIT = 'c0c979e0572556c80ade0f72bff93551b122d3b1900e326a132ab0989d6ea48a'
MANIFEST = 'cd12c663f1a9205544bf151e216eb9c0fd4829ac033c6c1fcf2d9ddb7e4c1d45'


def checked(p,expected):
    b=p.read_bytes()
    if hashlib.sha256(b).hexdigest()!=expected: raise ValueError(f'Hash mismatch: {p}')
    return b


def norm(x):return np.linalg.norm(x,axis=-1)


def angle(a,b):
    denom=norm(a)*norm(b)
    return np.degrees(np.arccos(np.clip(np.divide((a*b).sum(-1),denom,out=np.full(len(a),np.nan),where=denom>0),-1,1)))


def longest_runs(flags):
    idx=np.arange(len(flags));return idx-np.maximum.accumulate(np.where(~flags,idx,-1))


def steps(xy,track,t):
    n=len(xy); idx=np.arange(n); same=(track==np.roll(track,1))&(t==np.roll(t,1)+1);same[0]=False
    delta=xy-np.roll(xy,1,axis=0);delta[~same]=np.nan
    speed=norm(delta);last=np.roll(delta,1,axis=0);last[~same]=np.nan
    previous=norm(last);change=norm(delta-last);turn=angle(delta,last)
    jump=speed>1.5; reversal=(speed>=.75)&(previous>=.75)&(norm(delta+last)<=.35)
    flat=longest_runs(same&(speed==0));prior=np.roll(flat,1); prior[~same]=0
    before=idx-prior-1;clamp=before.clip(0,n-1)
    restart=(prior>=4)&(before>=0)&(track[clamp]==track)&(speed[clamp]>=.4)&(speed>=1.)
    repeated=longest_runs((change<1e-7)&(speed>=.1)&same)
    smooth=(speed<=1.3)&(change<=.15)&(~((speed>=.2)&(previous>=.2))|(turn<=30))
    return dict(delta=delta,speed=speed,change=change,turn=turn,jump=jump,reversal=reversal,restart=restart,
                flat=flat,repeated=repeated,smooth=smooth,hard=jump|reversal|restart)


def quant(x):
    a=np.asarray(x,dtype=float);a=a[np.isfinite(a)]
    return dict(zip(['min','p50','p90','p95','p99','p999','max'],np.quantile(a,[0,.5,.9,.95,.99,.999,1]).tolist())) if len(a) else {}


def weekly(w,roster,hashes):
    start=time.monotonic()
    def load(kind,cols):
        name=f'data/raw/train/{kind}_2023_w{w:02d}.csv'
        table=pd.read_csv(io.BytesIO(checked(ROOT/name,hashes[name])),usecols=FRAME+['x','y']+cols,float_precision='round_trip').merge(roster,on=KEY[:2],validate='many_to_one').sort_values(FRAME,ignore_index=True)
        if table.duplicated(FRAME).any() or not np.isfinite(table[['x','y']]).all().all(): raise ValueError(f'Duplicate keys or missing XY: {name}')
        return table
    a=load('input',['s','dir','o','player_role','player_to_predict','play_direction','num_frames_output']);b=load('output',[])
    at=a.groupby(KEY,sort=False);ap=a.groupby(KEY[:2],sort=False)
    first=ap.frame_id.transform('min');end=ap.frame_id.transform('max');a['t']=a.frame_id-end
    if not (at.frame_id.transform('size')==end-first+1).all():raise ValueError('Noncontiguous common observation clock')
    for col in ['player_role','player_to_predict','play_direction','num_frames_output']:
        if not at[col].nunique(dropna=False).eq(1).all():raise ValueError('Nonconstant request/metadata')
    if not np.isfinite(a[['dir','s']]).all().all() or a.s.lt(0).any() or not a.play_direction.isin(['left','right']).all():raise ValueError('Invalid observed velocity or direction')
    a['full_history']=end-first+1
    # Retain all observed slots (including context) within the champion input window.
    a=a[a.t.ge(-19)].reset_index(drop=True); xy=a[['x','y']].to_numpy();t=a.t.to_numpy(); g=a.groupby(KEY,sort=False).ngroup().to_numpy()
    s=steps(xy,g,t);spd=10*s['speed'];heading=np.deg2rad(a.dir.to_numpy());tracked=a.s.to_numpy()[:,None]*np.column_stack((np.sin(heading),np.cos(heading)))
    se=abs(spd-a.s.to_numpy());he=angle(s['delta'],tracked);moving=(spd>=2)&(a.s>=2).to_numpy();he[~moving]=np.nan
    a['hard_history']=s['hard'];a['jump_history']=s['jump'];a['turnback_history']=s['reversal'];a['restart_history']=s['restart'];a['loose_history']=s['speed']>1.2
    a['late_speed_disagreement']=(t>=-2)&(se>3);a['late_heading_disagreement']=(t>=-2)&(he>60)
    a['history_flat_run']=s['flat'];a['history_equal_step_run']=s['repeated'];a['step_speed']=spd;a['measured_heading_err']=he;a['measured_speed_err']=se
    # Raw midpoint direction and wrong-units/orientation sanity comparisons at moving speed.
    wrong=a.s.to_numpy()[:,None]*np.column_stack((np.cos(heading),np.sin(heading))); orient=np.deg2rad(a.o.to_numpy());face=np.column_stack((np.sin(orient),np.cos(orient)))
    motion=pd.DataFrame({'speed_err':se,'heading_err':he,'vector_err':norm(10*s['delta']-tracked),'step_speed':spd,
                         'alt_mathangle_err':np.where(moving,angle(s['delta'],wrong),np.nan),
                         'body_facing_err':np.where(moving,angle(s['delta'],face),np.nan)}).astype('float32')
    motion.to_parquet(OUT/f'motion_{w}.parquet',index=False,compression='zstd')
    a0=a[a.t.eq(0)].copy(); ag=a.groupby(KEY,sort=False)
    hist=a0.merge(ag[['hard_history','jump_history','turnback_history','restart_history','loose_history','late_speed_disagreement','late_heading_disagreement','history_flat_run','history_equal_step_run']].max().reset_index(),on=KEY,suffixes=('_row',''),validate='one_to_one')
    play=hist.groupby(KEY[:2],sort=False);hist['scene_hist_hard']=play.hard_history.transform('any');hist['n_scene_hist_hard']=play.hard_history.transform('sum');pidx=play.ngroup().to_numpy();slot=play.cumcount().to_numpy();positions=np.full((pidx.max()+1,slot.max()+1,2),np.nan);positions[pidx,slot]=hist[['x','y']]
    diff=norm(positions[pidx]-hist[['x','y']].to_numpy()[:,None]);diff[np.arange(len(slot)),slot]=np.nan;hist['nearest_release']=np.nanmin(diff,axis=1)
    for lag in (-1,-3):
        prior=a.loc[a.t.eq(lag),KEY+['x','y']].rename(columns={axis:f'{axis}_{-lag}' for axis in 'xy'});hist=hist.merge(prior,on=KEY,how='left',validate='one_to_one')
    req=hist[hist.player_to_predict].copy(); bt=b.groupby(KEY,sort=False).frame_id.agg(['min','max','size']).reset_index(); chk=req.merge(bt,on=KEY,how='outer',indicator=True,validate='one_to_one')
    if not (chk._merge.eq('both')&chk['min'].eq(1)&chk['size'].eq(chk['max'])&chk['size'].eq(chk.num_frames_output)).all():raise ValueError('Target clock, horizon, or players mismatch')
    if len(req[KEY[:2]].drop_duplicates())!=len(roster):raise ValueError('Training play coverage mismatch')
    history=a[a.player_to_predict][KEY+['t','x','y']];full=pd.concat([history,b.rename(columns={'frame_id':'t'})],ignore_index=True).sort_values(KEY+['t'],ignore_index=True)
    st=steps(full[['x','y']].to_numpy(),full.groupby(KEY,sort=False).ngroup().to_numpy(),full.t.to_numpy()); future=full.t.gt(0)
    for k in ['hard','jump','reversal','restart','flat','repeated','speed','smooth','change','turn']:b[k]=st[k][future]
    firstb=b[b.frame_id.eq(1)][KEY+['x','y']].rename(columns={'x':'next_x','y':'next_y'});obs=req.merge(firstb,on=KEY,validate='one_to_one'); pos=obs[['x','y']].to_numpy();chord=(pos-obs[['x_3','y_3']].to_numpy())/.3;single=(pos-obs[['x_1','y_1']].to_numpy())*10;cs=norm(chord);eligible=(cs>=4)&(norm(chord-single)<=1)
    eff=((obs[['next_x','next_y']].to_numpy()-pos)*chord).sum(1)/np.where(cs>0,cs**2,np.nan)
    obs['clock_eligible']=eligible;obs['effective_dt']=np.where(eligible,eff,np.nan);obs['short_dt']=eligible&(eff<.04);obs['long_dt']=eligible&(eff>.16)
    gp=obs.groupby(KEY[:2]);nfast=gp.clock_eligible.transform('sum');obs['scene_clock']=(nfast>=3)&((gp.short_dt.transform('sum')>=.8*nfast)|(gp.long_dt.transform('sum')>=.8*nfast));obs['scene_clock_testable']=nfast>=3
    cols=['player_role','play_direction','num_frames_output','full_history','s','nearest_release','scene_hist_hard','n_scene_hist_hard','hard_history','loose_history','late_speed_disagreement','late_heading_disagreement','history_flat_run','history_equal_step_run','clock_eligible','effective_dt','scene_clock','scene_clock_testable','x','y']
    b=b.merge(obs[KEY+cols].rename(columns={'x':'release_x','y':'release_y'}),on=KEY,validate='many_to_one');b['week']=w
    # Write each week and discard in-memory input tracking before pooled scoring.
    b.to_parquet(OUT/f'rows_{w}.parquet',index=False,compression='zstd');
    return dict(week=w,input_window_rows=len(a),future_rows=len(b),input_tracks=len(hist),input_hard=int(hist.hard_history.sum()),history_flags={k:int(hist[k].sum()) for k in ('jump_history','turnback_history','restart_history')},play_count=len(roster),wall_seconds=time.monotonic()-start)


def extract():
    from concurrent.futures import ProcessPoolExecutor,as_completed
    assert hashlib.sha256((HERE/'protocol.md').read_bytes()).hexdigest()==PROTOCOL
    src=ROOT/'data/cache/leading_reference'
    roster=pd.DataFrame(json.loads(checked(src/'split.json',SPLIT))['training']).astype({'game_id':'int64','play_id':'int64'}); entries=json.loads(checked(src/'manifest.json',MANIFEST))['dataset_files']; hashes={e['path']:e['sha256'] for e in entries}
    if set(roster.week)!=set(range(1,17)) or len(roster)!=12544 or roster.game_id.nunique()!=240 or roster.duplicated(KEY[:2]).any():raise ValueError('Training roster changed')
    receipts=[];start=time.monotonic()
    with ProcessPoolExecutor(4) as p:
        tasks=[p.submit(weekly,int(w),r[KEY[:2]],hashes) for w,r in roster.groupby('week')]
        for task in as_completed(tasks):
            row=task.result();receipts.append(row);print(f"{len(receipts)}/16 weeks checked: week {row['week']}, {row['future_rows']} rows, {time.monotonic()-start:.1f}s elapsed",flush=True)
    output=dict(weeks=sorted(receipts,key=lambda r:r['week']),seconds=time.monotonic()-start,split_sha256=SPLIT,manifest_sha256=MANIFEST,proposal_sha256=PROPOSAL,protocol_sha256=PROTOCOL)
    (OUT/'extraction.json').write_text(json.dumps(output,indent=2)+'\n')

if __name__=='__main__':extract()
