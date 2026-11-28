"""Estimate and compare directional residual covariance without fitting or scoring on weeks 17–18."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from research.crossfit_champion import folds

KEY = folds.KEYS
PLAN = ROOT/'research/crossfit_champion/game_folds.json'
MERGE = ROOT/'research/crossfit_champion/production_merge.json'
TEACHER = ROOT/'runtime/crossfit_full_cpu/fb16361988e0af7ea97ee9762605780b62ce3df5/merged/teacher.parquet'


def check(ok, message):
    if not ok:
        raise ValueError(message)


def last_rows(item):
    week, digest = item
    check(1 <= week <= 16,'Unexpected week')
    data = (folds.RAW/f'input_2023_w{week:02}.csv').read_bytes()
    check(hashlib.sha256(data).hexdigest() == digest,'Input digest mismatch')
    f=pd.read_csv(io.BytesIO(data),usecols=KEY+['player_to_predict','player_role','s','dir','num_frames_output'])
    f=f.loc[f.player_to_predict].sort_values(KEY,ignore_index=True)
    check(not f.duplicated(KEY).any(),'Repeated history frame')
    r=f.drop_duplicates(KEY[:3],keep='last').drop(columns=['frame_id','player_to_predict'])
    check(np.isfinite(r[['s','dir']]).all().all() and (r.s>=0).all(),'Invalid speed or heading');return r


def run(dest):
    dest.mkdir(parents=True, exist_ok=False)
    check(folds.file_hash(PLAN)=='a93ea6e07364c84bf9467e1031dcbca3880ec9779c293275068c5e4968d603d2' and folds.file_hash(MERGE)=='a9f686406eafc74c283803480114ba61e6ed07cec9746d14690dcf6d5a98428d','Unrecognized teachers')
    rec=json.loads(MERGE.read_bytes()); check(folds.file_hash(TEACHER)==rec['teacher_sha256'],'Corrupt teacher predictions')
    mf,roster=folds.inputs(); sources={Path(r['path']).name:r['sha256'] for r in mf['dataset_files']}; plan=json.loads(PLAN.read_bytes())
    with ThreadPoolExecutor(max_workers=4) as pool:
        last=pd.concat(pool.map(last_rows,[(w,sources[f'input_2023_w{w:02}.csv']) for w in range(1,17)]))
    y=folds.raw_rows(roster,mf,folds.RAW,coordinates=True);f=pd.read_parquet(TEACHER).sort_values(KEY,ignore_index=True)
    check(f[KEY+['week']].equals(y[KEY+['week']]),'Target roster mismatch');f=f.merge(last,on=KEY[:3],how='left',validate='many_to_one');check(f[KEY].equals(y[KEY]) and len(f)==498849 and f.game_id.nunique()==240 and f.player_role.isin(['Defensive Coverage','Targeted Receiver']).all(),'Missing release covariates')
    h=f.groupby(KEY[:3],sort=False).frame_id.transform('max');check(h.eq(f.num_frames_output).all(),'Inconsistent horizon')
    e=(f[['pred_x','pred_y']].to_numpy()-y[['x','y']].to_numpy()); speed=f.s.to_numpy(); angle=np.deg2rad(f.dir.to_numpy());c=np.where(speed>=1,np.sin(angle),1);s=np.where(speed>=1,np.cos(angle),0)
    er=np.stack((e,np.column_stack((c*e[:,0]+s*e[:,1],-s*e[:,0]+c*e[:,1]))),axis=1)**2
    np.testing.assert_allclose(er.sum(axis=2)[:,0],er.sum(axis=2)[:,1],rtol=1e-13,atol=1e-14)
    gid=f.game_id.to_numpy();defense=f.player_role.eq('Defensive Coverage').to_numpy();frame=f.frame_id.to_numpy();grp=16*defense.astype(int)+4*np.digitize(frame,[6,11,21])+2*(h.to_numpy()>=15)+(speed>=1)
    nll=np.full((len(f),2),np.nan); seen=np.zeros(len(f),int);splits=[]
    for par in plan['folds']:
        n=par['fold']; games=np.sort(par['held_out_games']); check(len(games)==80 and not np.intersect1d(games,par['training_games']).size and np.array_equal(f.fold==n,np.isin(gid,games)),'Teacher leakage')
        for hold in np.random.default_rng(9130+n).permutation(games).reshape(4,20):
            train=np.setdiff1d(games,hold); fit=np.isin(gid,train); test=np.isin(gid,hold);seen[test]+=1
            global_var=er[fit].mean(axis=0);counts=np.bincount(grp[fit],minlength=32);v=np.zeros((32,2,2));np.add.at(v,grp[fit],er[fit]);v=(v+32*global_var)/(counts[:,None,None]+32); check((v>0).all(),'Singular conditional variance')
            vt=v[grp[test]];nll[test]=.5*(np.log(2*np.pi*vt)+er[test]/vt).mean(axis=2);splits.append(dict(parent=n,held_games=hold.tolist(),variances=v.tolist(),fit_counts=counts.tolist()))
    check((seen==1).all() and np.isfinite(nll).all(),'Incomplete held-game scores');scopes={};pieces=[]
    for scope,mask in dict(all=np.ones(len(f),bool),late_defenders=defense&(frame>10),**{f'teacher_{k}':f.fold.eq(k) for k in (1,2,3)}).items():
        g=pd.DataFrame(dict(game=gid[mask],rows=1,field=nll[mask,0],motion=nll[mask,1],sse=er[mask,0].sum(axis=1))).groupby('game',sort=True).sum();pieces.append(g.reset_index().assign(scope=scope));draw=np.random.default_rng(0).integers(len(g),size=(2000,len(g)));delta=g.field-g.motion;boot=delta.to_numpy()[draw].sum(1)/g.rows.to_numpy()[draw].sum(1)
        scopes[scope]=dict(rows=int(g.rows.sum()),games=len(g),field_nll=float(g.field.sum()/g.rows.sum()),motion_nll=float(g.motion.sum()/g.rows.sum()),gain_nats=float(delta.sum()/g.rows.sum()),ci95=np.quantile(boot,[.025,.975]).tolist(),wins=int((delta>0).sum()),same_rmse_yards=float(np.sqrt(.5*g.sse.sum()/g.rows.sum())))
    for r in rec['fold_receipts']:check(abs(scopes[f"teacher_{r['fold']}"]['same_rmse_yards']-r['raw_rmse_yards'])<1e-12,'Different frozen teacher')
    path=dest/'games.csv';pd.concat(pieces).to_csv(path,index=False,float_format='%.17g');out=dict(protocol=folds.file_hash(HERE/'residual_protocol.md'),source=folds.file_hash(__file__),teacher=rec['teacher_sha256'],inputs={k:v for k,v in sources.items() if k in {f'{p}_2023_w{w:02}.csv' for p in ('input','output') for w in range(1,17)}},splits=splits,scopes=scopes,games_sha256=folds.file_hash(path));(dest/'result.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps(scopes,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('dest',type=Path);run(p.parse_args().dest)
