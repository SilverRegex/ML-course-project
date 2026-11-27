"""Predict held-game Huber residuals using the order of observed paired movement."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT/'research/crossfit_champion'), str(ROOT/'scripts')]
import folds
from analyze_leading import paired_game_bootstrap, pooled_rmse, squared_errors

PROTO='59a4717925f8798f1da2c5fff02aa3a61a06eeb65f08df2aef4617ca92f0682f'
RECEIPT='a9f686406eafc74c283803480114ba61e6ed07cec9746d14690dcf6d5a98428d'
BASE=ROOT/'runtime/crossfit_full_cpu/fb16361988e0af7ea97ee9762605780b62ce3df5'
KEY=folds.KEYS; TRACK=KEY[:3]; PLAY=KEY[:2]


def check(ok, message):
    if not ok: raise ValueError(message)


def pair_order(a,b):
    """The four signed polygon areas in (focal-axis, partner-axis) planes."""
    a=a-a[0]; b=b-b[0]; da=np.diff(a,axis=0); db=np.diff(b,axis=0)
    integral=(a[:-1].T@db-da.T@b[:-1])*.5
    mass=1+np.linalg.norm(da,axis=1).sum()*np.linalg.norm(db,axis=1).sum()
    return (integral/mass).ravel()


def tracks(raw, roster):
    target=set(map(tuple,roster[PLAY].astype('int64').to_numpy())); result=[]
    columns=['nfl_id','frame_id','x','y','player_role','player_to_predict','play_direction','num_frames_output','ball_land_x','ball_land_y']
    table=pd.read_csv(io.BytesIO(raw),usecols=PLAY+columns).sort_values(TRACK+['frame_id'],ignore_index=True)
    for identity,sl in table.groupby(PLAY,sort=False).indices.items():
        if identity not in target: continue
        target.remove(identity); f=table.iloc[sl]; ids=f.nfl_id.to_numpy(); frame=f.frame_id.to_numpy(); players=np.unique(ids)
        check(len(ids)%len(players)==0,'Irregular source grid'); steps=len(ids)//len(players)
        check(np.array_equal(ids,np.repeat(players,steps)) and np.all(frame.reshape(-1,steps)==frame[:steps])
              and (np.diff(frame[:steps])==1).all(),'Nonuniform input clock')
        roles=f.player_role.to_numpy()[::steps]; want=f.player_to_predict.to_numpy()[::steps]; sign=-1 if f.play_direction.iloc[0]=='left' else 1
        horizon=f.num_frames_output.to_numpy()[::steps]; land=f[['ball_land_x','ball_land_y']].iloc[0].to_numpy(dtype=float)
        p=f[['x','y']].to_numpy().reshape(-1,steps,2); rec,=np.flatnonzero(roles=='Targeted Receiver'); qb,=np.flatnonzero(roles=='Passer')
        axis=(land-p[qb,-1])*sign; norm=np.linalg.norm(axis); axis=axis/norm if norm>=.1 else np.array([1.,0.])
        # For physical row vectors, right multiply by R to enter the pass frame and by R.T to leave it.
        R=sign*np.array([[axis[0],-axis[1]],[axis[1],axis[0]]]); q=(p-land)@R
        runners=np.flatnonzero(np.isin(roles,['Targeted Receiver','Other Route Runner']))
        chord=max(1,min(3,steps-1)); v=(q[:,-1]-q[:,max(0,steps-1-chord)])/(.1*chord)
        for d in np.flatnonzero(want):
            defender=roles[d]=='Defensive Coverage';check(defender or d==rec,'Unexpected target role')
            near=runners[np.argmin(np.linalg.norm(q[runners,-1]-q[d,-1],axis=1))]
            common=[float(horizon[d]),*q[d,-1],*v[d]]; order=[]
            for k in (rec,near):
                common.extend([*(q[k,-1]-q[d,-1]),*v[k]])
                for w in (8,20):
                    a=q[d,-w:];b=q[k,-w:];common.extend([*(a[-1]-a[0]),*(b[-1]-b[0])]);order.extend(pair_order(a,b))
            result.append([*identity,int(players[d]),int(horizon[d]),defender,*p[d,-1],*R.ravel(),*common,*order])
    check(not target,'Missing retained plays in weekly input')
    return result


def design(a,fit,test,u):
    mu=a[fit].mean(0);sd=a[fit].std(0).clip(.001)
    def matrix(sel):
        z=np.column_stack((np.ones(sel.sum()),(a[sel]-mu)/sd)); s=u[sel,None]
        return np.column_stack((z*s,z*(s*s/(1+s))))
    return matrix(fit),matrix(test)


def run(dest):
    check(folds.file_hash(HERE/'protocol.md')==PROTO,'Protocol identity');receipt=BASE/'merged/receipt.json'
    check(folds.file_hash(receipt)==RECEIPT and folds.file_hash(ROOT/'research/crossfit_champion/production_merge.json')==RECEIPT,'Unverified merge')
    rec=json.loads(receipt.read_bytes()); file=BASE/'merged/teacher.parquet';check(folds.file_hash(file)==rec['teacher_sha256'],'Teacher hash')
    manifest,roster=folds.inputs(); raw=folds.raw_rows(roster,manifest,folds.RAW,coordinates=True); forecasts=pd.read_parquet(file).sort_values(KEY,ignore_index=True)
    check(raw[KEY+['week']].equals(forecasts[KEY+['week']]) and len(raw)==498849,'Wrong target universe')
    files={Path(d['path']).name:d['sha256'] for d in manifest['dataset_files']}; rows=[]
    for w,group in roster.groupby('week'):
        check(1<=w<=16,'Unexpected week'); path=folds.RAW/f'input_2023_w{w:02}.csv';data=path.read_bytes()
        check(hashlib.sha256(data).hexdigest()==files[path.name],'Weekly input hash');rows.extend(tracks(data,group));print(f'Week {w}: {len(group)} releases',flush=True)
    base_cols=[f'geometry_{i}' for i in range(29)];order_cols=[f'area_{i}' for i in range(16)]
    cols=TRACK+['h','defender','release_x','release_y','r00','r01','r10','r11']+base_cols+order_cols
    meta=pd.DataFrame(rows,columns=cols).sort_values(TRACK,ignore_index=True); check(len(meta)==40981 and not meta.duplicated(TRACK).any(),'Wrong track universe')
    ix=np.repeat(np.arange(len(meta)),meta.h.to_numpy());check(np.array_equal(meta[TRACK].to_numpy()[ix],raw[TRACK].to_numpy()),'Track expansion mismatch')
    clock=raw.frame_id.to_numpy();check(np.array_equal(clock,1+np.arange(len(ix))-np.repeat(np.r_[0,meta.h.cumsum().to_numpy()[:-1]],meta.h)),'Incorrect clock')
    active=meta.defender.to_numpy()[ix] & (clock>10);check(active.sum()==93563,'Wrong late-defense population');ix=ix[active]
    y=raw[['x','y']].to_numpy(); pred=forecasts[['pred_x','pred_y']].to_numpy();fold=forecasts.fold.to_numpy();ID=raw.game_id.to_numpy()
    R=meta[['r00','r01','r10','r11']].to_numpy()[ix].reshape(-1,2,2);release=meta[['release_x','release_y']].to_numpy()[ix]
    resid=np.einsum('bi,bij->bj',(y-pred)[active],R);disp=np.einsum('bi,bij->bj',pred[active]-release,R)
    ordinary=np.column_stack([meta[base_cols].to_numpy()[ix],disp]);areas=meta[order_cols].to_numpy()[ix];u=clock[active]*.1-1
    check(np.isfinite(ordinary).all() and np.isfinite(areas).all() and np.isfinite(resid).all(),'Nonfinite inputs')
    ids=ID[active];ff=fold[active];cover=np.zeros(len(ids),int);delta={k:np.zeros_like(resid) for k in ['geometry','order']};held_ids=[]
    for k in (1,2,3):
        games=np.unique(ID[fold==k]);check(len(games)==80,'Wrong teacher game roster')
        batches=np.random.default_rng(8200+k).permutation(games).reshape(4,20)
        for j,held in enumerate(batches):
            val=(ff==k)&np.isin(ids,held);fit=(ff==k)&~np.isin(ids,held);cover[val]+=1
            check(len(np.unique(ids[fit]))==60 and len(np.unique(ids[val]))==20,'Missing late eligible games')
            held_ids.append(dict(teacher=k,block=j,held_games=sorted(map(int,held)),fit_rows=int(fit.sum()),held_rows=int(val.sum())))
            for name,a in [('geometry',ordinary),('order',np.column_stack([ordinary,areas]))]:
                A,B=design(a,fit,val,u);normal=A.T@A;normal.flat[::len(normal)+1] += .03*len(A)
                coef=np.linalg.solve(normal,A.T@resid[fit]);delta[name][val]=B@coef
    check(np.all(cover==1),'Expected one game-excluded correction per eligible row');points={'teacher':pred}
    for name,d in delta.items():
        p=pred.copy();p[active]+=np.einsum('bi,bji->bj',d,R);check(np.array_equal(pred[~active],p[~active]),'Unexpected fallback');points[name]=p
    errors={n:squared_errors(p-y) for n,p in points.items()};scores={};tables=[]
    for name,mask in {'all':np.ones(len(fold),bool),'late_defenders':active,**{f'teacher_{k}':fold==k for k in (1,2,3)}}.items():
        g=pd.DataFrame(dict(game_id=ID[mask],rows=1,**{k:v[mask] for k,v in errors.items()})).groupby('game_id').sum()
        pairs={}
        for a,b in [('order','geometry'),('order','teacher'),('geometry','teacher')]:
            pairs[f'{a}_vs_{b}']=dict(**paired_game_bootstrap(errors[a][mask],errors[b][mask],ID[mask],2000,0),wins=int((g[a]<g[b]).sum()))
        scores[name]=dict(rows=int(mask.sum()),rmse={k:pooled_rmse(v[mask]) for k,v in errors.items()},paired=pairs);tables.append(g.reset_index().assign(scope=name))
    for fold_rec in rec['fold_receipts']:
        check(abs(scores[f'teacher_{fold_rec["fold"]}']['rmse']['teacher']-fold_rec['raw_rmse_yards'])<1e-12,'Teacher replay mismatch')
    dest.mkdir(parents=True,exist_ok=False);pd.concat(tables).to_csv(dest/'games.csv',index=False,float_format='%.17g');pairs=scores['all']['paired']
    output=dict(protocol_sha256=PROTO,source_sha256=folds.file_hash(Path(__file__)),merge_receipt_sha256=RECEIPT,teacher_sha256=rec['teacher_sha256'],
                raw_manifest_sha256=folds.MANIFEST_HASH,tracked_players=len(meta),games=len(np.unique(ID)),training_weeks=list(range(1,17)),
                split=held_ids,scores=scores,incremental_lower_positive=pairs['order_vs_geometry']['ci95_low_yards']>0,
                promoted=bool(pairs['order_vs_geometry']['ci95_low_yards']>0 and pairs['order_vs_teacher']['improvement_yards']>=.005),
                unchanged_rows=int((~active).sum()),game_sums_sha256=folds.file_hash(dest/'games.csv'),numpy=np.__version__,pandas=pd.__version__)
    (dest/'result.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n');print(json.dumps(scores['all']),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);run(p.parse_args().output)
