"""Compare the fixed fractional objective with both validated endpoints on original held games."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from run_fold import HERE, KEY, OLD, PARENT, PARENT_RESULT, PROTO, RUN, controls, folds, pins, read, require, sha, write

ARMS=('native','mean_mse','player_energy','power')


def summarise(g, kind):
    g=g.sort_values('game_id');require(not g.game_id.duplicated().any(),'Duplicate game in bootstrap')
    n=g.rows.to_numpy();draws=np.random.default_rng(0).integers(len(n),size=(2000,len(n)));den=n[draws].sum(1)
    transform=(lambda a:np.sqrt(a/2)) if kind=='point' else (lambda a:a)
    points={};boots={}
    for k in ARMS:
        a=g[k].to_numpy();points[k]=float(transform(a.sum()/n.sum()));boots[k]=transform(a[draws].sum(1)/den)
    pairs={}
    for k in ARMS[:-1]:
        pairs['power_vs_'+k]=dict(gain_yards=points[k]-points['power'],ci95_yards=np.quantile(boots[k]-boots['power'],[.025,.975]).tolist(),
                                   games_improved=int((g[k]>g.power).sum()))
    return dict(games=len(g),rows=int(n.sum()),yards=points,pairs=pairs)


def common_energy(f, y, native, output, law):
    """First-power path energy for the treatment, recalculated in physical field yards."""
    ids=f.loc[f.frame_id.eq(1),KEY[:3]];start=np.flatnonzero(f.frame_id.to_numpy()==1);n=np.diff(np.r_[start,len(f)]);idx=np.repeat(np.arange(len(n)),n)
    require(np.array_equal(f.frame_id.to_numpy(), np.arange(len(f))-start[idx]+1) and np.array_equal(f[KEY[:3]],ids.to_numpy()[idx]),'Malformed held trajectory')
    scene=law['scene'];d=law['offsets'].astype('float64');require(d.shape==(len(f),4,2) and np.isfinite(d).all(), 'Wrong path alternatives')
    require(scene.ndim==2 and scene.shape[1]==6 and np.isfinite(scene).all() and np.array_equal(scene[:,:2],scene[:,:2].astype('int64')), 'Invalid scene keys or probabilities')
    weights=pd.DataFrame(scene[:,2:],index=pd.MultiIndex.from_arrays(scene[:,:2].astype('int64').T,names=KEY[:2]));require(weights.index.is_unique,'Duplicate probabilities')
    w=weights.loc[pd.MultiIndex.from_frame(ids[KEY[:2]])].to_numpy();require((w>0).all() and np.max(abs(w.sum(1)-1))<1e-12,'Invalid mixture probabilities')
    direct=native+np.einsum('rk,rkd->rd',w[idx],d);require(np.max(abs(direct-output))<2e-12,'Official point is not the expected path')
    rms=lambda diff: np.sqrt(np.add.reduceat(np.square(diff).sum(1),start)/(2*n))
    total=np.zeros(len(n));err=y-native
    for i in range(4):
        total+=w[:,i]*rms(d[:,i]-err)
        for j in range(i):total-=w[:,i]*w[:,j]*rms(d[:,i]-d[:,j])
    require(np.isfinite(total).all() and total.min()>=-1e-12,'Invalid common marginal energy')
    return pd.DataFrame(dict(game_id=ids.game_id.to_numpy(),rows=n,power=n*total)).groupby('game_id').sum()


def calculate(dest):
    code=pins();prior=read(PARENT/'result.json');seals={};fit_ids={};previous={}
    # Authenticate all three forecast files before opening *any* scoring labels.
    for k in (1,2,3):
        f=RUN/f'fold_{k}';_,old=controls(k);s=read(f/'release/seal.json');fit=read(f/'fit.json');cmp=OLD/f'fold_{k}/release'
        require(fit['code']==code and fit['fold']==s['fold']==k and s['fit_sha256']==sha(f/'fit.json') and fit['head_sha256']==sha(f/'head.pt')
                and fit['teacher_sha256']==old['source_state_sha256'] and s['held_games']==old['held_games'] and not (set(fit['fit_games']) & set(s['held_games']))
                and s['rows']==old['rows'] and s['key_sha256']==old['key_sha256'] and s['landlock_abi']>0,'Fold identity mismatch')
        require(all(sha(f/'release'/name)==digest for name,digest in s['files'].items()) and sha(cmp/'predictions.parquet')==old['files']['predictions.parquet'],'Forecast hash mismatch')
        seals[k]=s;fit_ids[k]=dict(head_sha256=fit['head_sha256'],updates=fit['updates'],forecast_receipt_sha256=sha(f/'release/seal.json'),fit_sha256=s['fit_sha256']);previous[k]=cmp
    manifest,train=folds.inputs();raw=folds.raw_rows(train,manifest,folds.RAW,coordinates=True);point_tables=[];energy_tables=[];allkeys=[]
    require(sha(PARENT/'energy_games.csv')==prior['energy_game_sha256'],'Unverified control energy scores')
    control_energy=pd.read_csv(PARENT/'energy_games.csv',float_precision='round_trip')
    for k,s in seals.items():
        rel=RUN/f'fold_{k}/release';f=pd.read_parquet(rel/'points.parquet');old=pd.read_parquet(previous[k]/'predictions.parquet');truth=raw.loc[raw.game_id.isin(s['held_games'])].reset_index(drop=True)
        require(f[KEY+['week']].equals(truth[KEY+['week']]) and f[KEY+['week','fold','player_role']].equals(old[KEY+['week','fold','player_role']]) and
                folds.key_hash(f)==s['key_sha256'] and f.fold.eq(k).all(),'Unmatched forecast keys/roles')
        y=truth[['x','y']].to_numpy();values={n:old[[n+'_x',n+'_y']].to_numpy() for n in ARMS[:-1]};values['power']=f[['power_x','power_y']].to_numpy()
        require(np.array_equal(values['native'].view(np.uint64),f[['native_x','native_y']].to_numpy().view(np.uint64)), 'Different backbone path')
        err={n:np.square(a-y).sum(1) for n,a in values.items()};require(all(np.isfinite(a).all() for a in err.values()),'Nonfinite coordinates')
        rows=pd.DataFrame(dict(game_id=f.game_id,rows=1,**err));d=f.player_role.eq('Defensive Coverage');require((d | f.player_role.eq('Targeted Receiver')).all(),'Unknown role')
        for name,m in {'all':np.ones(len(f),bool),'receivers':~d,'defenders':d,'late_defenders':d & f.frame_id.gt(10)}.items():
            point_tables.append(rows.loc[m].groupby('game_id').sum().reset_index().assign(subset=name,fold=k))
        with np.load(rel/'law.npz',allow_pickle=False) as z:own=common_energy(f,y,values['native'],values['power'],z)
        ec=control_energy[control_energy.fold==k].set_index('game_id').sort_index();require(own.index.equals(ec.index) and np.array_equal(own.rows,ec.rows),'Wrong control energy games')
        energy_tables.append(ec.assign(power=own.power).reset_index());allkeys.append(f[KEY]);
    keys=pd.concat(allkeys,ignore_index=True).sort_values(KEY,ignore_index=True);require(keys.equals(raw[KEY]) and len(keys)==498849,'Incomplete pooled windows')
    pts=pd.concat(point_tables);dist=pd.concat(energy_tables);pooled={s:summarise(g,'point') for s,g in pts.groupby('subset')}; common=summarise(dist,'energy')
    for n in ARMS[:-1]:
        require(abs(common['yards'][n]-prior['per_player_energy']['yards'][n])<1e-12 and all(abs(v['yards'][n]-prior['point'][s]['yards'][n])<1e-12 for s,v in pooled.items()),'Control statistic failed to reproduce')
    foldscores={str(k):dict(point=summarise(pts[pts.subset.eq('all') & pts.fold.eq(k)],'point'),energy=summarise(dist[dist.fold.eq(k)],'energy')) for k in seals}
    passed=all(pooled['all']['pairs']['power_vs_'+k]['ci95_yards'][0]>0 for k in ('mean_mse','player_energy'));gain=pooled['all']['pairs']['power_vs_native']['gain_yards']
    dest.mkdir(parents=True,exist_ok=False);pts.to_csv(dest/'point_games.csv',index=False,float_format='%.17g');dist.to_csv(dest/'energy_games.csv',index=False,float_format='%.17g')
    r=dict(protocol_sha256=PROTO,code_sha256=code,score_sha256=sha(Path(__file__)),matched_control_result_sha256=PARENT_RESULT,fold_receipts=fit_ids,
           keys_sha256=folds.key_hash(keys),rows=len(keys),games=keys.game_id.nunique(),point=pooled,common_marginal_energy=common,folds=foldscores,
           target_yards=.45,point_superiority_on_both=passed,promote_integrated=bool(passed and gain>=.005),target_reached=pooled['all']['yards']['power']<=.45,
           point_game_sha256=sha(dest/'point_games.csv'),energy_game_sha256=sha(dest/'energy_games.csv'))
    write(dest/'result.json',r);print('point',pooled['all'],'energy',common,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);calculate(p.parse_args().output)
