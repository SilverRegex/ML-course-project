"""Open scoring coordinates only after every required fold has sealed its predictions."""
import argparse
import json
import numpy as np
import pandas as pd
import torch
from common import (HERE,RUN,BASE,ARMS,NAMES,KEY,FROZEN,configure,folds,labels,memberships,objective,read,require,sha,verified_merge,write)

PAIRS=(('player_energy','mean_mse'),('player_energy','native'),('mean_mse','native'))


def stats(sums,kind):
    grouped=sums.groupby('game_id',sort=True)[['rows',*NAMES]].sum();n=grouped.rows.to_numpy();sel=np.random.default_rng(0).integers(0,len(n),(2000,len(n)));totals={};draw={}
    for name in NAMES:
        a=grouped[name].to_numpy();point=a.sum()/n.sum();boot=a[sel].sum(1)/n[sel].sum(1)
        if kind=='point':point=np.sqrt(point/2);boot=np.sqrt(boot/2)
        totals[name]=float(point);draw[name]=boot
    pairs={a+'_vs_'+b:dict(gain_yards=totals[b]-totals[a],ci95_yards=np.quantile(draw[b]-draw[a],[.025,.975]).tolist(),games_improved=int((grouped[a]<grouped[b]).sum())) for a,b in PAIRS}
    return dict(games=len(n),rows=int(n.sum()),yards=totals,pairs=pairs)


def fold_scores(num,directory,smoke):
    release=directory/'release';seal=read(release/'seal.json');fit=read(directory/'fit/fit.json');manifest,plan,_,hold,teacher_dir,id_,contract=memberships(num,smoke);rec=read(teacher_dir/'receipt.json')
    require(seal['fit_sha256']==sha(directory/'fit/fit.json') and seal['protocol']==fit['protocol']==FROZEN and seal['fold']==num and seal['smoke'] is smoke and seal['held_games']==id_['held_out_games'] and seal['source_state_sha256']==rec['state_sha256'],'Wrong sealed fold')
    for file,h in seal['files'].items():require(sha(release/file)==h,'Sealed prediction changed')
    frame=pd.read_parquet(release/'predictions.parquet');ps=pd.read_parquet(release/'probabilities.parquet').set_index(KEY[:2],verify_integrity=True);truth=labels(hold,manifest);ref=pd.read_parquet(teacher_dir/'predictions.parquet').sort_values(KEY,ignore_index=True)
    require(frame[KEY+['week']].equals(truth[KEY+['week']]) and frame[KEY+['week','fold']].equals(ref[KEY+['week','fold']]) and folds.key_hash(frame)==rec['prediction_keys_sha256']==seal['key_sha256'],'Raw-label/teacher key mismatch')
    native=frame[['native_x','native_y']].to_numpy();target=truth[['x','y']].to_numpy();delta=float(np.abs(native-ref[['pred_x','pred_y']].to_numpy()).max());native_score=float(np.sqrt(np.square(native-target).mean()))
    require(delta<=2e-4 and abs(native_score-rec['raw_rmse_yards'])<=2e-6,'Held native teacher replay differs')
    first=frame.frame_id.to_numpy()==1;start=np.flatnonzero(first);h=np.diff(np.r_[start,len(frame)]);idx=np.repeat(np.arange(len(h)),h);require(np.array_equal(frame.frame_id,np.arange(len(frame))-start[idx]+1),'Invalid trajectory clock')
    track=frame.loc[first];track_games=track.game_id.to_numpy();rows=pd.DataFrame(dict(game_id=frame.game_id,rows=1));energy=pd.DataFrame(dict(game_id=track_games,rows=h));energy['native']=h*np.sqrt(np.add.reduceat(np.square(target-native).sum(1),start)/(2*h));diagnostics={};max_mean=0.
    with np.load(release/'offsets.npz') as z:
        for name in NAMES:
            point=frame[[name+'_x',name+'_y']].to_numpy();rows[name]=np.square(point-target).sum(1)
            if name=='native':continue
            columns=[f'{name}_{k}' for k in range(4)];wplay=ps[columns].to_numpy();require(np.isfinite(wplay).all() and (wplay>0).all() and np.allclose(wplay.sum(1),1,rtol=0,atol=1e-12),'Invalid scene probabilities')
            w=ps.loc[pd.MultiIndex.from_frame(track[KEY[:2]]),columns].to_numpy();offset=z[name].astype(float);point2=native+np.einsum('rk,rkd->rd',w[idx],offset);max_mean=max(max_mean,float(np.abs(point-point2).max()));true=target-native;per=np.zeros(len(h))
            for k in range(4):
                per+=w[:,k]*np.sqrt(np.add.reduceat(np.square(offset[:,k]-true).sum(1),start)/(2*h))
                for j in range(k):per-=w[:,k]*w[:,j]*np.sqrt(np.add.reduceat(np.square(offset[:,k]-offset[:,j]).sum(1),start)/(2*h))
            for i in (0,len(h)//2,len(h)-1):
                sl=slice(start[i],start[i]+h[i]);xx=torch.from_numpy(offset[sl].transpose(1,0,2)[None,:,None]);yy=torch.from_numpy(true[sl][None,None]);mask=torch.ones(yy.shape[:-1],dtype=torch.bool);v=objective('player_energy',xx,torch.from_numpy(np.log(w[i:i+1])),yy,mask).item();np.testing.assert_allclose(v,per[i],rtol=0,atol=1e-12)
            energy[name]=h*per;effective=np.exp(-(wplay*np.log(wplay)).sum(1));diagnostics[name]=dict(mean_effective_atoms=float(effective.mean()),maximum_probability=float(wplay.max()),plays=len(ps))
    require(max_mean<2e-12,'Point is not the scene-probability-weighted mean')
    defend=frame.player_role.eq('Defensive Coverage');receiver=frame.player_role.eq('Targeted Receiver');require((defend|receiver).all(),'Unsupported role')
    groups=[]
    for label,select in [('all',np.ones(len(frame),bool)),('receivers',receiver),('defenders',defend),('late_defenders',defend&frame.frame_id.gt(10))]:
        groups.append(rows[select].groupby('game_id').sum().reset_index().assign(subset=label,fold=num))
    return pd.concat(groups,ignore_index=True),energy.groupby('game_id').sum().reset_index().assign(fold=num),dict(fold=num,raw_verified_rows=len(frame),tracks=len(h),plays=len(ps),native_max_abs_yards=delta,native_rmse_delta=native_score-rec['raw_rmse_yards'],expected_path_max_abs_yards=max_mean,mode_diagnostics=diagnostics,seal_sha256=sha(release/'seal.json'),teacher_sha256=rec['state_sha256'],normalization_sha256=contract['contract_sha256'])


def main(smoke):
    configure();nums=(1,) if smoke else (1,2,3);dirs={i:RUN/('smoke' if smoke else f'production/fold_{i}') for i in nums}
    # Gate the entire scoring phase on independently published observation-only seals.
    for i,d in dirs.items():
        sealed=read(d/'release/seal.json');require(sealed['fold']==i and sealed['smoke'] is smoke and sealed['protocol']==FROZEN,'Missing complete releases')
        for file,h in sealed['files'].items():require(sha(d/'release'/file)==h,'Broken held seal')
    merged=None if smoke else verified_merge();parts=[];episodes=[];checks=[];fold_keys=[]
    for i,d in dirs.items():
        pp,ee,cc=fold_scores(i,d,smoke);parts.append(pp);episodes.append(ee);checks.append(cc);fold_keys.append(pd.read_parquet(d/'release/predictions.parquet',columns=KEY+['week','fold']))
    keys=pd.concat(fold_keys,ignore_index=True).sort_values(KEY,ignore_index=True);require(not keys.duplicated(KEY).any(),'Duplicate held key across folds')
    if not smoke:
        produced=pd.read_parquet(BASE/'merged/teacher.parquet',columns=KEY+['week','fold']);require(len(keys)==498849 and keys.game_id.nunique()==240 and keys.groupby(KEY[:2]).ngroups==12544 and keys.equals(produced) and folds.key_hash(keys)==read(HERE/'preflight.json')['cohort_sha256'],'Merged game/key assignment not reproduced')
    point=pd.concat(parts,ignore_index=True);energy=pd.concat(episodes,ignore_index=True);summary={s:stats(g,'point') for s,g in point.groupby('subset')};dist=stats(energy,'energy');folds_out={str(i):dict(point=stats(point[(point.fold==i)&point.subset.eq('all')],'point'),energy=stats(energy[energy.fold==i],'energy')) for i in nums}
    require(summary['all']['rows']==dist['rows']==len(keys),'Pooled row weighting differs');dest=RUN/('smoke' if smoke else 'production');point.to_csv(dest/'point_games.csv',index=False,float_format='%.17g');energy.to_csv(dest/'energy_games.csv',index=False,float_format='%.17g')
    result=dict(smoke=smoke,protocol=FROZEN,rows=len(keys),games=keys.game_id.nunique(),keys_sha256=folds.key_hash(keys),merge_sha256=None if smoke else sha(BASE/'merged/receipt.json'),point=summary,per_player_energy=dist,folds=folds_out,native_replays=checks,bootstrap_resamples=2000,bootstrap_seed=0,
                primary_positive_lower_bound=dist['pairs']['player_energy_vs_mean_mse']['ci95_yards'][0]>0,scope='Plain fold-specific Huber Champion teachers; smoke is execution-only.' if smoke else 'Plain fold-specific Huber Champion teachers, weeks 1–16 held games only.',raw_weeks=sorted(map(int,keys.week.unique())),point_game_sha256=sha(dest/'point_games.csv'),energy_game_sha256=sha(dest/'energy_games.csv'))
    write(HERE/('smoke.json' if smoke else 'result.json'),result);print(json.dumps(dict(smoke=smoke,rows=len(keys),games=result['games'],max_native_discrepancy_yards=max(r['native_max_abs_yards'] for r in checks),pooled_point=summary['all']['yards'],marginal_energy=dist['yards'])),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');main(p.parse_args().smoke)
