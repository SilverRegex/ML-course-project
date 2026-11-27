"""Verify a completed merge before fitting and independently replay the reported scores."""
import argparse
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist

from common import (ARMS, NAMES, KEY, HERE, RUN, BASE, FROZEN, configure, folds, labels, memberships,
                    teacher, verified_merge, read, require, write, sha)


def merge_check():
    merge=verified_merge();path=BASE/'merged/teacher.parquet';merged=pd.read_parquet(path)
    pre=read(HERE/'preflight.json');require(merge['rows']==len(merged)==498849 and folds.key_hash(merged)==pre['cohort_sha256'],'Native merge keys differ from raw preflight')
    accepted=[]
    for num in (1,2,3):
        info,model,rec=teacher(num,False);_,_,fit,hold,directory,id_,norm=info
        expected=merged[merged.fold.eq(num)].reset_index(drop=True);part=pd.read_parquet(directory/'predictions.parquet').sort_values(KEY,ignore_index=True)
        pd.testing.assert_frame_equal(expected,part,check_exact=True)
        require(folds.key_hash(part)==pre['folds'][num-1]['held_key_hash'] and set(part.game_id)==set(id_['held_out_games']) and rec['rows']==len(part),'Invalid held forecast population')
        accepted.append(dict(fold=num,teacher_sha256=rec['state_sha256'],fold_receipt_sha256=sha(directory/'receipt.json'),identity_sha256=rec['identity_sha256'],normalization_sha256=norm['contract_sha256'],fit_plays=len(fit),held_plays=len(hold),held_rows=len(part)))
        del model
    require(len({f['teacher_sha256'] for f in accepted})==3,'Teacher state reused between folds')
    write(HERE/'merge_acceptance.json',dict(protocol=FROZEN,merge_receipt_sha256=sha(BASE/'merged/receipt.json'),teacher_table_sha256=sha(path),folds=accepted,rows=len(merged),games=merged.game_id.nunique()))
    print('Accepted verified 240-game CPU merge and all three distinct pass-120 EMA states.',flush=True)


def verify(smoke):
    result=read(HERE/('smoke.json' if smoke else 'result.json'));require(result['smoke'] is smoke and result['protocol']==FROZEN,'Wrong result identity')
    nums=(1,) if smoke else (1,2,3);pooled=[];energies=[];max_diff=0.;tracks=0
    for num in nums:
        dest=RUN/('smoke' if smoke else f'production/fold_{num}');release=dest/'release';f=pd.read_parquet(release/'predictions.parquet');seal=read(release/'seal.json')
        require(all(sha(release/n)==v for n,v in seal['files'].items()) and seal['fit_sha256']==sha(dest/'fit/fit.json'),'Forecast or fitted heads changed')
        pr=pd.read_parquet(release/'probabilities.parquet').set_index(KEY[:2],verify_integrity=True);manifest,_,_,held,_,_,_=memberships(num,smoke);truth=labels(held,manifest)
        y=truth[['x','y']].to_numpy();require(f[KEY+['week']].equals(truth[KEY+['week']]),'Independent truth mismatch');g=f[['game_id','player_role','frame_id']].copy();g['fold']=num;g['rows']=1
        for name in NAMES:g[name]=np.square(f[[name+'_x',name+'_y']].to_numpy()-y).sum(1)
        defender=g.player_role.eq('Defensive Coverage')
        for subset,mask in [('all',np.ones(len(g),bool)),('defenders',defender),('receivers',~defender),('late_defenders',defender&g.frame_id.gt(10))]:
            pooled.append(g.loc[mask,['game_id','fold','rows',*NAMES]].groupby(['game_id','fold']).sum().reset_index().assign(subset=subset))
        native=f[['native_x','native_y']].to_numpy();r=y-native;parts=[]
        with np.load(release/'offsets.npz') as file:offsets={a:file[a].astype(float) for a in ARMS}
        probs={a:{k:v for k,v in zip(pr.index,pr[[f'{a}_{i}' for i in range(4)]].to_numpy())} for a in ARMS}
        upper=np.triu_indices(4,1)
        for (game,play,_),ix in f.groupby(KEY[:3],sort=False).indices.items():
            h=len(ix);den=np.sqrt(2*h);vec=r[ix].ravel();record=dict(game_id=game,fold=num,rows=h,native=h*np.linalg.norm(vec)/den)
            for a in ARMS:
                w=probs[a][game,play];paths=offsets[a][ix].transpose(1,0,2).reshape(4,-1)
                record[a]=h*(w@np.linalg.norm(paths-vec,axis=1)-(w[upper[0]]*w[upper[1]])@pdist(paths))/den
            parts.append(record)
        tracks+=len(parts);energies.append(pd.DataFrame(parts).groupby(['game_id','fold']).sum().reset_index())
    per_point=pd.concat(pooled,ignore_index=True);per_energy=pd.concat(energies,ignore_index=True)
    def replay(g,reported,is_point):
        nonlocal max_diff
        g=g.sort_values('game_id');rows=g.rows.to_numpy();assert len(set(g.game_id))==len(g) and reported['rows']==int(rows.sum())
        rng=np.random.default_rng(0);mult=np.array([np.bincount(draw,minlength=len(g)) for draw in rng.integers(0,len(g),size=(2000,len(g)))])
        boot={}
        for a in NAMES:
            vals=g[a].to_numpy();single=vals.sum()/rows.sum();draws=(mult@vals)/(mult@rows)
            if is_point:single=np.sqrt(single/2);draws=np.sqrt(draws/2)
            max_diff=max(max_diff,abs(single-reported['yards'][a]));boot[a]=draws
        for name,v in reported['pairs'].items():
            a,b=name.split('_vs_');bounds=np.percentile(boot[b]-boot[a],[2.5,97.5]);max_diff=max(max_diff,float(np.max(np.abs(bounds-v['ci95_yards']))))
            assert int((g[b]>g[a]).sum())==v['games_improved']
    for subset,g in per_point.groupby('subset'):replay(g,result['point'][subset],True)
    replay(per_energy,result['per_player_energy'],False)
    for num in nums:
        reported=result['folds'][str(num)];replay(per_point[per_point.fold.eq(num)&per_point.subset.eq('all')],reported['point'],True);replay(per_energy[per_energy.fold.eq(num)],reported['energy'],False)
    require(max_diff<1e-11,'Independent metric replay mismatch');report=dict(smoke=smoke,protocol=FROZEN,rows=result['rows'],games=result['games'],tracks=tracks,max_score_or_interval_difference_yards=max_diff,result_sha256=sha(HERE/('smoke.json' if smoke else 'result.json')),all_point_and_player_energy_intervals_verified=True)
    write(HERE/('smoke_verification.json' if smoke else 'verification.json'),report);print(report,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('merge','score'));p.add_argument('--smoke',action='store_true');a=p.parse_args();configure()
    if a.action=='merge':merge_check()
    else:verify(a.smoke)
