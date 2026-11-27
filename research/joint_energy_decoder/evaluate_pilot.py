"""Re-pool sealed expectations and score the four-atom forecast and its fixed-marginal recoupling."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from scene import ARMS,HERE,PROTOCOL,ROOT,RUNTIME,configure,objective,require,sha,write_json
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'research/role_priority')]
from analyze_leading import KEYS,align_predictions,paired_game_bootstrap,pooled_rmse,squared_errors
from diagnostics_routing import HUBER,SNAPSHOT,SNAPSHOT_HASH,checked_bytes,read_truth


def coupling(prob, players):
    """Exact interval masses of a uniform shared rank shifted independently for each player."""
    shift=np.arange(players)/players
    cdf=np.cumsum(prob);cdf[-1]=1.
    cuts=np.unique(np.r_[0.,1.,((cdf[None,:]-shift[:,None])%1.).ravel()]);mass=np.diff(cuts)
    uniform=(cuts[1:]+cuts[:-1])/2
    choice=np.searchsorted(cdf,(uniform[:,None]+shift[None,:])%1.,side='right').clip(max=len(prob)-1)
    marg=np.stack([np.bincount(row,weights=mass,minlength=len(prob)) for row in choice.T])
    np.testing.assert_allclose(marg,np.broadcast_to(prob,marg.shape),rtol=0,atol=2e-14)
    return mass,choice,marg


def distribution(atoms,y,prob,check):
    # Inputs are offsets in yards [players, modes, frames, xy] and target-minus-champion.
    p,k,h,xy=atoms.shape;m=2*p*h
    fit=np.square(atoms-y[:,None]).sum(axis=(2,3))
    pair=np.square(atoms[:,:,None]-atoms[:,None,:]).sum(axis=(3,4))
    joint_dist=np.sqrt(pair.sum(0)/m)
    joint=prob@np.sqrt(fit.sum(0)/m)-.5*(prob@joint_dist@prob)
    marginal=(np.sqrt(fit/(2*h))@prob-.5*np.einsum('i,pij,j->p',prob,np.sqrt(pair/(2*h)),prob)).mean()
    if check:
        paths=torch.from_numpy(atoms.transpose(1,0,2,3)[None]);yt=torch.from_numpy(y[None]);mask=torch.ones(yt.shape[:-1],dtype=torch.bool)
        logits=torch.from_numpy(np.log(prob)[None])
        for arm,val in [('joint_energy',joint),('player_energy',marginal)]:
            np.testing.assert_allclose(objective(arm,paths,logits,yt,mask).item(),val,rtol=0,atol=2e-12)
    if p>1 and k>1:
        mass,choice,marg=coupling(prob,p);pi=np.arange(p)
        spread=pair[pi,choice[:,None,:],choice[None,:,:]].sum(-1)
        rec=mass@np.sqrt(fit[pi,choice].sum(1)/m)-.5*(mass@np.sqrt(spread/m)@mass)
        np.testing.assert_allclose(np.einsum('pk,pkhd->phd',marg,atoms),np.einsum('k,pkhd->phd',prob,atoms),atol=2e-12,rtol=0)
    else: rec=joint
    sep=joint_dist[np.triu_indices(k,1)].mean() if k>1 else 0.
    return float(joint),float(marginal),float(rec),float(sep)


def linear_comparison(g,a,b,denom):
    sel=np.random.default_rng(0).integers(0,len(g),size=(2000,len(g)))
    delta=(g[b]-g[a]).to_numpy();den=g[denom].to_numpy()
    lo,hi=np.quantile(delta[sel].sum(1)/den[sel].sum(1),[.025,.975])
    return dict(gain_yards=delta.sum()/den.sum(),ci95_yards=[lo,hi],game_clusters=len(g),wins=int((delta>0).sum()),ties=int((delta==0).sum()),losses=int((delta<0).sum()))


def run(fit_dir,release,output):
    configure();seal=json.loads((release/'seal.json').read_bytes());fit=json.loads((fit_dir/'fit.json').read_bytes())
    require(sha(fit_dir/'fit.json')==seal['fit_sha256'] and fit['protocol_sha256']==seal['protocol_sha256']==PROTOCOL,'Wrong fits or seal')
    require(all(sha(release/k)==v for k,v in seal['hashes'].items()),'Sealed output changed')
    f=pd.read_parquet(release/'forecasts.parquet');ps=pd.read_parquet(release/'probabilities.parquet').set_index(KEYS[:2],verify_integrity=True)
    with np.load(release/'offsets.npz') as file:offsets={k:file[k].astype(np.float64) for k in ARMS}
    snapshot=json.loads(checked_bytes(SNAPSHOT,SNAPSHOT_HASH));truth,raw_hashes=read_truth(snapshot)
    meta=KEYS+['player_role','play_direction','week'];require(truth[meta].equals(f[meta]),'Raw development requests or metadata differ')
    archive=ROOT/'runtime/discovery_slices'/HUBER/'evaluation/final_predictions.parquet'
    require(sha(archive)==snapshot['jobs'][HUBER]['prediction_sha256'],'Native archive differs')
    old,_,delta=align_predictions(truth,pd.read_parquet(archive),HUBER);y=truth[['x','y']].to_numpy();base=f[['native_x','native_y']].to_numpy()
    native_error=float(np.abs(base-old).max());require(delta==0 and native_error<2e-4,'Native coordinate replay mismatch')
    names=('native',)+ARMS
    mse={k:squared_errors(f[[k+'_x',k+'_y']].to_numpy()-y) for k in names};late=f.frame_id.gt(10).to_numpy();d=f.player_role.eq('Defensive Coverage').to_numpy()
    masks=dict(all=np.ones(len(f),bool),defenders=d,receivers=~d,first_second=~late,after_one_second=late,late_defenders=late&d,late_receivers=late&~d)
    scores={k:dict(rows=int(v.sum()),rmse_yards={a:pooled_rmse(e[v]) for a,e in mse.items()}) for k,v in masks.items()}
    pairs={};allgame=pd.DataFrame(dict(game_id=f.game_id,rows=1,**mse)).groupby('game_id').sum()
    for i,a in enumerate(names):
        for b in names[:i]:
            iv=paired_game_bootstrap(mse[a],mse[b],f.game_id,resamples=2000,seed=0);diff=allgame[b]-allgame[a]
            pairs[a+'_vs_'+b]=dict(iv,wins=int(diff.gt(0).sum()),ties=int(diff.eq(0).sum()),losses=int(diff.lt(0).sum()))
    records=[];worst_mean=0.;points={a:f[[a+'_x',a+'_y']].to_numpy() for a in ARMS}
    for i,(key,rows) in enumerate(f.groupby(KEYS[:2],sort=False).indices.items()):
        h=int(f.frame_id.iloc[rows].max());n=len(rows);p=n//h
        require(n==p*h and np.array_equal(f.frame_id.to_numpy()[rows],np.tile(np.arange(1,h+1),p)),'Nonrectangular scene')
        target=(y[rows]-base[rows]).reshape(p,h,2);record=dict(game_id=key[0],play_id=key[1],rows=n,players=p)
        for a in names:
            if a=='native':
                prob=np.ones(1);atoms=np.zeros((p,1,h,2))
            else:
                prob=ps.loc[key,[f'{a}_{k}' for k in range(4)]].to_numpy(float)
                require(np.isfinite(prob).all() and prob.min()>0 and abs(prob.sum()-1)<1e-12,'Invalid scene probabilities')
                atoms=offsets[a][rows].reshape(p,h,4,2).transpose(0,2,1,3)
                mean=base[rows]+np.einsum('k,pkhd->phd',prob,atoms).reshape(-1,2)
                worst_mean=max(worst_mean,float(np.abs(mean-points[a][rows]).max()))
            joint,marginal,rec,sep=distribution(atoms,target,prob,i<8 and a!='native')
            record.update({a+'_joint':joint,a+'_player':marginal,a+'_recoupled':rec,a+'_separation':sep,
                           a+'_effective':np.exp(-(prob*np.log(prob)).sum()),a+'_largest':prob.max()})
        records.append(record)
    require(worst_mean<2e-12,'Point forecast differs from the expectation')
    scenes=pd.DataFrame(records);energy={};diagnostics={};multiscene=scenes.players.gt(1);energy_games={}
    allgame=allgame.rename(columns={k:k+'_sse' for k in names})
    for a in names:
        energy[a]={k:np.average(scenes[a+'_'+k],weights=scenes.rows) for k in ('joint','player')}
        diagnostics[a]=dict(mean_effective_components=scenes[a+'_effective'].mean(),min_effective_components=scenes[a+'_effective'].min(),
                            mean_largest_probability=scenes[a+'_largest'].mean(),fraction_largest_above_095=scenes[a+'_largest'].gt(.95).mean(),
                            mean_pair_distance_yards=scenes[a+'_separation'].mean(),min_pair_average_distance_yards=scenes[a+'_separation'].min())
    multi=scenes[multiscene];unique_scales={}
    for gname,tab in [('all',scenes),('multi',multi)]:
        cols=[a+'_'+k for a in names for k in ('joint','player','recoupled')];scaled=tab[cols].mul(tab.rows,axis=0)
        by=scaled.assign(rows=tab.rows,game_id=tab.game_id).groupby('game_id').sum();unique_scales[gname]=by
        if gname=='all': allgame=allgame.join(by.drop(columns='rows').add_prefix('energy_'))
        else: allgame=allgame.join(by.add_prefix('multi_'))
    energy_pairs={k:linear_comparison(unique_scales['all'],'joint_energy_'+k,'player_energy_'+k,'rows') for k in ('joint','player')}
    coupling_pairs={a:dict(shared_joint_yards=np.average(multi[a+'_joint'],weights=multi.rows),recoupled_joint_yards=np.average(multi[a+'_recoupled'],weights=multi.rows),
                           **linear_comparison(unique_scales['multi'],a+'_joint',a+'_recoupled','rows')) for a in ARMS}
    output.mkdir(parents=True,exist_ok=False);allgame.to_csv(output/'games.csv',float_format='%.17g');scenes.to_parquet(output/'scene_metrics.parquet',index=False)
    result=dict(protocol_sha256=PROTOCOL,fit=fit,seal=seal,raw_input_output_sha256=raw_hashes,scores=scores,paired_point_gains=pairs,energy_yards=energy,
                joint_vs_player_fit_energy_gains=energy_pairs,coupling_diagnostic=dict(plays=len(multi),rows=int(multi.rows.sum()),shared_vs_recoupled=coupling_pairs),
                mode_diagnostics=diagnostics,expected_point_max_difference_yards=worst_mean,original_champion_max_abs_difference_yards=native_error,
                games=len(allgame),plays=len(scenes),target_rmse_yards=.45,per_game_sha256=sha(output/'games.csv'),script_sha256=sha(Path(__file__)),
                dependencies={n:version(n) for n in ('torch','numpy','pandas','pyarrow')},python=sys.version.split()[0])
    write_json(output/'result.json',result);print(json.dumps(dict(all=scores['all'],energy=energy,paired_joint_vs_player=pairs['joint_energy_vs_player_energy'],coupling=coupling_pairs['joint_energy'])),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fit',type=Path,default=RUNTIME/'fit');p.add_argument('--release',type=Path,default=RUNTIME/'release');p.add_argument('--output',type=Path,default=RUNTIME/'evaluation');a=p.parse_args();run(a.fit,a.release,a.output)
