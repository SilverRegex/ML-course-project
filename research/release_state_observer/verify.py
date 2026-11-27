"""Verify input ablations, the physical loss, state labeling, reload and whole-game intervals."""
import json
import numpy as np
import pandas as pd
import torch
from data import HERE,RUN,KEY,observer_features,state_targets,trajectories,check,sha,write
from model import Observer,clock,standardize,sufficient,predict


def synthetic_checks():
    rng=np.random.default_rng(917);n=6;h=13
    hist=rng.normal(size=(n,h,6));hist[:,:,2]=abs(hist[:,:,2]);latest=pd.DataFrame(dict(ball_land_x=50.,ball_land_y=10.,play_direction='right',player_role='Defensive Coverage',num_frames_output=21,frame_id=18),index=range(n))
    features,basis,*_=observer_features(hist,latest); altered=hist.copy();altered[...,2:]+=11
    changed,b2,*rest=observer_features(altered,latest);common,motion,acc=rest[-1]
    pd.testing.assert_frame_equal(features[common],changed[common]);np.testing.assert_equal(basis,b2)
    altered=hist.copy();altered[...,5]+=1.75;z=observer_features(altered,latest)[0];pd.testing.assert_frame_equal(features[common+motion],z[common+motion]);assert not z[acc].equals(features[acc]);assert (clock(np.zeros(1))==0).all()
    h=6;idx=np.repeat(np.arange(n),h);step=np.tile(np.arange(h),n);x=rng.normal(size=(n*h,2));y=rng.normal(size=x.shape);data=dict(base=x,basis=basis,index=idx,starts=np.arange(n)*h,step=step)
    g,c=sufficient(data,y);coef=rng.normal(size=(n,3,2));pred=np.einsum('nj,njk->nk',clock(.1*(step+1)),coef[idx]);world=np.einsum('ni,nij->nj',pred,basis[idx]);exact=np.square(x+world-y).sum()-np.square(x-y).sum();quadratic=(coef*(g.numpy()@coef-2*c.numpy())).sum();np.testing.assert_allclose(quadratic,exact,rtol=1e-6,atol=1e-5)
    # A real constant-velocity continuation has zero physical acceleration and turn, and is reliable.
    chord=np.array([[4.,0.]]);truth=np.column_stack((np.arange(1,7)*.4,np.zeros(6)));st=state_targets(dict(starts=np.array([0]),loc=np.zeros((1,2)),chord=chord,basis=np.eye(2)[None]),truth);np.testing.assert_allclose(st,[[0.,0.,1.]],atol=1e-12)


def verify():
    synthetic_checks();fits=json.loads((HERE/'fits.json').read_bytes());res=json.loads((HERE/'result.json').read_bytes());out=pd.read_parquet(RUN/'predictions.parquet');data=trajectories('validation');maxdiff=0.
    for name,receipt in fits['arms'].items():
        path=RUN/(name+'.pt');check(path,receipt['model_sha256']);s=torch.load(path,weights_only=True,map_location='cpu');m=Observer(len(s['mean']));m.load_state_dict(s['model']);m.eval();yp,_=predict(data,m,s['mean'].numpy(),s['std'].numpy(),s['last']);maxdiff=max(maxdiff,float(np.abs(yp-out[[name+'_x',name+'_y']].to_numpy()).max()))
    if maxdiff>1e-12:raise ValueError('Reloaded predictor differs')
    game=pd.read_csv(HERE/'games.csv',float_precision='round_trip');truth=res['scores']['all'];counts=game.rows.to_numpy();rng=np.random.default_rng(0);m=np.stack([np.bincount(row,minlength=len(counts)) for row in rng.integers(0,len(counts),size=(2000,len(counts)))])
    diffs=[];scores={}
    for name,val in truth['rmse_yards'].items():
        vals=game[name].to_numpy();diffs.append(abs(val-np.sqrt(vals.sum()/(2*counts.sum()))));scores[name]=np.sqrt(m@vals/(2*(m@counts)))
    for pair,val in truth['pairs'].items():
        a,b=pair.split('_vs_');diffs.extend(np.abs(np.quantile(scores[b]-scores[a],[.025,.975])-[val['ci95_low_yards'],val['ci95_high_yards']]))
    if max(diffs)>1e-12:raise ValueError('Whole-game replay differs')
    write(HERE/'verification.json',dict(perturbation_checks=['provider fields leave position covariates unchanged','scalar acceleration leaves motion-control covariates unchanged'],
        smooth_origin_zero=True,quadratic_and_direct_physical_loss_match=True,constant_velocity_states_checked=True,reload_max_yards=maxdiff,game_scores_and_intervals_max_difference_yards=max(diffs),
        result_sha256=sha(HERE/'result.json'),verification_source_sha256=sha(HERE/'verify.py')));print('State labeling, input perturbations, loss equivalence, checkpoint reload and six pooled intervals verified.')


if __name__=='__main__':verify()
