"""Offline checks of physical units, causal source targets, serving and game uncertainty."""
import gzip
import json
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import torch

from acquire import HERE, ROOT, RUN, sha, write
from data import KEY, OFFSETS, load_cache, local_motion, require, resample25, scene_example
from fit import enc, forecasts, head, stats


def physical_checks():
    # A player running at 4 yd/s east should cover 0.4 yd every resampled tick.
    raw=np.zeros((4,61,2),dtype=np.float64)
    raw[:,:,0]=np.arange(61)[None,:]*(4*.9144/25)
    raw[:,:,1]=np.array([0.,1.,3.,6.])[:,None]*.9144
    hist=resample25(raw,25,np.arange(-10,1));future=resample25(raw,25,OFFSETS)
    np.testing.assert_allclose(np.diff(hist[:,:,0],axis=1),.4,atol=1e-14)
    np.testing.assert_allclose(hist[:,-1,1],[0.,1.,3.,6.],atol=1e-14)
    x,y=scene_example(hist,future);np.testing.assert_allclose(y,0.,atol=1e-13)
    np.testing.assert_array_equal(scene_example(hist,future+12.)[0],x)
    np.testing.assert_allclose(x[0,31:33],[0.,.1],atol=1e-7)
    np.testing.assert_allclose(x[0,54:56],[0.,.3],atol=1e-7)
    np.testing.assert_allclose(x[0,77:79],[0.,.6],atol=1e-7)
    bad=hist.copy();bad[1,-2,0]=np.nan
    after,basis,_,good=local_motion(bad)
    np.testing.assert_equal(good,[True,False,True,True]);np.testing.assert_allclose(after[0,31:33],[0.,.3],atol=1e-7)
    assert after[0,-1]==0 and np.isfinite(basis[good]).all()


def source_overlap():
    supp=ROOT/'runtime/cross_sport_motion/two_minute_tracks.xml.gz';info=json.loads((ROOT/'research/cross_sport_motion/sample_receipt.json').read_bytes())
    require(supp,info['gzip_sha256']);source=json.loads((HERE/'source.json').read_bytes());derived=RUN/'soccer_25hz.npz';require(derived,source['derived_sha256'])
    nrows=0
    with np.load(derived) as z, gzip.open(supp) as f:
        for block in ET.parse(f).getroot():
            rec,=[s for s in source['blocks'] if s['section']=='firstHalf' and s['person']==block.get('PersonId') and s['team']==block.get('TeamId')]
            key=rec['key'];ns=np.array([int(r.get('N')) for r in block]);idx=np.searchsorted(z[key+'_n'],ns)
            xy=np.array([[float(r.get('X')),float(r.get('Y'))] for r in block],dtype=np.float32)
            np.testing.assert_array_equal(z[key+'_n'][idx],ns);np.testing.assert_array_equal(z[key+'_xy'][idx],xy);nrows+=len(ns)
    assert nrows==69000
    return nrows


def serving(cache,frame):
    # Build the complete release inputs from observations, public request keys,
    # known durations and the original champion proposals. No NFL target rows.
    by_play={k:g for k,g in frame.groupby(KEY[:2],sort=False)}; histories=[];contexts=[];bases=[];steps=[];signs=[];lengths=[];keyparts=[];baseline=[]
    for row in cache['validation'].itertuples(index=False):
        item=cache['data'][row.game_play_id];info=item['i_info_df'];perm=np.argsort(info.nfl_id.astype(int).to_numpy(),kind='stable');info=info.iloc[perm]
        xy=item['i_data'][perm,:,:2];length=xy.shape[1];sl=np.arange(length-11,length);x,b,_,valid=local_motion(xy[:,sl.clip(0)],sl>=0);assert valid.all()
        request=by_play[int(row.game_id),int(row.play_id)];base=request[['champion_x','champion_y']].to_numpy();raw=request[KEY].to_numpy()
        # Raw pass direction is stored in the independently verified original archive.
        sign=request.attack_sign.iat[0]; assert request.attack_sign.nunique()==1
        for j,player in enumerate(info.itertuples(index=False)):
            if not player.player_to_predict:continue
            choose=raw[:,2]==int(player.nfl_id);n=choose.sum();pred=base[choose];keys=raw[choose];np.testing.assert_array_equal(keys[:,3],np.arange(1,n+1))
            pos=xy[j,-1].astype(float);anchor=pos if sign>0 else np.array([120.,53.3])-pos
            ctx=np.r_[float(player.player_role=='Defensive Coverage'),n/48.,b[j]@(item['ball_land_xy']-pos),
                      np.concatenate([b[j]@((pred[t]-anchor)*sign) for t in [0,(n-1)//2,-1]])]
            histories.append(x[j]);contexts.append(ctx);bases.append(b[j]);steps.extend(keys[:,3]);lengths.append(n);signs.extend([sign]*n);keyparts.append(keys);baseline.append(pred)
    data=dict(x=np.stack(histories),ctx=np.stack(contexts),basis=np.stack(bases).astype(float),index=np.repeat(np.arange(len(lengths)),lengths),step=np.array(steps),sign=np.array(signs),base=np.concatenate(baseline))
    idx=pd.MultiIndex.from_arrays(np.concatenate(keyparts).T,names=KEY);aligned=frame.set_index(KEY).loc[idx];receipts=json.loads((HERE/'fits.json').read_bytes());errors={}
    for arm in ('nfl_only','transfer'):
        path=RUN/(arm+'.pt');require(path,receipts['arms'][arm]['model_sha256']);saved=torch.load(path,map_location='cpu',weights_only=True)
        e=enc(saved['input_width']);e.load_state_dict(saved['encoder']);e.eval();m=head();m.load_state_dict(saved['head']);m.eval();pred=forecasts(data,m,e,saved['mu'],saved['sd'])
        errors[arm]=float(np.abs(pred-aligned[[arm+'_x',arm+'_y']].to_numpy()).max());assert errors[arm]<1e-6
    return errors


def verify():
    torch.set_num_threads(1);physical_checks();n=source_overlap();cache=load_cache();f=pd.read_parquet(RUN/'forecasts.parquet');p=ROOT/'runtime/discovery_slices/champion_temporal_huber/evaluation/final_predictions.parquet'
    ref=pd.read_parquet(p,columns=KEY+['play_direction']);ref[KEY]=ref[KEY].astype('int64');ref['attack_sign']=ref.play_direction.map({'left':-1,'right':1});assert ref.attack_sign.notna().all()
    f=f.merge(ref[KEY+['attack_sign']],on=KEY,validate='one_to_one').sort_values(KEY).reset_index(drop=True);maxerr=serving(cache,f)
    result=json.loads((HERE/'result.json').read_bytes());s=result['scores']['all'];groups=pd.read_csv(HERE/'games.csv',float_precision='round_trip');assert len(groups)==32 and groups.rows.sum()==62758
    counts=groups.rows.to_numpy();draw=np.random.default_rng(0).integers(0,len(counts),(2000,len(counts)));mult=np.array([np.bincount(row,minlength=len(counts)) for row in draw]);rm={};diff=[]
    for arm in ('nfl_only','transfer','champion'):
        ss=groups[arm].to_numpy();rm[arm]=np.sqrt((mult@ss)/(2*(mult@counts)));diff.append(abs(float(np.sqrt(ss.sum()/(2*counts.sum())))-s['rmse_yards'][arm]))
    for pair,val in s['pairs'].items():
        a,b=pair.split('_vs_');diff.extend(np.abs(np.quantile(rm[b]-rm[a],[.025,.975])-[val['ci95_low_yards'],val['ci95_high_yards']]))
    assert max(diff)<1e-12
    write(HERE/'verification.json',dict(verified_25hz_player_or_ball_frame_rows_against_independent_same_match_sample=n,analytic_25hz_metres_to_10hz_yards=True,
             future_perturbation_leaves_causal_features_identical=True,nearest_neighbor_and_gap_mask_checks=True,release_only_inference_rows=len(f),
             maximum_model_replay_difference_yards=maxerr,pooled_score_or_game_interval_max_discrepancy_yards=max(diff),result_sha256=sha(HERE/'result.json'),verification_source_sha256=sha(HERE/'verify.py')))
    print('Independent resampling, observed track, release-only inference and whole-game checks passed.',maxerr,flush=True)


if __name__=='__main__':verify()
