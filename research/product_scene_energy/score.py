"""Verify sealed means and atom laws, then score and bootstrap by complete game."""
import sys
import time
from itertools import combinations

import numpy as np
import pandas as pd
import torch
from study import ARMS,HERE,KEYS,OUT,PROTOCOL,ROOT,UP,read,require,setup,sha,write_json
from product import product_energy
from release_data import ARCHIVE,ARCHIVE_SHA
from research.joint_energy_decoder.scene import objective
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'research/role_priority')]
from analyze_leading import paired_game_bootstrap,pooled_rmse,squared_errors
from diagnostics_routing import SNAPSHOT,SNAPSHOT_HASH,checked_bytes,read_truth

NAMES=('native',*ARMS)
LAWS=('marginal','synchronized','product')
PUBLISHED_SEAL='30f8507cfcdc3ac2294c6a6881787efab5704d298e99d43146237f9f7adfe41b'


def energy_pair(g, first, second):
    draws=np.random.default_rng(0).integers(0,len(g),(2000,len(g)))
    gain=(g[second]-g[first]).to_numpy(); n=g.rows.to_numpy(); boot=gain[draws].sum(1)/n[draws].sum(1)
    return dict(gain_yards=float(gain.sum()/n.sum()),ci95_yards=np.percentile(boot,[2.5,97.5]).tolist(),wins=int((gain>0).sum()),ties=int((gain==0).sum()),games=len(g))


@torch.inference_mode()
def distribution(frame, raw, base, offsets, probs):
    records=[]; diagnostics={}; max_mean_error=0.
    for arm in ARMS:
        w=probs[[f'{arm}_{k}' for k in range(4)]].to_numpy(); require((w>0).all() and np.isfinite(w).all() and abs(w.sum(1)-1).max()<1e-12,'Invalid probabilities')
        entropy=-(w*np.log(w)).sum(1);diagnostics[arm]=dict(mean_entropy_nats=float(entropy.mean()),mean_effective_modes=float(np.exp(entropy).mean()),minimum_effective_modes=float(np.exp(entropy).min()),scenes_max_probability_over_095=int((w.max(1)>.95).sum()))
    for (game,play),idx in frame.groupby(KEYS[:2],sort=False).indices.items():
        h=int(frame.horizon.iat[idx[0]]);p=len(idx)//h
        require(len(idx)==p*h and np.all(frame.frame_id.to_numpy()[idx].reshape(p,h)==np.arange(1,h+1)) and np.all(frame.horizon.to_numpy()[idx]==h),'Invalid scene layout')
        residual=raw[idx]-base[idx];y=torch.from_numpy(residual.reshape(1,p,h,2));mask=torch.ones(1,p,h,dtype=torch.bool)
        item=dict(game_id=game,play_id=play,rows=len(idx),players=p,horizon=h)
        flat=residual.reshape(p,-1); item['native_marginal']=float(np.linalg.norm(flat,axis=1).mean()/np.sqrt(2*h));item['native_product']=item['native_synchronized']=float(np.linalg.norm(flat)/np.sqrt(2*len(idx)))
        for arm in ARMS:
            w=probs.loc[(game,play),[f'{arm}_{k}' for k in range(4)]].to_numpy(dtype=np.float64)
            d=offsets[arm][idx].astype('float64');mean=base[idx]+np.einsum('k,rkd->rd',w,d)
            max_mean_error=max(max_mean_error,float(abs(mean-frame[[arm+'_x',arm+'_y']].to_numpy()[idx]).max()))
            x=torch.from_numpy(d.reshape(p,h,4,2).transpose(2,0,1,3)[None]);l=torch.from_numpy(np.log(w)[None]);
            item[arm+'_marginal']=float(objective('player_energy',x,l,y,mask));item[arm+'_synchronized']=float(objective('joint_energy',x,l,y,mask));item[arm+'_product']=float(product_energy(x,l,y,mask))
        records.append(item)
    require(max_mean_error<2e-12,'Weighted expectations differ from sealed points')
    per_scene=pd.DataFrame(records);cols=[a+'_'+law for a in NAMES for law in LAWS]; g=per_scene[cols].mul(per_scene.rows,axis=0).assign(game_id=per_scene.game_id,rows=per_scene.rows).groupby('game_id').sum()
    scores={arm:{law:float(g[arm+'_'+law].sum()/g.rows.sum()) for law in LAWS} for arm in NAMES}
    comparisons={}
    for law in LAWS:
        for ref in ('joint_energy','player_energy','native'):
            comparisons['product_energy_vs_'+ref+'__'+law]=energy_pair(g,'product_energy_'+law,ref+'_'+law)
    for arm in ARMS:comparisons[arm+'__recouple_to_product']=energy_pair(g,arm+'_product',arm+'_synchronized')
    comparisons['product_native_law_vs_synchronized_native_law']=energy_pair(g,'product_energy_product','joint_energy_synchronized')
    return scores,comparisons,g,per_scene,diagnostics,max_mean_error


def run():
    setup();start=time.monotonic();release=OUT/'release'; seal=read(release/'seal.json');fit=read(OUT/'fit/fit.json'); require(sha(OUT/'fit/fit.json')==seal['fit_sha256'] and seal['protocol_sha256']==PROTOCOL,'Wrong final fit binding')
    require(all(sha(release/n)==v for n,v in seal['hashes'].items()),'Sealed artifact changed')
    earlier=OUT/'provisional/release/seal.json';require(not earlier.exists() or seal['hashes']==read(earlier)['hashes'],'Final replay differs from provisional predictions')
    frame=pd.read_parquet(release/'means.parquet'); probs=pd.read_parquet(release/'probabilities.parquet').set_index(KEYS[:2],verify_integrity=True)
    with np.load(release/'offsets.npz') as z:offsets={a:z[a] for a in ARMS}
    truth,raw_hash=read_truth(read_truth_snapshot());meta=KEYS+['week','player_role','play_direction'];require(truth[meta].equals(frame[meta]) and (len(frame),len(probs),frame.game_id.nunique())==(62758,1559,32),'Raw cohort differs')
    require(sha(ARCHIVE)==ARCHIVE_SHA and sha(UP/'means.parquet')==PUBLISHED_SEAL,'Prior reference changed')
    old=pd.read_parquet(UP/'means.parquet');cols=meta+['horizon','native_x','native_y','player_energy_x','player_energy_y'];pd.testing.assert_frame_equal(frame[cols],old[cols],check_exact=True)
    ps=pd.read_parquet(ROOT/'runtime/role_corridor_energy/release/probabilities.parquet').set_index(KEYS[:2]);wc=[f'player_energy_{k}' for k in range(4)];pd.testing.assert_frame_equal(probs[wc],ps[wc],check_exact=True)
    with np.load(ROOT/'runtime/role_corridor_energy/release/offsets.npz') as z:np.testing.assert_array_equal(offsets['player_energy'],z['player_energy'])
    arch=pd.read_parquet(ARCHIVE).sort_values(KEYS,ignore_index=True);require(arch[KEYS+['horizon','player_role']].equals(frame[KEYS+['horizon','player_role']]),'Archived native keys differ')
    base=frame[['native_x','native_y']].to_numpy();raw=truth[['x','y']].to_numpy();parity=float(abs(base-arch[['moving_x','moving_y']].to_numpy()).max());require(parity<=.0002,'Native proposal mismatch')
    errors={a:squared_errors(frame[[a+'_x',a+'_y']].to_numpy()-raw) for a in NAMES};d=frame.player_role.eq('Defensive Coverage');late=frame.frame_id>10;long=frame.horizon>=15
    masks=dict(all=np.ones(len(frame),bool),week17=frame.week==17,week18=frame.week==18,receivers=~d,defenders=d,late_defenders=d&late,long_request_defenders=d&long,late_long_request_defenders=d&late&long)
    pairs=[('product_energy','joint_energy'),('product_energy','player_energy'),('product_energy','native'),('joint_energy','player_energy'),('player_energy','native'),('joint_energy','native')]
    point={};paired={};tables=[]
    for scope,mask in masks.items():
        games=frame.game_id[mask].to_numpy(); e={a:v[mask] for a,v in errors.items()};g=pd.DataFrame(e).assign(rows=1,game_id=games).groupby('game_id').sum();tables.append(g.assign(subset=scope).reset_index());point[scope]=dict(rows=int(mask.sum()),games=len(g),rmse_yards={a:pooled_rmse(v) for a,v in e.items()});paired[scope]={}
        for a,b in pairs:
            val=paired_game_bootstrap(e[a],e[b],games,2000,0);diff=g[b]-g[a];val.update(wins=int((diff>0).sum()),ties=int((diff==0).sum()),losses=int((diff<0).sum()));paired[scope][a+'_vs_'+b]=val
    print('Point comparison:',point['all'],paired['all']['product_energy_vs_joint_energy'],flush=True)
    scores,epairs,eg,scene,diag,delta=distribution(frame,raw,base,offsets,probs)
    require(abs(scores['player_energy']['marginal']-read(UP/'result.json')['per_player_energy_yards']['player_energy'])<1e-12,'Published marginal score mismatch')
    pd.concat(tables).to_csv(HERE/'point_games.csv',index=False,float_format='%.17g');eg.to_csv(HERE/'energy_games.csv',float_format='%.17g');scene.to_parquet(OUT/'scene_energy.parquet',index=False)
    result=dict(protocol_sha256=PROTOCOL,product_source_sha256=sha(HERE/'product.py'),fit_manifest_sha256=seal['fit_sha256'],seal_sha256=sha(release/'seal.json'),forecast_hashes=seal['hashes'],raw_source_sha256=raw_hash,
       final_seal_matches_provisional=earlier.exists(),rows=len(frame),games=len(eg),plays=len(probs),tracks=len(frame[KEYS[:3]].drop_duplicates()),expected_coordinate_max_delta=delta,
       published_marginal_weights_means_atoms_probs_exact=True,archived_native_max_abs_yards=parity,point_scores=point,paired_point_gains=paired,energy_scores=scores,paired_energy_gains=epairs,
       diagnostics=diag,absolute_045={a:point['all']['rmse_yards'][a]<=.45 for a in NAMES},score_seconds=time.monotonic()-start,
       source_sha256=sha(HERE/'score.py'),point_game_sha256=sha(HERE/'point_games.csv'),energy_game_sha256=sha(HERE/'energy_games.csv'),per_scene_sha256=sha(OUT/'scene_energy.parquet'))
    write_json(HERE/'result.json',result);print('Energy scores:',scores,flush=True)


def read_truth_snapshot():return __import__('json').loads(checked_bytes(SNAPSHOT,SNAPSHOT_HASH))
if __name__=='__main__':run()
