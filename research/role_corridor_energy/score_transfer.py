"""Compare point means and marginal energy after verifying the sealed native forecast."""
import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from release_data import ARCHIVE,ARCHIVE_SHA,ARMS,HERE,KEYS,PROTOCOL,ROOT,RUNTIME,configure,objective,require,sha,write_json
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'research/role_priority')]
from analyze_leading import paired_game_bootstrap,pooled_rmse,squared_errors
from diagnostics_routing import SNAPSHOT,SNAPSHOT_HASH,checked_bytes,read_truth


def content(values,dtype):return hashlib.sha256(np.ascontiguousarray(values,dtype=dtype).tobytes()).hexdigest()


def marginal_energy(f,y,native,offsets,probabilities):
    tracks=f[f.frame_id.eq(1)].reset_index(drop=True);h=tracks.horizon.to_numpy();idx=np.repeat(np.arange(len(h)),h);t=f.frame_id.to_numpy()-1
    require(np.array_equal(f[KEYS[:3]],tracks[KEYS[:3]].to_numpy()[idx]) and np.array_equal(t,np.arange(len(f))-np.repeat(h.cumsum()-h,h)), 'Misordered player-frame requests')
    pindex=pd.MultiIndex.from_frame(tracks[KEYS[:2]]);track_probs=probabilities.reindex(pindex);require(track_probs.notna().all().all(),'Missing probabilities')
    game=pd.DataFrame(dict(game_id=tracks.game_id,rows=h));diagnostics={};max_delta=0.
    for arm in ('native',)+ARMS:
        if arm=='native':
            w=np.ones((len(tracks),1));coords=native[:,None,:]
        else:
            d=offsets[arm];w=track_probs[[f'{arm}_{k}' for k in range(4)]].to_numpy();coords=native[:,None,:]+d
            probs=probabilities[[f'{arm}_{k}' for k in range(4)]].to_numpy();require(np.all(probs>0) and np.allclose(probs.sum(1),1.,rtol=0,atol=1e-12),'Invalid mode weights')
            delta=np.abs(native+np.sum(w[idx,:,None]*d,axis=1)-f[[arm+'_x',arm+'_y']].to_numpy()).max();max_delta=max(max_delta,float(delta))
            diagnostics[arm]=dict(mean_effective_components=float(np.exp(-(probs*np.log(probs)).sum(1)).mean()),min_effective_components=float(np.exp(-(probs*np.log(probs)).sum(1)).min()),
                                  max_largest_probability=float(probs.max()),near_single_scenes=int(np.count_nonzero(probs.max(1)>.95)))
        per_track=np.zeros(len(tracks));distances=[]
        for k in range(w.shape[1]):
            error=np.sum((coords[:,k]-y)**2,axis=1);per_track+=w[:,k]*np.sqrt(np.bincount(idx,error)/(2*h))
            for j in range(k):
                sep=np.sqrt(np.bincount(idx,((coords[:,k]-coords[:,j])**2).sum(1))/(2*h));per_track-=w[:,k]*w[:,j]*sep;distances.append(sep)
        game[arm]=h*per_track
        if distances:
            diagnostics[arm]['minimum_track_pair_separation_yards']=float(np.min(distances));diagnostics[arm]['mean_track_pair_separation_yards']=float(np.mean(distances))
            # Cross-check the separate physical-coordinate accumulation against the original score for real tracks.
            for i in (0,len(h)//2,len(h)-1):
                tr=idx==i;atoms=torch.from_numpy(coords[tr].transpose(1,0,2)[None,:,None]);target=torch.from_numpy(y[tr][None,None]);mask=torch.ones(target.shape[:-1],dtype=torch.bool)
                val=objective('player_energy',atoms,torch.from_numpy(np.log(w[i:i+1])),target,mask).item();np.testing.assert_allclose(val,per_track[i],rtol=0,atol=1e-12)
    require(max_delta<2e-12,'Sealed point estimate differs from the weighted paths')
    return game.groupby('game_id').sum(),diagnostics,max_delta


def evaluate(fit_dir,release,output):
    configure();sealed=json.loads((release/'sealed.json').read_bytes());fit=json.loads((fit_dir/'fit.json').read_bytes())
    require(sha(fit_dir/'fit.json')==sealed['fit_sha256'] and sealed['protocol_sha256']==fit['protocol_sha256']==PROTOCOL and all(sha(release/n)==v for n,v in sealed['hashes'].items()),'Fit or sealed forecasts changed')
    f=pd.read_parquet(release/'means.parquet');ps=pd.read_parquet(release/'probabilities.parquet').set_index(KEYS[:2],verify_integrity=True)
    with np.load(release/'offsets.npz') as src: offsets={a:src[a].astype(float) for a in ARMS}
    truth,raw_hashes=read_truth(json.loads(checked_bytes(SNAPSHOT,SNAPSHOT_HASH)));meta=KEYS+['week','player_role','play_direction']
    require(truth[meta].equals(f[meta]) and len(f)==62758,'Raw development keys or role/direction mismatch')
    require(sha(ARCHIVE)==ARCHIVE_SHA and sha(ROOT/'research/role_corridor/result.json')=='82e43868d034d6a61986c94523ef88dff2ed59af3c811ecb20b6c0204059b88d','Original integrated artifact changed')
    cols=KEYS+['week','horizon','player_role'];old=pd.read_parquet(ARCHIVE,columns=cols+['moving_x','moving_y']).sort_values(KEYS,ignore_index=True)
    require(old[cols].equals(f[cols]),'Archived native keys or request descriptors differ')
    xy=f[['native_x','native_y']].to_numpy();archive=old[['moving_x','moving_y']].to_numpy();raw=truth[['x','y']].to_numpy();names=('native',)+ARMS
    err={a:squared_errors(f[[a+'_x',a+'_y']].to_numpy()-raw) for a in names};arch_score=pooled_rmse(squared_errors(archive-raw));native_score=pooled_rmse(err['native'])
    bit_equal=np.ascontiguousarray(xy).view('uint64')==np.ascontiguousarray(archive).view('uint64')
    parity=dict(archive_sha256=ARCHIVE_SHA,keys_sha256=content(f[KEYS],'<i8'),archive_xy_sha256=content(archive,'<f8'),replay_xy_sha256=content(xy,'<f8'),
                coordinate_count=xy.size,coordinates_bitwise_equal=int(bit_equal.sum()),all_raw_and_archive_keys_exact=True,archive_score_yards=arch_score,replay_score_yards=native_score,
                max_coordinate_delta_yards=float(abs(xy-archive).max()),rmse_delta_yards=native_score-arch_score,coordinate_tolerance_yards=.0002,rmse_tolerance_yards=.000002)
    require(parity['max_coordinate_delta_yards']<=.0002 and abs(parity['rmse_delta_yards'])<=.000002 and abs(arch_score-.47462162481402564)<=1e-12,'Integrated baseline parity failed')
    defender=f.player_role.eq('Defensive Coverage').to_numpy();late=f.frame_id.gt(10).to_numpy();long=f.horizon.ge(15).to_numpy()
    masks=dict(all=np.ones(len(f),bool),week17=f.week.eq(17).to_numpy(),week18=f.week.eq(18).to_numpy(),defenders=defender,receivers=~defender,
               late_defenders=defender&late,long_request_defenders=defender&long,late_long_request_defenders=defender&late&long)
    scores={};pairs={};game_rows=[]
    for label,m in masks.items():
        scores[label]=dict(rows=int(m.sum()),rmse_yards={n:pooled_rmse(e[m]) for n,e in err.items()})
        games=f.game_id.to_numpy()[m];g=pd.DataFrame(dict(game_id=games,rows=1,**{n:v[m] for n,v in err.items()})).groupby('game_id').sum();pairs[label]={}
        for a,b in [('player_energy','native'),('player_energy','mean_mse'),('mean_mse','native')]:
            boot=paired_game_bootstrap(err[a][m],err[b][m],games,resamples=2000,seed=0);diff=g[b]-g[a]
            pairs[label][a+'_vs_'+b]=dict(boot,wins=int(diff.gt(0).sum()),ties=int(diff.eq(0).sum()),losses=int(diff.lt(0).sum()))
        game_rows.append(g.rename(columns={n:n+'_sse' for n in names}).assign(subset=label).reset_index())
    energy,diagnostics,expected_delta=marginal_energy(f,raw,xy,offsets,ps);energy_scores={n:float(energy[n].sum()/energy.rows.sum()) for n in names}
    draws=np.random.default_rng(0).integers(0,len(energy),(2000,len(energy)));den=energy.rows.to_numpy()[draws].sum(1);energy_pairs={}
    for a,b in [('player_energy','mean_mse'),('player_energy','native'),('mean_mse','native')]:
        gain=(energy[b]-energy[a]).to_numpy();energy_pairs[a+'_vs_'+b]=dict(gain_yards=float(gain.sum()/energy.rows.sum()),ci95_yards=np.quantile(gain[draws].sum(1)/den,[.025,.975]).tolist(),wins=int((gain>0).sum()))
    output.mkdir(parents=True,exist_ok=False);pd.concat(game_rows).to_csv(output/'point_games.csv',index=False,float_format='%.17g');energy.to_csv(output/'energy_games.csv',float_format='%.17g')
    result=dict(protocol_sha256=PROTOCOL,training=fit,seal=sealed,parity=parity,raw_sha256=raw_hashes,scores=scores,paired_point_gains=pairs,
                per_player_energy_yards=energy_scores,paired_energy_gains=energy_pairs,mode_diagnostics=diagnostics,maximum_expectation_delta_yards=expected_delta,
                games=len(energy),plays=len(ps),goal_yards=.45,score_source_sha256=sha(Path(__file__)),point_game_sha256=sha(output/'point_games.csv'),
                energy_game_sha256=sha(output/'energy_games.csv'),software={k:version(k) for k in ('torch','numpy','pandas','pyarrow')},python=sys.version.split()[0])
    write_json(output/'result.json',result);print(json.dumps(dict(all=scores['all'],paired=pairs['all'],parity=parity,energy=energy_scores)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fit',type=Path,default=RUNTIME/'fit');p.add_argument('--release',type=Path,default=RUNTIME/'release');p.add_argument('--output',type=Path,default=RUNTIME/'evaluation');q=p.parse_args();evaluate(q.fit,q.release,q.output)
