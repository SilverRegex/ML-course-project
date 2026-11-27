"""Score the sealed forecasts and reproduce the pilot's predeclared point and distribution checks."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import torch
from common import ROOT, HERE, ENERGY, OUT, PROTO, read, require, sha, verify_code, write
sys.path.insert(0,str(ENERGY))
import score_transfer as pilot
from research.role_corridor_energy.verify import check as independent_check

ARMS=('native','mean_mse','player_energy')
PAIRS=(('player_energy','native'),('player_energy','mean_mse'),('mean_mse','native'))


def compare_tree(a,b):
    if isinstance(b,dict):
        require(a.keys()==b.keys(),'Different parity metric names')
        for k in b:compare_tree(a[k],b[k])
    else:np.testing.assert_allclose(a,b,atol=1e-12,rtol=0)


def fixture(run,report,reference):
    old=ROOT/'runtime/role_corridor_energy'
    for arm in ARMS[1:]:
        p=old/'fit'/f'{arm}.pt'
        require(sha(p)==reference['training']['fits'][arm]['checkpoint_sha256'],'Fixture weights changed')
        prev=torch.load(p,map_location='cpu',weights_only=True)['state_dict']
        now=torch.load(run/'fit'/p.name,map_location='cpu',weights_only=True)['state_dict']
        require(prev.keys()==now.keys() and all(torch.equal(v,now[k]) and v.dtype==now[k].dtype for k,v in prev.items()),'Seed-0 refit tensors differ: '+arm)
    require(report['seal']['hashes']==reference['seal']['hashes'],'Seed-0 sealed output bytes differ')
    for k in ('scores','paired_point_gains','per_player_energy_yards','paired_energy_gains'):
        compare_tree(report[k],reference[k])
    return dict(both_state_dicts_exact=True,all_sealed_prediction_files_exact=True,metric_absolute_tolerance_yards=1e-12,
                paired_point_intervals=24,paired_marginal_energy_intervals=3)


def score(run):
    verify_code();pilot.configure()
    b=read(run/'inputs.json');fit=read(run/'fit/fit.json');seal=read(run/'release/sealed.json');ref=read(ENERGY/'result.json')
    require((fit['role_sha256'],fit['corridor_sha256'],fit['protocol_sha256'])==(b['role_sha256'],b['moving_sha256'],ref['protocol_sha256']), 'Head fit identity differs')
    require(seal['fit_sha256']==sha(run/'fit/fit.json') and all(sha(run/'release'/n)==h for n,h in seal['hashes'].items()),'Sealed files differ')
    for k in ('files_sha256','weeks','plays','games','tracks','rows'):
        require(fit['training'][k]==ref['training']['training'][k], 'Training population differs: '+k)
    for arm in ARMS[1:]:
        r=fit['fits'][arm]; require(all(r[k]==ref['training']['fits'][arm][k] for k in ('initial_sha256','shuffle_sha256','updates','parameters')) and sha(run/'fit'/f'{arm}.pt')==r['checkpoint_sha256'], 'Wrong fit: '+arm)
    f=pd.read_parquet(run/'release/means.parquet');truth,raw_hashes=pilot.read_truth(json.loads(pilot.checked_bytes(pilot.SNAPSHOT,pilot.SNAPSHOT_HASH)))
    meta=pilot.KEYS+['week','player_role','play_direction'];require(f[meta].equals(truth[meta]),'Forecasts differ from exact raw rows')
    archive=Path(b['archive']);require(sha(archive)==b['archive_sha256'],'Corridor reference changed')
    cols=pilot.KEYS+['week','horizon','player_role'];old=pd.read_parquet(archive,columns=cols+['moving_x','moving_y']).sort_values(pilot.KEYS,ignore_index=True)
    require(old[cols].equals(f[cols]),'Corridor request keys differ');raw=truth[['x','y']].to_numpy();native=f[['native_x','native_y']].to_numpy();arch=old[['moving_x','moving_y']].to_numpy()
    err={n:pilot.squared_errors(f[[n+'_x',n+'_y']].to_numpy()-raw) for n in ARMS}
    old_rmse=pilot.pooled_rmse(pilot.squared_errors(arch-raw));max_diff=float(np.abs(native-arch).max());rmse_diff=pilot.pooled_rmse(err['native'])-old_rmse
    require(max_diff<=.0002 and abs(rmse_diff)<=.000002 and abs(old_rmse-b['native_rmse'])<=1e-12,'Same-seed native comparator failed parity')
    defender=f.player_role.eq('Defensive Coverage').to_numpy();late=f.frame_id.gt(10).to_numpy();long=f.horizon.ge(15).to_numpy()
    masks=dict(all=np.ones(len(f),bool),week17=f.week.eq(17).to_numpy(),week18=f.week.eq(18).to_numpy(),defenders=defender,receivers=~defender,
               late_defenders=defender&late,long_request_defenders=defender&long,late_long_request_defenders=defender&late&long)
    scores={};pairs={};rows=[]
    for subset,m in masks.items():
        games=f.game_id.to_numpy()[m];group=pd.DataFrame(dict(game_id=games,rows=1,**{n:err[n][m] for n in ARMS})).groupby('game_id').sum()
        scores[subset]=dict(rows=int(m.sum()),rmse_yards={n:pilot.pooled_rmse(err[n][m]) for n in ARMS});pairs[subset]={}
        for a,c in PAIRS:
            diff=group[c]-group[a];pairs[subset][a+'_vs_'+c]=dict(pilot.paired_game_bootstrap(err[a][m],err[c][m],games,2000,0),wins=int(diff.gt(0).sum()),ties=int(diff.eq(0).sum()),losses=int(diff.lt(0).sum()))
        rows.append(group.rename(columns={n:n+'_sse' for n in ARMS}).assign(subset=subset).reset_index())
    probs=pd.read_parquet(run/'release/probabilities.parquet').set_index(pilot.KEYS[:2],verify_integrity=True)
    with np.load(run/'release/offsets.npz') as z: offsets={n:z[n].astype(float) for n in ARMS[1:]}
    energy,diagnostics,delta=pilot.marginal_energy(f,raw,native,offsets,probs); draws=np.random.default_rng(0).integers(0,len(energy),(2000,len(energy)))
    den=energy.rows.to_numpy()[draws].sum(1); ep={}
    for a,c in PAIRS:
        diff=(energy[c]-energy[a]).to_numpy(); ep[a+'_vs_'+c]=dict(gain_yards=float(diff.sum()/energy.rows.sum()),ci95_yards=np.quantile(diff[draws].sum(1)/den,[.025,.975]).tolist(),wins=int((diff>0).sum()))
    out=run/'evaluation';out.mkdir(exist_ok=False);energy.to_csv(out/'energy_games.csv',float_format='%.17g');pd.concat(rows).to_csv(out/'point_games.csv',index=False,float_format='%.17g')
    r=dict(seed=b['seed'],protocol_sha256=PROTO,inputs=b,training=fit,seal=seal,scores=scores,paired_point_gains=pairs,raw_sha256=raw_hashes,
           per_player_energy_yards={n:float(energy[n].sum()/energy.rows.sum()) for n in ARMS},paired_energy_gains=ep,mode_diagnostics=diagnostics,
           maximum_expectation_delta_yards=delta,native_max_coordinate_delta_yards=max_diff,native_rmse_delta_yards=rmse_diff,
           meets_absolute_goal=scores['all']['rmse_yards']['player_energy']<=.45,positive_against_both=all(pairs['all']['player_energy_vs_'+n]['improvement_yards']>0 for n in ('native','mean_mse')))
    if b['seed']==0:r['fixture_parity']=fixture(run,r,ref)
    write(out/'result.json',r,once=True);independent_check(run)
    print('Verified',b['seed'],scores['all'],flush=True)

if __name__=='__main__':score(Path(sys.argv[1]))
