"""Check source geometry independently, then score the sealed, fixed half-Gaussian points."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from fit import ARMS, load, now
from prepare import HERE, KEY, PROTO, RECEIPTS, ROOT, check, dump, read, sha

GAUSSIAN_RELEASE='8702a217465b87b11c6af2e21cf60dd883b328b5e1b31cb30a2a016a1b61ce61'
GROUPS=('seed_0','seed_1','seed_2','three_seed_mean'); MIXTURES=('native',*ARMS)


def xy(frame,name):
    values=frame[[name+'_x',name+'_y']].to_numpy(dtype=float);check(np.isfinite(values).all(),'Nonfinite '+name);return values


def seal(root):
    gp=ROOT/'runtime/discovery_final_bound/replays/champion_gaussian/final_predictions.parquet'
    check(sha(gp)==GAUSSIAN_RELEASE and sha(HERE/'protocol.md')==PROTO,'Changed Gaussian or protocol')
    original=pd.read_parquet(gp,columns=KEY+['pred_x','pred_y']).sort_values(KEY,ignore_index=True);roster=original[KEY]
    check(len(roster)==62758 and not roster.duplicated(KEY).any(),'Wrong reference rows');points={};sources={};audits={}
    for seed in range(3):
        group=GROUPS[seed];supplier=ROOT/'runtime/role_energy_confirmation'/group;source=read(supplier/'receipt.json')
        check(sha(supplier/'receipt.json')==RECEIPTS[seed],'Changed role source');hashes=source['artifacts_sha256']
        for artifact in ('release/means.parquet','release/offsets.npz','release/probabilities.parquet','fit/player_energy.pt'):
            check(sha(supplier/artifact)==hashes[artifact], 'Changed frozen trajectory or source weight')
        identity=source['inputs'];check(all(sha(Path(identity[key]))==identity[key+'_sha256'] for key in ('role','moving')),'Changed source model')
        archive=pd.read_parquet(supplier/'release/means.parquet');check(archive[KEY].equals(roster),'Wrong archived path keys')
        old_prior=pd.read_parquet(supplier/'release/probabilities.parquet');aprior=roster.merge(old_prior,on=KEY[:2],validate='many_to_one')[[f'player_energy_{i}' for i in range(4)]].to_numpy()
        with np.load(supplier/'release/offsets.npz',allow_pickle=False) as store:atoms=store['player_energy']
        pack=load(root,seed,False);length=pack['length'];track=np.repeat(np.arange(len(length)),length);start=np.r_[0,length.cumsum()[:-1]]
        row_keys=np.column_stack((pack['keys'][track],1+np.arange(len(track))-start[track]));order=np.lexsort(row_keys.T[::-1])
        check(np.array_equal(row_keys[order],roster.to_numpy()),'Frozen geometry row order mismatch')
        geometry=dict(offset_yards=float(np.abs(atoms-pack['offset'][order]).max()),
                      native_logit_probability=float(np.abs(aprior-np.exp(pack['prior'][track][order])).max()),
                      corridor_yards=float(np.abs(xy(archive,'native')-pack['corridor'][order]).max()))
        native=xy(archive,'native')+np.einsum('nk,nkd->nd',aprior,atoms)
        check(np.abs(native-xy(archive,'player_energy')).max()<1e-10,'Archived native expectation differs')
        budget={};sources[group]=dict(upstream_receipt=RECEIPTS[seed],role=identity['role_sha256'],corridor=identity['moving_sha256'],
                                     energy=hashes['fit/player_energy.pt'],geometry=hashes['release/offsets.npz'])
        for arm in ARMS:
            dest=root/arm/group;fit=read(dest/'fit.json');receipt=read(dest/'seal.json');launch=read(root/arm/'launch.json')
            check(launch['protocol']==fit['protocol']==PROTO and launch['fit_code']==sha(HERE/'fit.py') and
                  launch['prepare_code']==sha(HERE/'prepare.py') and launch['manifest']==sha(root/'packed/manifest.json')
                  and sha(dest/'members.parquet')==receipt['forecasts_sha256'] and sha(dest/'weights.parquet')==receipt['weights_sha256']
                  and sha(dest/'head.pt')==fit['head_sha256'] and sha(dest/'fit.json')==receipt['fit_sha256'],'Changed fitted head or seal')
            budget[arm]={key:fit[key] for key in ('parameters','updates','initial_sha256','normalization_sha256','shuffle_sha256','training_frames','training_tracks')}
            prediction=pd.read_parquet(dest/'members.parquet');wf=pd.read_parquet(dest/'weights.parquet');check(roster.equals(prediction[KEY]),'Wrong member keys')
            check(len(wf)==5038 and not wf.duplicated(KEY[:3]).any(),'Wrong weight key')
            weights=roster.merge(wf,on=KEY[:3],how='left',validate='many_to_one')[[f'w{i}' for i in range(4)]].to_numpy()
            check(np.isfinite(weights).all() and weights.min()>=0 and np.max(abs(weights.sum(1)-1))<1e-12,'Invalid track weights')
            independent=xy(archive,'native')+np.einsum('nk,nkd->nd',weights,atoms)
            geometry[arm+'_reconstructed_yards']=float(np.abs(independent-xy(prediction,'adapted')).max())
            geometry[arm+'_untouched_yards']=float(np.abs(native-xy(prediction,'native')).max())
            geometry[arm+'_gaussian_yards']=float(np.abs(xy(original,'pred')-xy(prediction,'gaussian')).max())
            points[group+'_'+arm]=xy(prediction,'adapted')
            if group+'_native' in points:check(np.array_equal(points[group+'_native'],xy(prediction,'native')),'Native changed')
            points[group+'_native']=xy(prediction,'native')
            if 'gaussian' in points:check(np.array_equal(points['gaussian'],xy(prediction,'gaussian')),'Gaussian changed')
            points['gaussian']=xy(prediction,'gaussian');sources[group][arm]=dict(head=fit['head_sha256'],seal=sha(dest/'seal.json'))
        check(budget['direct']==budget['distilled'] and budget['direct']['updates']==1288,'Unmatched fits')
        check(geometry['native_logit_probability']<2e-6 and max(geometry.values())<.0002,'Frozen paths or mixture replay mismatch')
        audits[group]=dict(maximum_differences=geometry,budget=budget['direct'])
    for arm in MIXTURES:
        points['three_seed_mean_'+arm]=np.mean([points[group+'_'+arm] for group in GROUPS[:3]],axis=0)
        for group in GROUPS:points[group+'_pair_'+arm]=(points[group+'_'+arm]+points['gaussian'])*.5
    frame=roster.copy()
    for key,values in points.items():frame[[key+'_x',key+'_y']]=values
    path=root/'combined.parquet';check(not path.exists(),'Cannot reseal');frame.to_parquet(path,index=False)
    dump(root/'seal.json',dict(protocol=PROTO,code=sha(Path(__file__)),forecasts=sha(path),utc=now(),rows=len(frame),
         parents=sources,gaussian_release=GAUSSIAN_RELEASE,geometry_audit=audits))


def score(root):
    sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'research/role_priority')]
    from analyze_leading import paired_game_bootstrap, pooled_rmse, squared_errors
    from diagnostics_routing import SNAPSHOT, SNAPSHOT_HASH, checked_bytes, read_truth
    seal=read(root/'seal.json');path=root/'combined.parquet';check(sha(path)==seal['forecasts'] and
         seal['code']==sha(Path(__file__)) and seal['protocol']==PROTO,'Changed seal')
    frame=pd.read_parquet(path);truth,raw=read_truth(json.loads(checked_bytes(SNAPSHOT,SNAPSHOT_HASH)))
    check(truth[KEY].equals(frame[KEY]) and len(frame)==62758 and not frame.duplicated(KEY).any() and
          truth.groupby(KEY[:2]).ngroups==1559 and truth.game_id.nunique()==32,'Raw coverage differs')
    y=truth[['x','y']].to_numpy();scopes=dict(all=np.ones(len(truth),bool),week17=truth.week.eq(17),week18=truth.week.eq(18),
        receivers=truth.player_role.eq('Targeted Receiver'),defenders=truth.player_role.eq('Defensive Coverage'),
        late_defenders=truth.player_role.eq('Defensive Coverage')&truth.frame_id.gt(10));stats={};tables=[]
    for group in GROUPS:
        names=[prefix+arm for prefix in ('','pair_') for arm in MIXTURES];errors={name:squared_errors(xy(frame,group+'_'+name)-y) for name in names}
        errors['gaussian']=squared_errors(xy(frame,'gaussian')-y);stats[group]={}
        for scope,mask in scopes.items():
            game=truth.game_id[mask];sums=pd.DataFrame(dict(game_id=game.to_numpy(),rows=1,**{name:val[mask] for name,val in errors.items()})).groupby('game_id').sum()
            comparisons={};tables.append(sums.reset_index().assign(scope=scope,source=group))
            for prefix in ('','pair_'):
                for cand,ref in [('distilled','direct'),('distilled','native'),('direct','native')]:
                    first,second=prefix+cand,prefix+ref
                    comparisons[first+'_vs_'+second]=dict(**paired_game_bootstrap(errors[first][mask],errors[second][mask],game,2000,0),
                        wins=int((sums[first]<sums[second]).sum()),ties=int((sums[first]==sums[second]).sum()))
            stats[group][scope]=dict(rows=int(mask.sum()),games=len(sums),rmse_yards={key:pooled_rmse(val[mask]) for key,val in errors.items()},paired=comparisons)
    main=stats['seed_0']['all'];check(abs(main['rmse_yards']['pair_native']-.4706903013433474)<.000002 and
                                      abs(main['rmse_yards']['native']-.4729602025336786)<.000002,'Untouched seed-0 failed replay')
    dest=root/'score';dest.mkdir(exist_ok=False);games=dest/'games.csv';pd.concat(tables,ignore_index=True).to_csv(games,index=False,float_format='%.17g')
    advance=(main['paired']['pair_distilled_vs_pair_native']['improvement_yards']>=.005 and
             main['paired']['pair_distilled_vs_pair_direct']['ci95_low_yards']>0 and all(
             stats[group]['all']['paired']['pair_distilled_vs_pair_direct']['improvement_yards']>0 for group in GROUPS[1:3]))
    dump(dest/'result.json',dict(protocol=PROTO,seal_sha256=sha(root/'seal.json'),games_sha256=sha(games),utc=now(),source=sha(Path(__file__)),
         raw_sha256=raw,rows=62758,games=32,plays=1559,scores=stats,advance=advance,target_met=main['rmse_yards']['pair_distilled']<=.45))
    for group in GROUPS:print(group,stats[group]['all']['rmse_yards'],stats[group]['all']['paired']['pair_distilled_vs_pair_direct'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=('seal','score'));parser.add_argument('root',type=Path)
    args=parser.parse_args();(seal if args.action=='seal' else score)(args.root)
