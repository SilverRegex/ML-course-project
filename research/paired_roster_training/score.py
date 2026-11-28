"""Seal release-only predictions from serialized heads, then evaluate original raw keys."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from prepare import HERE, ROOT, KEY, check, dump, read, sha
from research.paired_roster_training.fit import ARMS, PROTO, Head, digest, load, now, rows, time_basis

ARCHIVE='a295a3b87514472cefb42855a58a21281d817b34a15865930f0cc1bf23731f60'
NAMES=('gaussian','untouched',*ARMS,'pair_untouched','pair_motion_norm','pair_full_gram')


def xy(frame,key):return frame[[key+'_x',key+'_y']].to_numpy(dtype='float64')


@torch.inference_mode()
def seal(root):
    torch.set_num_threads(1);data=load(root,False);length=data['horizon'];track,step=rows(length);keys=np.column_stack((data['keys'][track],step+1))
    point=dict(gaussian=data['gaussian'],untouched=data['energy']);head_hash={};matched=[];assertion_error={}
    for arm in ARMS:
        dest=root/arm;fit=read(dest/'fit.json');launch=read(dest/'launch.json');head_hash[arm]=sha(dest/'head.pt')
        check(sha(dest/'launch.json')==fit['launch'] and fit['head']==head_hash[arm] and launch['arm']==arm and launch['protocol']==PROTO and
            launch['fit_source']==sha(HERE/'fit.py') and launch['manifest']==sha(root/'packed/manifest.json') and fit['updates']==784,'Wrong fit identity')
        matched.append([launch[key] for key in ('parameters','initial','norm','budget')]+[fit['order']]);saved=torch.load(dest/'head.pt',map_location='cpu',weights_only=True)
        check(saved['protocol']==PROTO and saved['arm']==arm and digest([saved['mean'].numpy(),saved['scale'].numpy()])==launch['norm'],'Mismatched normalization')
        head=Head().eval();head.load_state_dict(saved['state']);feat=(torch.from_numpy(data['features'])-saved['mean'])/saved['scale'];basis=torch.from_numpy(time_basis(length))
        delta=head(feat,basis).numpy()[track,step]*data['sign'][track,None];point[arm]=point['untouched']+delta
        check(np.isfinite(delta).all() and np.all(np.abs(delta)<=(step[:,None]+1)/10+1e-6) and np.max(np.abs(delta))>.001,'Incorrect role-member correction units')
    check(matched[0]==matched[1],'Fit budgets, normalization, initialization, or permutation differed')
    for name in ('untouched',*ARMS):point['pair_'+name]=(point['gaussian']+point[name])*.5
    frame=pd.DataFrame(keys,columns=KEY);check(len(frame)==62758 and not frame.duplicated(KEY).any(),'Wrong release keys')
    for name,values in point.items():frame[[name+'_x',name+'_y']]=values
    frame=frame.sort_values(KEY,ignore_index=True);archive=ROOT/'runtime/objective_transport/forecasts.parquet';check(sha(archive)==ARCHIVE,'Wrong reference')
    baseline=pd.read_parquet(archive,columns=KEY+['gaussian_x','gaussian_y','integrated_x','integrated_y','direct_mean_x','direct_mean_y']).sort_values(KEY,ignore_index=True)
    check(frame[KEY].equals(baseline[KEY]),'Mismatch with independently served reference keys')
    for proposed,reference in [('gaussian','gaussian'),('untouched','integrated'),('pair_untouched','direct_mean')]:
        assertion_error[proposed]=float(np.abs(xy(frame,proposed)-xy(baseline,reference)).max())
    check(max(assertion_error.values())<.0002,'Wrong physical parent');path=root/'forecasts.parquet';check(not path.exists(),'Cannot reseal');frame.to_parquet(path,index=False)
    dump(root/'seal.json',dict(utc=now(),protocol=PROTO,code=sha(HERE/'score.py'),heads=head_hash,forecasts=sha(path),pinned_parent=ARCHIVE,
        max_parent_difference_yards=assertion_error,rows=len(frame),games=frame.game_id.nunique(),plays=frame.groupby(KEY[:2]).ngroups,tracks=len(length)))
    print('Sealed forecasts after equal-budget checks; maximum reference coordinate error:',assertion_error,flush=True)


def score(root):
    sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'research/role_priority')]
    from analyze_leading import paired_game_bootstrap,pooled_rmse,squared_errors
    from diagnostics_routing import SNAPSHOT,SNAPSHOT_HASH,checked_bytes,read_truth
    seal=read(root/'seal.json');check(seal['protocol']==PROTO==sha(HERE/'protocol.md') and seal['forecasts']==sha(root/'forecasts.parquet') and
                                     seal['code']==sha(HERE/'score.py'),'Changed sealed evidence')
    frame=pd.read_parquet(root/'forecasts.parquet');truth,raw=read_truth(json.loads(checked_bytes(SNAPSHOT,SNAPSHOT_HASH)))
    check(truth[KEY].equals(frame[KEY]) and not truth.duplicated(KEY).any() and (len(frame),truth.groupby(KEY[:2]).ngroups,truth.game_id.nunique())==(62758,1559,32),'Raw key mismatch')
    nplayers=truth.groupby(KEY[:2]).nfl_id.transform('nunique');masks=dict(all=np.ones(len(frame),bool),week17=truth.week==17,week18=truth.week==18,
        receivers=truth.player_role=='Targeted Receiver',defenders=truth.player_role=='Defensive Coverage',late_defenders=(truth.player_role=='Defensive Coverage')&(truth.frame_id>10),
        single_request=nplayers==1,multi_request=nplayers>1);label=truth[['x','y']].to_numpy();errors={name:squared_errors(xy(frame,name)-label) for name in NAMES};stats={};tables=[]
    for scope,ok in masks.items():
        ok=np.asarray(ok);game=truth.game_id[ok];sums=pd.DataFrame(dict(game_id=game.to_numpy(),rows=1,**{name:err[ok] for name,err in errors.items()})).groupby('game_id').sum()
        if not ok.any():stats[scope]=dict(rows=0,games=0);continue
        comparisons={};tables.append(sums.reset_index().assign(scope=scope))
        for prefix in ('pair_',''):
            for candidate,reference in [('full_gram','motion_norm'),('full_gram','untouched'),('motion_norm','untouched')]:
                first,second=prefix+candidate,prefix+reference;comparisons[first+'_vs_'+second]=dict(**paired_game_bootstrap(errors[first][ok],errors[second][ok],game,2000,0),
                    wins=int((sums[first]<sums[second]).sum()),ties=int((sums[first]==sums[second]).sum()))
        stats[scope]=dict(rows=int(ok.sum()),plays=truth.loc[ok,KEY[:2]].drop_duplicates().shape[0],games=len(sums),rmse_yards={name:pooled_rmse(error[ok]) for name,error in errors.items()},paired=comparisons)
    main=stats['all'];check(abs(main['rmse_yards']['pair_untouched']-.4706903013433474)<.000002 and abs(main['rmse_yards']['untouched']-.4729602025336786)<.000002,'Parent RMSE mismatch')
    dest=root/'score';dest.mkdir(exist_ok=False);csv=dest/'games.csv';pd.concat(tables,ignore_index=True).to_csv(csv,index=False,float_format='%.17g')
    advance=main['paired']['pair_full_gram_vs_pair_untouched']['improvement_yards']>=.005 and main['paired']['pair_full_gram_vs_pair_motion_norm']['ci95_low_yards']>0
    dump(dest/'result.json',dict(protocol=PROTO,utc=now(),seal=sha(root/'seal.json'),games_sha256=sha(csv),raw_sha256=raw,scores=stats,advance=advance,target_met=main['rmse_yards']['pair_full_gram']<=.45))
    print(json.dumps(main,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=('seal','score'));parser.add_argument('root',type=Path);args=parser.parse_args();(seal if args.action=='seal' else score)(args.root)
