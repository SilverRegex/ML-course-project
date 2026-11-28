"""Restore only registered temporal tensors, seal raw-release forecasts, then score."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow.parquet
import torch

from train import CARDS, GAUSSIAN_SHA, HERE, PROTO, ROOT, check, downstream, dump, gaussian, identities, read, sha, tensor_hash
from research.role_corridor_energy import release_data as rd
from research.role_energy_serving.predictor import ENERGY_SHA, RoleEnergyPredictor
from research.seed_objective_ensemble.replay import seal
from research.role_priority.diagnostics_routing import SNAPSHOT, SNAPSHOT_HASH, checked_bytes, read_truth
from research.trajectory_verification import verify as independent
from analyze_leading import paired_game_bootstrap, pooled_rmse, squared_errors

ARCHIVE=ROOT/'runtime/objective_transport/forecasts.parquet'
ARCH_SHA='a295a3b87514472cefb42855a58a21281d817b34a15865930f0cc1bf23731f60'
MEMBERS=('original',*CARDS)
KEY=rd.KEYS


def receipts(root):
    arms={};shared=[]
    for name,card in CARDS.items():
        folder=root/name;launch=read(folder/'launch.json');pre=read(folder/'pretraining.json');fit=read(folder/'fit.json')
        check(launch['arm']==pre['arm']==fit['arm']==name and launch['protocol']==fit['protocol']==PROTO and
              launch['parent']==GAUSSIAN_SHA and launch['sources']==identities() and launch['card']==card and
              launch['pack_sha256']==sha(root/'pack/manifest.json') and pre['launch_sha256']==sha(folder/'launch.json') and
              fit['pretraining_sha256']==sha(folder/'pretraining.json') and sha(folder/'pretrained_stem.pt')==pre['checkpoint_sha256'] and
              fit['checkpoint_sha256']==sha(folder/'final_stem.pt') and launch['downstream']==fit['final_downstream'] and
              [row['updates'] for row in pre['passes']]==[258]*4 and [row['updates'] for row in fit['passes']]==[196]*2 and
              len({fit[key] for key in ('initial_temporal','transferred_temporal','final_temporal')})==3,'Invalid receipt: '+name)
        shared.append((launch['head_initial'],launch['teacher_sha256'],launch['downstream'],
                       [row['schedule_sha256'] for row in pre['passes']],[row['data_sha256'] for row in fit['passes']]))
        arms[name]=dict(fit_sha256=sha(folder/'fit.json'),stem_sha256=fit['checkpoint_sha256'],pretraining=pre['passes'],fine_tuning=fit['passes'],
                        pretrain_seconds=sum(row['seconds'] for row in pre['passes']),fine_seconds=sum(row['seconds'] for row in fit['passes']))
    check(shared[0]==shared[1]==shared[2],'Unmatched schedules, parent, predictor initialization, or fine-tuning data')
    return arms


@torch.inference_mode()
def batch(models,role,group,week):
    samples=[rd.serving.encode(play,role.corridor.norm) for _,_,play in group];observation={name:torch.cat([item[name] for item in samples]) for name in samples[0]}
    check((observation['static'][:,:,5]==-1).all(),'Not true release');means={arm:model(observation)['mean'].numpy() for arm,model in models.items()}
    integrated=rd.integrated_batch(role.corridor,group,week);length=torch.zeros((len(group),22),dtype=torch.long);features=torch.zeros((len(group),22,269))
    for index,record in enumerate(integrated):
        count=record.inputs.targets;features[index,:count]=torch.from_numpy(record.features);length[index,:count]=record.inputs.horizon
    paths,logits,_=role.energy(features,length);offset=rd.expectation(paths,logits).numpy();frames=[]
    for index,(game,play_id,play) in enumerate(group):
        count,steps=play.targets,play.horizon;sign=-1 if play.left else 1
        check((game,play_id)==(integrated[index].game,integrated[index].play),'Raw components out of alignment')
        values=dict(game_id=game,play_id=play_id,nfl_id=np.repeat(play.ids[:count],steps),frame_id=np.tile(np.arange(1,steps+1),count),
                    week=week,player_role=np.repeat(play.roles[:count],steps));fixed=integrated[index].native+sign*offset[index,:count,:steps]
        values['role_energy_x'],values['role_energy_y']=fixed.reshape(-1,2).T
        for arm,mean in means.items():
            physical=play.release[:count,None]+sign*(mean[index,:count,:steps].astype(float)*role.corridor.std+role.corridor.mean)
            values[arm+'_x'],values[arm+'_y']=physical.reshape(-1,2).T
            values['pair_'+arm+'_x'],values['pair_'+arm+'_y']=(.5*(physical+fixed)).reshape(-1,2).T
        frames.append(pd.DataFrame(values))
    return frames


def replay(root):
    start=time.monotonic();torch.set_num_threads(6);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    trained=receipts(root);parent,norm=gaussian();models={'original':parent};role=RoleEnergyPredictor();check(norm==role.corridor.norm,'Wrong normalization')
    for arm in CARDS:
        model=deepcopy(parent);path=root/arm/'final_stem.pt';model.sequence_stem.load_state_dict(rd.serving.load_pinned(path,trained[arm]['stem_sha256']),strict=True)
        rec=read(root/arm/'fit.json');check(tensor_hash(model.sequence_stem)==rec['final_temporal'] and downstream(model)==rec['final_downstream'], 'Incorrect deployed tensors');models[arm]=model
    roster,files=rd.roster('validation');sources=[f'data/raw/train/input_2023_w{week}.csv' for week in (17,18)]
    out=root/'replay';out.mkdir(exist_ok=False);source=sha(Path(__file__));tokens={name:files[name] for name in sources}
    dependencies={str(path.relative_to(ROOT)):sha(path) for path in (Path(rd.__file__),Path(rd.serving.__file__),ROOT/'research/role_energy_serving/predictor.py',
              ROOT/'research/joint_energy_decoder/scene.py',ROOT/'research/episodic_release_adapter/predict.py',ROOT/'research/flight_corridor/features.py')}
    abi=seal([ROOT/name for name in sources]+[out,Path(sys.base_prefix),ROOT/'.venv-neural',Path('/usr/lib'),Path('/usr/share/zoneinfo'),Path('/sys/devices/system/cpu'),Path('/proc/cpuinfo')]);denied=[]
    for path in [ROOT/f'data/raw/train/output_2023_w{week}.csv' for week in (17,18)]+[ARCHIVE,rd.ARCHIVE,ROOT/'data/cache/leading_reference/data.pkl']:
        try:
            with path.open('rb') as stream:stream.read(1)
        except PermissionError:denied.append(str(path.relative_to(ROOT)))
        else:raise RuntimeError('Unsealed replay: '+str(path))
    frames=[];plays=0
    for week,group in roster.groupby('week'):
        raw=rd.raw_table('input',week,group,files);chunk=[]
        for item in rd.observed_plays(raw,group):
            chunk.append(item)
            if len(chunk)==32:
                frames.extend(batch(models,role,chunk,week));plays+=32;chunk=[]
                if plays%256==0:print('Raw releases',plays,'/1559',flush=True)
        if chunk:frames.extend(batch(models,role,chunk,week));plays+=len(chunk)
        print('Week',week,'complete; total releases',plays,flush=True)
    table=pd.concat(frames,ignore_index=True).sort_values(KEY,ignore_index=True);path=out/'points.parquet'
    check((len(table),plays,table.game_id.nunique())==(62758,1559,32) and not table.duplicated(KEY).any() and
          np.isfinite(table.select_dtypes('number').to_numpy()).all(),'Invalid raw forecasts');table.to_parquet(path,index=False)
    dump(out/'seal.json',dict(protocol=PROTO,source=source,dependencies=dependencies,trained=trained,parent=GAUSSIAN_SHA,
            role=rd.serving.ROLE_SHA,corridor=rd.serving.HEAD_SHA,energy=ENERGY_SHA,landlock_abi=abi,denied=denied,
            raw_sha256=tokens,points_sha256=sha(path),rows=len(table),plays=plays,games=32,seconds=time.monotonic()-start))


def xy(frame,name):return frame[[name+'_x',name+'_y']].to_numpy()


def sources(root):
    receipt=read(root/'replay/seal.json');path=root/'replay/points.parquet'
    check(receipt['protocol']==PROTO and receipt['source']==sha(Path(__file__)) and all(sha(ROOT/name)==value for name,value in receipt['dependencies'].items()) and
          receipt['points_sha256']==sha(path) and receipt['trained']==receipts(root) and len(receipt['denied'])==5 and receipt['landlock_abi']>0 and sha(ARCHIVE)==ARCH_SHA,'Changed replay')
    table=pd.read_parquet(path);original=pd.read_parquet(ARCHIVE);check(original[KEY].equals(table[KEY]),'Changed archived requests')
    diff={name:float(np.max(np.abs(xy(table,name)-xy(original,old)))) for name,old in [('original','gaussian'),('role_energy','integrated'),('pair_original','direct_mean')]}
    check(max(diff.values())<.0002 and all(np.array_equal(xy(table,'pair_'+name),.5*(xy(table,name)+xy(table,'role_energy'))) for name in MEMBERS),'Baseline parity or fixed blend failed')
    return table,diff


def score(root):
    table,parity=sources(root);truth,raw=read_truth(json.loads(checked_bytes(SNAPSHOT,SNAPSHOT_HASH)))
    check(table[KEY+['week','player_role']].equals(truth[KEY+['week','player_role']]),'Raw keys, week, role differ')
    names=['role_energy',*MEMBERS,*['pair_'+name for name in MEMBERS]];errors={name:squared_errors(xy(table,name)-truth[['x','y']].to_numpy()) for name in names}
    scopes=dict(all=np.ones(len(table),bool),week17=table.week.eq(17),week18=table.week.eq(18),late_defenders=table.player_role.eq('Defensive Coverage')&table.frame_id.gt(10))
    stats={};tables=[]
    for scope,mask in scopes.items():
        group=table.game_id[mask].to_numpy();game=pd.DataFrame(dict(game_id=group,rows=1,**{name:val[mask] for name,val in errors.items()})).groupby('game_id').sum();tables.append(game.reset_index().assign(scope=scope))
        comparisons={}
        for prefix in ('','pair_'):
            for arm,baseline in [('latent','coordinate'),('latent','native'),('latent','original'),('coordinate','original'),('native','original')]:
                first,second=prefix+arm,prefix+baseline;comparisons[first+'_vs_'+second]=dict(**paired_game_bootstrap(errors[first][mask],errors[second][mask],group,2000,0),wins=int((game[first]<game[second]).sum()))
        stats[scope]=dict(rows=int(mask.sum()),games=len(game),rmse={name:pooled_rmse(val[mask]) for name,val in errors.items()},pairs=comparisons)
    whole=stats['all'];pairs=whole['pairs'];check(abs(whole['rmse']['pair_original']-.4706903013433474)<=.000002,'Wrong parent pair')
    gain=pairs['pair_latent_vs_pair_original']['improvement_yards'];gate=pairs['pair_latent_vs_pair_coordinate']['ci95_low_yards']>0 and pairs['pair_latent_vs_pair_native']['improvement_yards']>0 and gain>0
    out=root/'scored';out.mkdir(exist_ok=False);pd.concat(tables).to_csv(out/'games.csv',index=False,float_format='%.17g')
    dump(out/'result.json',dict(protocol=PROTO,seal_sha256=sha(root/'replay/seal.json'),archive_sha256=ARCH_SHA,raw=raw,
         baseline_parity=parity,scores=stats,games_sha256=sha(out/'games.csv'),transfer_supported=gate,practical_gain=gain>=.005,
         absolute_target=whole['rmse']['pair_latent']<=.45));print(json.dumps(whole,indent=2),flush=True);verify(root)


def verify(root):
    def evidence(_):
        table,_=sources(root);dest=root/'scored';result=read(dest/'result.json')
        check(result['games_sha256']==sha(dest/'games.csv') and result['seal_sha256']==sha(root/'replay/seal.json'),'Scores changed')
        return table,result['scores'],pd.read_csv(dest/'games.csv'),sha(dest/'result.json')
    with patch.object(independent,'predictions',evidence):record=independent.verify('latent_suffix_pretrain')
    loc=root/'verification.json';record['independent_source_sha256']=sha(Path(independent.__file__))
    if loc.exists():check(read(loc)==record,'Verification changed')
    else:dump(loc,record)
    print(record,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['replay','score','verify']);parser.add_argument('root',type=Path);args=parser.parse_args()
    check(args.root.resolve().is_relative_to(HERE) and os.environ.get('CUDA_VISIBLE_DEVICES')=='','Local CPU replay/verification required')
    {'replay':replay,'score':score,'verify':verify}[args.action](args.root)
