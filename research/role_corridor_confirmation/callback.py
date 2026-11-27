"""One CPU analysis for a completed seed, with atomic publication and verified replay inputs."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import fcntl
import gc
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
import pandas as pd
import torch

from identity import ARMS, CACHE, COMMIT, FILES, HERE, NORM, OUT, ROOT, SPLIT, artifacts, load, require, sha
sys.path.insert(0,str(ROOT/'research/role_corridor'))
import proposals as replay
import transplant as original
from analyze_leading import KEYS, normalize_keys, paired_game_bootstrap, pooled_rmse, squared_errors

RECIPE='f03146e81d6311caac6df50250ee3d3871e529b6bfd8b3a1755d0731e8c66f85'
PINNED={
    'research/role_corridor/protocol.md':RECIPE,
    'research/role_corridor/proposals.py':'c36eea15a03eeff7cc7fae7de02fa9b68821e6c46d227101a49966b37288fdbb',
    'research/role_corridor/transplant.py':'20c863f5c23da773496ef0856c080660bd570154379c752905d2a915c4b339f0',
    'research/flight_corridor/features.py':'274eeb13c8e563d7ac8d26fdfcfe0c75866395b1c932839067dc114afc03fe0c',
    'research/flight_corridor/run.py':'739c801ae93ef9a922f1aaf163f08672e81332474a08021742db619f29a7d4ac',
    'research/origin_innovation/extract.py':'0e7640bdcfcd5df5d8d9b446db8ed85db044a3ee93b7668b58beae74ae2c5f6f',
    'research/role_corridor/result.json':'82e43868d034d6a61986c94523ef88dff2ed59af3c811ecb20b6c0204059b88d',
    'runtime/origin_innovation/extraction/manifest.json':'827e5006dcfe18f3bbcf87be9d5400348dc351722a22762c1d5dee22f40364ef',
}


def write(path,obj):path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')


def verified(seed,arm,files):
    for k,(_,h) in FILES.items():require(sha(files[k])==files[h],f'{arm}: {k} checksum differs')
    ck=torch.load(files['checkpoint'],map_location='cpu',weights_only=True);ev=load(files['evaluation']);c=ck['conditions'];args=c['arguments']
    model,controls,loss=ARMS[arm]
    expected=dict(model=model,controls=controls,epoch=120,model_kind='ema',selection='fixed_final_pass')
    require(all(ck[k]==v==ev[k] for k,v in expected.items()) and ev['seed']==args['seed']==seed and args['loss']==loss and
            not args.get('true_release_after_pass') and ev['preflight'] is False and ck['hidden_dim']==256 and args['epochs']==120,
            f'{arm}: fixed-pass identity differs')
    require(ev['checkpoint_sha256']==files['checkpoint_sha256'] and ev['prediction_sha256']==files['prediction_sha256'] and
            ev['source_training_state_sha256']==ck['source_training_state_sha256'] and ev['training_commit']==c['git_commit'] and
            (seed==0 or ev['training_commit']==COMMIT) and ev['recorded_final_rmse_yards']==ck['rmse_yards'] and
            ev['run_split_sha256']==SPLIT and ev['cache_sha256']==c['cache_sha256']==CACHE and
            ev['normalization_contract_sha256']==c['normalization']['contract_sha256']==NORM and ev['raw_target_rows']==62758 and
            ev['evaluation_backend']=='cpu' and ev['batch_size']==64 and ev['validation_plays']==1559 and
            (seed==0 or ev['replay_rmse_yards']==files['ready_rmse']), f'{arm}: replay/receipt binding differs')
    deps=['src/nfl_champion.py','src/nfl_reference_predict.py','scripts/fit_leading_normalization.py']
    if arm!='champion_huber':deps+=['src/nfl_role_decomposition.py','src/nfl_champion_context.py','src/nfl_exploration_common.py']
    require(all(sha(ROOT/k)==c['source_sha256'][k] for k in deps),'Inference source differs from export')
    return ck,ev


def init_worker(path):
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    ck=torch.load(path,map_location='cpu',weights_only=True)
    cls=replay.origins.ChampionModel if ck['model']=='champion' else replay.RoleDecompositionModel
    replay.MODEL=cls(hidden_dim=ck['hidden_dim'],**ck['controls']).eval().requires_grad_(False)
    replay.MODEL.load_state_dict(ck['state_dict'],strict=True)
    replay.ENCODER=replay.origins.SourceEncoder(ck['conditions']['normalization'])


def regenerate(arm,path,cache,observations,manifest,folder,dev_base):
    report={}
    with ProcessPoolExecutor(6,mp_context=mp.get_context('spawn'),initializer=init_worker,initargs=(path,)) as pool:
        for split,name in [('training','train'),('validation','dev')]:
            roster=cache[split];tasks=[]
            for week,group in roster.groupby('week'):
                tasks.append(pool.submit(replay.week_rows,int(week),group,{k:observations[k] for k in group.game_play_id},
                                         manifest['raw_sha256'][f'input_2023_w{week:02d}.csv']))
            frames=[t.result() for t in as_completed(tasks)]
            f=normalize_keys(pd.concat(frames,ignore_index=True),arm+' '+name);p=folder/f'{name}_features.parquet';f.to_parquet(p,index=False)
            report[name]=dict(rows=len(f),plays=len(roster),games=f.game_id.nunique(),sha256=sha(p))
            if name=='dev':
                check_keys(f,dev_base);diff=float(np.abs(f[['pred_x','pred_y']].to_numpy()-dev_base[['pred_x','pred_y']].to_numpy()).max())
                require(diff<=2e-4,'Regenerated proposals differ from fixed replay');report[name]['max_coordinate_difference_yards']=diff
            print(f'{arm} {name}: {len(f)} release proposal rows',flush=True)
    return report


def check_keys(a,b):require(a[KEYS].equals(b[KEYS]),'Incomplete raw key alignment')


def corrections(arm,folder,manifest,proposal):
    c=original.corridor;features=original.corridor_features;features.EXTRACT=folder;c.OUT=folder;c.PROTOCOL=RECIPE
    m=deepcopy(manifest)
    for name in ('train','dev'):m['artifacts'][f'{name}_features.parquet']=proposal[name]['sha256']
    s=features.load_split('train',m);y=c.labels(s,'train',m);fit={a:c.fit(s,y,a) for a in ('static','moving')}
    old=load(ROOT/'research/role_corridor/result.json')['fit']
    require(all(v[k]==old[a][k] for a,v in fit.items() for k in ('updates','permutation_sha256','inputs','parameters')),'Changed recipe/exposure')
    del s,y;gc.collect()
    s=features.load_split('dev',m);base=s.rows[['pred_x','pred_y']].to_numpy();rx=s.rows.player_role.eq('Targeted Receiver').to_numpy()[:,None]
    f=s.rows[KEYS+['week','horizon','player_role']].copy()
    def assign(a,xy):f[[a+'_x',a+'_y']]=xy
    is_role=arm=='role_specialized'
    assign('role' if is_role else 'original_champion',base)
    for a in ('static','moving'):
        xy,_=c.predict(s,a);again,_=c.predict(s,a);require(np.array_equal(again,xy),'Correction reload differed')
        assign(a if is_role else 'original_'+a,xy)
        if is_role:
            assign(a+'_receiver_only',np.where(rx,xy,base));assign(a+'_defender_only',np.where(rx,base,xy))
    return f,fit,m,s


def fixture_parity(f,report,folder):
    ref=load(ROOT/'research/role_corridor/result.json');p=ROOT/'research/role_corridor/forecasts.parquet'
    require(sha(p)==ref['predictions_sha256'],'Seed-zero saved forecasts differ')
    saved=pd.read_parquet(p);check_keys(f,saved)
    for c in saved:np.testing.assert_array_equal(f[c],saved[c])
    for a,d in ref['full_scores'].items():
        for k,v in d.items():np.testing.assert_allclose(report['full_scores'][a][k],v,rtol=0,atol=1e-12)
    for k,d in ref['paired'].items():
        for field,v in d.items():np.testing.assert_allclose(report['paired'][k][field],v,rtol=0,atol=1e-12)
    for arm,refdir in [('role_specialized',ROOT/'research/role_corridor'),('champion_huber',ROOT/'runtime/flight_corridor')]:
        for name in ['static','moving']:
            def weights(p):return torch.load(p,map_location='cpu',weights_only=True)['state_dict']
            actual=weights(folder/arm/f'{name}.pt');expected=weights(refdir/f'{name}.pt')
            require(actual.keys()==expected.keys() and all(torch.equal(v,expected[k]) for k,v in actual.items()),'Seed-zero fitted tensor mismatch')
    return dict(forecast_columns_bitwise_equal=list(saved),paired_comparisons_replayed=len(ref['paired']),
                both_backbones_and_four_fitted_heads_exact=True,reference_result_sha256=sha(ROOT/'research/role_corridor/result.json'))


def calculate(seed,inputs,folder):
    start=time.monotonic();torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    require(all(sha(ROOT/k)==v for k,v in PINNED.items()),'Pinned seed-zero recipe/source changed')
    src=artifacts(seed,inputs);evals={};refs={};fit={};props={};table=None
    for a,files in src.items():
        ck,evals[a]=verified(seed,a,files)
        if a=='role_specialized':
            cache,_=replay.load_inputs(replay.origins.CACHE,ck['conditions'],replay.origins.norm)
            observations={k:replay.origins.observation_fields(v) for k,v in cache.pop('data').items()}
        refs[a]=normalize_keys(pd.read_parquet(files['predictions']),a+' producer replay')
    del ck
    manifest=load(ROOT/'runtime/origin_innovation/extraction/manifest.json');keys=KEYS+['week','horizon','player_role']
    # Refit the matched original-Huber comparator on its own same-seed proposals as in seed zero.
    for a in ['role_specialized','champion_huber']:
        sub=folder/a;sub.mkdir();props[a]=regenerate(a,src[a]['checkpoint'],cache,observations,manifest,sub,refs[a])
        frame,fit[a],m,s=corrections(a,sub,manifest,props[a]);
        if table is None:table=frame
        else:
            require(table[keys].equals(frame[keys]),'Backbone proposal cohorts differ')
            table=pd.concat([table,frame.drop(columns=keys)],axis=1)
        print(a,'both fitted corrections reloaded',flush=True)
    shared=refs['role_shared'];check_keys(table,shared);table[['shared_x','shared_y']]=shared[['pred_x','pred_y']].to_numpy()
    path=folder/'forecasts.parquet';table.to_parquet(path,index=False);require(pd.read_parquet(path).equals(table),'Forecast publication differs')
    y=original.corridor.labels(s,'dev',m);scores,paired,games,slices=original.score(table,y)
    shared_e=squared_errors(table[['shared_x','shared_y']].to_numpy()-y);games['shared']=pd.Series(shared_e,index=table.index).groupby([table.game_id,table.week]).sum()
    scores['shared']={'all':pooled_rmse(shared_e)}
    for a in ['role','static','moving','original_champion']:
        e=squared_errors(table[[a+'_x',a+'_y']].to_numpy()-y);d=games.shared-games[a]
        paired[a+'_vs_shared']=dict(paired_game_bootstrap(e,shared_e,table.game_id,2000,0),wins=int((d>0).sum()),
                                   ties=int((d==0).sum()),losses=int((d<0).sum()))
    for a,name in [('role_specialized','role'),('champion_huber','original_champion'),('role_shared','shared')]:
        check_keys(table,refs[a]);require(np.array_equal(refs[a][['x','y']],y) and
              abs(scores[name]['all']-evals[a]['replay_rmse_yards'])<=2e-6,'Raw labels or fixed checkpoint score mismatch')
    games.to_csv(folder/'games.csv',float_format='%.17g')
    report=dict(seed=seed,recipe_sha256=RECIPE,inputs={a:{k:v for k,v in d.items() if k.endswith('sha256')} for a,d in src.items()},
                producer_ready_sha256=sha(inputs/'ready.json') if seed else None, raw_keys=len(y),games=len(games),
                full_scores=scores,paired=paired,slice_rows=slices,proposals=props,fit=fit,
                passes_preregistered_screen=paired['moving_vs_static']['ci95_low_yards']>0 and paired['moving_vs_role']['improvement_yards']>=.005,
                meets_point45=scores['moving']['all']<=.45,raw_target_sha256=evals['role_specialized']['raw_target_sha256'],
                pinned_sources=PINNED,callback_sha256=sha(Path(__file__)),wall_seconds=time.monotonic()-start)
    if seed==0:report['seed0_parity']=fixture_parity(table,report,folder)
    report['artifact_hashes']={str(p.relative_to(folder)):sha(p) for p in folder.rglob('*') if p.is_file()}
    write(folder/'result.json',report)


def complete(seed,inputs,folder):
    if not folder.exists():return False
    r=load(folder/'result.json');require(r['seed']==seed and r['recipe_sha256']==RECIPE and
            (not seed or r['producer_ready_sha256']==sha(inputs/'ready.json')) and
            all(sha(folder/k)==h for k,h in r['artifact_hashes'].items()),'Completed analysis differs from published identity')
    return True


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seed',type=int,choices=(0,1,2),required=True)
    p.add_argument('--inputs',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    folder=a.output or OUT/f'seed_{a.seed}';inputs=a.inputs or OUT/'inputs'/f'seed_{a.seed}'
    require(folder.resolve().is_relative_to(OUT),'Output must be inside the owned runtime');folder.parent.mkdir(parents=True,exist_ok=True)
    with (folder.parent/(folder.name+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not complete(a.seed,inputs,folder):
            with TemporaryDirectory(dir=folder.parent,prefix=f'.{folder.name}-') as tmp:
                stage=Path(tmp)/'complete';stage.mkdir();calculate(a.seed,inputs,stage);stage.rename(folder)
    print('Verified published result',folder/'result.json',flush=True)
