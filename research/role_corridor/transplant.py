"""Fit the registered flight correction unchanged to the two regenerated role-proposal tables."""
import gc
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

from proposals import HERE, ROOT, OUT, PAIR, PROTOCOL, require, sha, sources

ORIGINAL=ROOT/'research/flight_corridor'
sys.path.insert(0,str(ORIGINAL))
import features as corridor_features
import run as corridor
from analyze_leading import paired_game_bootstrap, pooled_rmse, squared_errors


def score(table,y):
    masks={'all':np.ones(len(table),bool),'week17':table.week.eq(17),'week18':table.week.eq(18),
           'receiver':table.player_role.eq('Targeted Receiver'),'defender':table.player_role.eq('Defensive Coverage'),
           'late_defender':table.player_role.eq('Defensive Coverage')&table.frame_id.gt(10),
           'frames_1_to_10':table.frame_id.le(10),'frames_11plus':table.frame_id.gt(10),'long_flight':table.horizon.ge(15)}
    names=['role','static','moving','static_receiver_only','static_defender_only','moving_receiver_only','moving_defender_only',
           'original_champion','original_moving','original_static']
    e={a:squared_errors(table[[a+'_x',a+'_y']].to_numpy()-y) for a in names}
    scores={a:{k:pooled_rmse(err[m]) for k,m in masks.items()} for a,err in e.items()}
    games=pd.DataFrame(dict(game_id=table.game_id,week=table.week,rows=1,**e)).groupby(['game_id','week']).sum()
    pairs=[('moving','static'),('moving','role'),('static','role'),('moving','original_moving'),('static','original_static'),
           ('moving','original_champion'),('role','original_champion'),('role','original_moving'),('original_moving','original_static')]
    for label in ['receiver_only','defender_only']:
        pairs.extend([(f'moving_{label}','role'),(f'static_{label}','role'),(f'moving_{label}',f'static_{label}')])
    paired={}
    for a,b in pairs:
        dif=games[b]-games[a]
        paired[f'{a}_vs_{b}']=dict(paired_game_bootstrap(e[a],e[b],table.game_id,2000,0),
                                   wins=int((dif>0).sum()),ties=int((dif==0).sum()),losses=int((dif<0).sum()))
    return scores,paired,games,{k:int(m.sum()) for k,m in masks.items()}


def main():
    start=time.monotonic();cpu=time.process_time();_,role_receipt=sources();torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    prereq={ORIGINAL/'run.py':'739c801ae93ef9a922f1aaf163f08672e81332474a08021742db619f29a7d4ac',
            ORIGINAL/'features.py':'274eeb13c8e563d7ac8d26fdfcfe0c75866395b1c932839067dc114afc03fe0c',
            ORIGINAL/'result.json':'8471bf252553ddf34c0276c63b3b4de90d2d517d5c922e0f1d3b7769a570d07d',
            ORIGINAL/'protocol.md':corridor.PROTOCOL,
            corridor_features.EXTRACT/'manifest.json':corridor.MANIFEST}
    require(all(sha(k)==v for k,v in prereq.items()),'Existing corridor implementation or normalization manifest changed')
    proposal=json.loads((OUT/'proposals.json').read_bytes());baseline=json.loads((ORIGINAL/'result.json').read_bytes())
    require(proposal['protocol_sha256']==PROTOCOL and proposal['checkpoint_sha256']==role_receipt['checkpoint_sha256'], 'Wrong release proposals')
    manifest=json.loads((corridor_features.EXTRACT/'manifest.json').read_bytes())
    for split in ('train','dev'):
        name=f'{split}_features.parquet';require(sha(OUT/name)==proposal['splits'][split]['sha256'], 'New proposals changed')
        manifest['artifacts'][name]=proposal['splits'][split]['sha256']
    # These are module-level filesystem/identity bindings in the original experiment.
    # Its label loader keeps the original verified label directory. No writes target upstream files.
    corridor_features.EXTRACT=OUT
    corridor.OUT=OUT
    corridor.PROTOCOL=PROTOCOL
    require(not (OUT/'static.pt').exists() and not (OUT/'moving.pt').exists(), 'Choose a fresh fit')
    train=corridor_features.load_split('train',manifest);y=corridor.labels(train,'train',manifest)
    train_games=set(train.rows.game_id)
    print(f'Fitting static and moving with {len(y)} original training labels and {len(train.horizons)} tracks',flush=True)
    fitted={a:corridor.fit(train,y,a) for a in ('static','moving')}
    for a,v in fitted.items():
        for k in ('updates','permutation_sha256','inputs','parameters'):
            require(v[k]==baseline['training'][a][k],f'Fit exposure/model differs: {a} {k}')
    del train,y;gc.collect()
    dev=corridor_features.load_split('dev',manifest)
    require(not train_games&set(dev.rows.game_id) and len(dev.rows)==62758,'Development split differs')
    table=dev.rows[corridor_features.KEY+['week','horizon','player_role']].copy()
    base=dev.rows[['pred_x','pred_y']].to_numpy();table[['role_x','role_y']]=base
    is_rx=table.player_role.eq('Targeted Receiver').to_numpy()
    for arm in ['static','moving']:
        pred,_=corridor.predict(dev,arm);repeat,_=corridor.predict(dev,arm)
        require(np.array_equal(pred,repeat),'Reload does not reproduce full correction')
        for suffix,xy in [('',pred),('_receiver_only',np.where(is_rx[:,None],pred,base)),
                          ('_defender_only',np.where(is_rx[:,None],base,pred))]:
            table[[arm+suffix+'_x',arm+suffix+'_y']]=xy
    old_path=ROOT/'runtime/flight_corridor/predictions.parquet';require(sha(old_path)==baseline['predictions_sha256'],'Original predictions changed')
    orig=pd.read_parquet(old_path)
    require(table[corridor_features.KEY+['week','horizon','player_role']].equals(orig[corridor_features.KEY+['week','horizon','player_role']]),
            'Original corridor role/request layout differs')
    for a in ('champion','moving','static'):
        table[['original_'+a+'_x','original_'+a+'_y']]=orig[[a+'_x',a+'_y']].to_numpy()
    fp=OUT/'forecasts.parquet';table.to_parquet(fp,index=False);require(pd.read_parquet(fp).equals(table),'Forecast publication mismatch')
    y=corridor.labels(dev,'dev',manifest)
    scores,paired,games,rows=score(table,y)
    role_ref=json.loads(PAIR.read_bytes())['scores']['role_specialized']['all']
    require(abs(scores['role']['all']-role_ref)<=2e-6 and all(abs(scores['original_'+a]['all']-baseline['scores'][a]['all'])<1e-12
            for a in ('champion','moving','static')), 'Raw fixed model or original corridor score mismatch')
    games.to_csv(OUT/'games.csv',float_format='%.17g')
    result=dict(protocol_sha256=PROTOCOL,source_checkpoint_sha256=role_receipt['checkpoint_sha256'],proposals=proposal,
                raw_input_sha256=manifest['raw_sha256'],prerequisites_sha256={str(k.relative_to(ROOT)):v for k,v in prereq.items()},
                original_corridor_predictions_sha256=sha(old_path),fit=fitted,full_scores=scores,paired=paired,slice_rows=rows,
                raw_dev_rows=len(y),raw_dev_games=len(games),base_role_replay_difference_yards=scores['role']['all']-role_ref,
                moving_meets_practical_screen=paired['moving_vs_static']['ci95_low_yards']>0 and paired['moving_vs_role']['improvement_yards']>=.005,
                meets_point45=scores['moving']['all']<=.45,role_only_arms='same joint correction weights; apply only to named role',
                replay_exact=True,predictions_sha256=sha(fp),game_sums_sha256=sha(OUT/'games.csv'),
                program_sha256=sha(Path(__file__)),cpu_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-start)
    (OUT/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps({k:v['all'] for k,v in scores.items()}),flush=True)


if __name__=='__main__':main()
