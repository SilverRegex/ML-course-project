"""Reload each terminal point model and compute paired metrics on raw development labels."""
import json
import os
from pathlib import Path
import sys
import time
from importlib.metadata import version

import numpy as np
import pandas as pd
import torch

from temporal import ROOT,HERE,RUNTIME,PROTOCOL,digest
sys.path.insert(0,str(ROOT/'research/decoder_adaptation'))
from run import CK,ChampionModel,LeadingPlayDataset,_load_reference,evaluate,leading_collate,load_inputs,norm
from analyze_leading import KEYS,align_predictions,normalize_keys,paired_game_bootstrap,pooled_rmse,squared_errors
from diagnostics_routing import read_truth,SNAPSHOT,SNAPSHOT_HASH,checked_bytes


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('CPU only')
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);start=time.monotonic()
    fitdir=RUNTIME/'fit';training=json.loads((fitdir/'training.json').read_text())
    if training['protocol_sha256']!=PROTOCOL or training['updates_per_arm']!=588:raise ValueError('Incomplete or different fits')
    source=ROOT/'runtime/role_priority/champion_huber_final.pt'
    if digest(source)!=CK:raise ValueError('Unexpected source')
    ck=torch.load(source,map_location='cpu',weights_only=True)
    c,contract=load_inputs(ROOT/'data/cache/leading_reference',ck['conditions'],norm)
    ref,cfg=_load_reference(norm.SOURCE);val=LeadingPlayDataset(norm.apply_normalization(ref,contract),cfg,c['validation'],c['data'])
    snapshot=json.loads(checked_bytes(SNAPSHOT,SNAPSHOT_HASH));truth,raw_hashes=read_truth(snapshot)
    if len(val)!=1559 or len(truth)!=62758 or truth.game_id.nunique()!=32:raise ValueError('Development universe changed')
    outputs={}; coords=['pred_x','pred_y']; archive=ROOT/'runtime/decoder_adaptation/true/predictions.parquet'
    for arm in ('gls','mse'):
        path=fitdir/(arm+'.pt')
        if digest(path)!=training['model_sha256'][arm]:raise ValueError('State checksum mismatch')
        payload=torch.load(path,map_location='cpu',weights_only=True)
        if payload['normalization']!=contract or payload['protocol_sha256']!=PROTOCOL:raise ValueError('Normalization or protocol mismatch')
        model=ChampionModel().eval().requires_grad_(False);model.load_state_dict(payload['state_dict'],strict=True)
        internal,frame=evaluate(model,torch.utils.data.DataLoader(val,batch_size=64,num_workers=2,collate_fn=leading_collate),val,torch.device('cpu'))
        xy,err,label_delta=align_predictions(truth,frame,arm)
        if label_delta!=0 or abs(pooled_rmse(squared_errors(err))-internal)>1e-12:raise ValueError('Raw forecast/label parity failed')
        outputs[arm]=xy
        print(f'{arm} raw RMSE {internal:.12f}',flush=True)
    champion=ROOT/'runtime/discovery_slices/champion_temporal_huber/evaluation/final_predictions.parquet'
    if digest(champion)!=snapshot['jobs']['champion_temporal_huber']['prediction_sha256']:raise ValueError('Original forecast changed')
    outputs['native']=align_predictions(truth,pd.read_parquet(champion),'native')[0]
    archived=json.loads((ROOT/'research/decoder_adaptation/receipts/true.json').read_text())
    if digest(archive)!=archived['prediction_sha256']:raise ValueError('Control archive changed')
    old=align_predictions(truth,pd.read_parquet(archive),'archived control')[0]
    parity=float(np.max(np.abs(outputs['mse']-old)))
    if training['identical_control_state_to_archive'] and parity>2e-4:raise ValueError('Identical state did not reproduce archived predictions')
    y=truth[['x','y']].to_numpy();errors={k:squared_errors(a-y) for k,a in outputs.items()}
    if abs(pooled_rmse(errors['native'])-snapshot['jobs']['champion_temporal_huber']['fixed_pass_rmse_yards'])>1e-12:raise ValueError('Wrong native forecast')
    f=truth[KEYS+['week','player_role','x','y']].copy()
    for k,values in outputs.items():f[[k+'_x',k+'_y']]=values
    dest=RUNTIME/'predictions.parquet';f.to_parquet(dest,index=False)
    groups=pd.DataFrame(dict(game_id=truth.game_id,n=1,**errors)).groupby('game_id').sum()
    groups.to_csv(HERE/'games.csv',float_format='%.17g')
    defender=truth.player_role.eq('Defensive Coverage').to_numpy();late=truth.frame_id.gt(10).to_numpy()
    slices={'all':np.ones(len(truth),bool),'defenders':defender,'receivers':~defender,'early':~late,'late':late,
            'early_defenders':defender&~late,'late_defenders':defender&late,'early_receivers':~defender&~late,'late_receivers':~defender&late}
    scored={name:dict(rows=int(selected.sum()),rmse_yards={k:pooled_rmse(v[selected]) for k,v in errors.items()}) for name,selected in slices.items()}
    comparisons={}
    for candidate,baseline in [('gls','mse'),('gls','native'),('mse','native')]:
        gains=groups[baseline]-groups[candidate]
        comparisons[f'{candidate}_vs_{baseline}']=dict(**paired_game_bootstrap(errors[candidate],errors[baseline],truth.game_id,resamples=2000,seed=0),
            wins=int(gains.gt(0).sum()),ties=int(gains.eq(0).sum()),losses=int(gains.lt(0).sum()))
    report=dict(scores=scored,comparisons=comparisons,training=training,correlations=json.loads((fitdir/'correlation.json').read_bytes()),
                goal=.45,gap_to_goal=scored['all']['rmse_yards']['gls']-.45,raw_sha256=raw_hashes,control_forecast_parity_max_yards=parity,
                verification_sha256={'native_predictions':digest(champion),'archived_control_predictions':digest(archive),'predictions':digest(dest),
                'games':digest(HERE/'games.csv'),'scorer':digest(Path(__file__))},software={n:version(n) for n in ['torch','numpy','pandas','pyarrow']},scoring_seconds=time.monotonic()-start)
    with (HERE/'result.json').open('x') as file:json.dump(report,file,indent=2,allow_nan=False);file.write('\n')
    print(json.dumps(comparisons,indent=2),flush=True)

if __name__=='__main__':main()
