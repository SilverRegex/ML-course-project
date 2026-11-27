"""Reload both frozen models and readouts, then verify the sealed forecasts and paired raw scores."""
import hashlib
import json
import pickle
from pathlib import Path

import run as exp
import numpy as np
import pandas as pd
import torch


def verify():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    receipt=json.loads((exp.OUT/'forecast_receipt.json').read_bytes())
    report=json.loads((exp.HERE/'result.json').read_bytes())
    assert receipt==report['forecast_receipt']
    path=exp.OUT/'release_predictions.parquet'
    assert exp.sha(path)==receipt['sha256']
    assert exp.sha(exp.HERE/'protocol.md')==receipt['protocol_sha256']
    assert exp.sha(exp.HERE/'run.py')==report['script_sha256']
    frame=pd.read_parquet(path)
    manifest=json.loads((exp.EX/'manifest.json').read_bytes())
    cache=exp.ROOT/'data/cache/leading_reference/data.pkl'
    assert exp.sha(cache)==manifest['cache_sha256']
    with cache.open('rb') as stream: payload=pickle.load(stream)
    obs={k:{key:item[key] for key in ('i_data','i_info_df')} for k,item in payload['data'].items()}; del payload
    split=exp.inputs('dev',manifest,obs); del obs
    assert split.rows[exp.KEY].equals(frame[exp.KEY])
    max_errors={}
    for name in exp.ARMS:
        model=exp.frozen_model(name)
        assert exp.state_digest(model)==receipt['weights_sha256'][name]
        prior,_=exp.extract(model,split,name,'replay')
        path=exp.OUT/(name+'_ridge.json')
        assert exp.sha(path)==receipt['readout_sha256'][name]
        out=exp.predict(split,prior,json.loads(path.read_bytes()))
        max_errors[name]=float(np.max(np.abs(out-frame[[name+'_x',name+'_y']].to_numpy())))
        assert max_errors[name]<1e-10
    keys=exp.KEY
    raw=pd.concat([pd.read_csv(exp.ROOT/f'data/raw/train/output_2023_w{week:02d}.csv',usecols=keys+['x','y'])
                   for week in (17,18)]).sort_values(keys,ignore_index=True)
    assert len(frame)==62758 and frame[keys].equals(raw[keys]) and not raw.duplicated(keys).any()
    games,group=np.unique(frame.game_id,return_inverse=True)
    draws=np.random.default_rng(0).integers(len(games),size=(2000,len(games)));count=2*np.bincount(group)
    sse={}
    for name,wanted in report['scores']['all'].items():
        err=frame[[name+'_x',name+'_y']].to_numpy()-raw[['x','y']].to_numpy()
        sse[name]=np.bincount(group,weights=(err*err).sum(axis=1))
        assert abs(np.sqrt((err*err).mean())-wanted)<1e-12
    for a,b in [('pretrained','random'),('pretrained','champion'),('random','champion')]:
        den=count[draws].sum(1);d=np.sqrt(sse[b][draws].sum(1)/den)-np.sqrt(sse[a][draws].sum(1)/den)
        pair=report['paired']['all'][a+'_vs_'+b];assert np.allclose(np.quantile(d,[.025,.975]),[pair['ci95_low_yards'],pair['ci95_high_yards']],atol=1e-12,rtol=0)
    source=json.loads((exp.HERE/'source.json').read_bytes())
    total=sum(p.stat().st_size for root in (exp.OUT,exp.HERE) for p in root.rglob('*') if p.is_file() and p!=exp.HERE/'verification.json')
    assert total+4096<220_000_000 and source['weight_config_card_and_wheels_payload_bytes']<160_000_000
    summary=dict(rows=len(raw),games=len(games),resolved_arrays=len(sse),paired_draws=len(draws),max_abs_replay_yards=max_errors,
                 persistent_file_bytes_excluding_this_receipt=total,model_and_package_payload_bytes=source['weight_config_card_and_wheels_payload_bytes'],
                 protocol_sha256=receipt['protocol_sha256'],source_receipt_sha256=exp.sha(exp.HERE/'source.json'),result_sha256=exp.sha(exp.HERE/'result.json'))
    (exp.HERE/'verification.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary))


if __name__=='__main__':verify()
